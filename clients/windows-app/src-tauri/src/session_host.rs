//! Embedded Rust Core session host for Windows Tauri (`StarDiveDesktop.exe`).
//!
//! Runs `Client<PrioritizedWsTransport>` on a dedicated worker thread connected
//! directly to `BrainManager`'s resident local WebSocket endpoint
//! (`ws://127.0.0.1:<port>/v1/session`) so `task`, `live`, frames, 20 ms raw
//! WASAPI audio, native WASAPI voice playback, and `memory.set` all share one
//! persistent authenticated WebSocket connection:
//! - Zero probe EXE or external `stardive-windows.exe` cold spawns.
//! - Bidirectional `owner_nonce` / `owner_proof` HMAC-SHA256 handshake + recipient
//!   disclosure check on connect.
//! - Strict control-over-media backpressure isolation (`max_in_flight_video = 16`,
//!   `max_in_flight_audio = 64`), with explicit error propagation and reconnect.
//! - Uplink 20 ms (960 B) raw PCM16LE directly over WS binary kind 2 (`MediaKind::AudioIn`).
//! - Downlink agent voice directly over WS binary kind 3 (`MediaKind::VoiceOut`) into
//!   in-process `NativeVoicePlayer` (WASAPI render thread) — zero 500 ms Base64 chunks
//!   and zero WebView2 `AudioContext` playback.
//! - Native multi-turn context inside the resident Brain synced via `memory.set`
//!   (no `struct Context` or `STARDIVE_CONTEXT_PIPE` process-to-process shuffling).

#![allow(dead_code)]

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use freefall_client_core::backend::SampleResult;
use freefall_client_core::backpressure::{BackpressureConfig, PrioritizedSender, PrioritizedWsTransport};
use freefall_client_core::disclosure;
use freefall_client_core::final_gate::RunInterrupt;
use freefall_client_core::pacing::{Decision as PaceDecision, FramePacer, LOCAL_SAMPLE_INTERVAL};
use freefall_client_core::privacy::{CaptureScope, TargetBinding};
use freefall_client_core::protocol::brain::Speaker;
use freefall_client_core::protocol::{BrainEvent, Mode, SessionCreated};
use freefall_client_core::safety::PointerTolerance;
use freefall_client_core::session::{Client, ClientConfig};
use freefall_windows::win::audio::{NativeAudioService, NativeVoicePlayer, SharedVoiceOutput};
use freefall_windows::win::overlay::NativeOverlayService;
use freefall_windows::win::{interrupt::InputRun, monitor::Monitor};
use serde_json::{Value, json};
use tauri::{AppHandle, Emitter, Manager};
use windows::Win32::Foundation::{HLOCAL, LocalFree};
use windows::Win32::Security::Cryptography::{
    CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptProtectData, CryptUnprotectData,
};

use crate::brain_manager::{BrainFingerprint, BrainManager, BrainRuntimePaths};
use crate::confirmation::{self, Card};
use crate::{desktop_enum, island, journal, storage};

const RAIXIS_SEED: &str = "raixis:doubao-seed-2-2-turbo";
const RAIXIS_QWEN_LIVE: &str = "raixis-realtime:qwen3.8-omni-flash-realtime";
const RAIXIS_REALTIME_LIVE: &str = "raixis-realtime:1.3.0.0";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const LIVE_START_TIMEOUT: Duration = Duration::from_secs(15);
const LIVE_STOP_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);
const SHUTDOWN_JOIN_TIMEOUT: Duration = Duration::from_millis(1500);
const TASK_TIMEOUT: Duration = Duration::from_secs(150);
const IDLE_UI_INITIAL_ACK_TIMEOUT: Duration = Duration::from_secs(5);
const IDLE_UI_QUIET_SETTLE: Duration = Duration::from_millis(600);
const ACTION_IDLE_CONFIRM: Duration = Duration::from_millis(80);
const HISTORY_LIMIT: usize = 200;
const MEMORY_ENTRY_LIMIT: usize = 12;
const MAX_SPEAKER_PROFILE_BYTES: u64 = 64 * 1024;
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
const WINDOWS_SPEAKER_PROFILE_FILE: &str = "speaker-eres2netv2-v1.bin";
pub const RAIXIS_PROFILE_TTL: Duration = Duration::from_secs(60);

/// Only cloud Live is supported. On-device recognition is push-to-talk only.
pub(crate) fn validate_live_speech_mode(speech: &str) -> Result<(), String> {
    match speech.trim() {
        "raixis-live" => Ok(()),
        "local-live" => Err("本机转写不支持连续语音，请使用单次录音。".into()),
        _ => Err("StarDive 仅支持通过锐识网关使用连续语音。".into()),
    }
}

fn is_symlink_or_reparse(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .is_ok_and(|m| m.file_type().is_symlink() || (m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
}

/// Zero a byte slice using volatile stores + compiler fence so LTO / dead-store
/// elimination cannot optimize away scrubbing of decrypted secrets or memory payloads.
fn zeroize_bytes(buf: &mut [u8]) {
    for byte in buf.iter_mut() {
        // SAFETY: `byte` is a valid mutable reference to an element of `buf`.
        unsafe { std::ptr::write_volatile(byte, 0) };
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
}

/// Validate `req["speaker"]` (`"off"` / `"session"` / `"saved"`) consistently with `bridge.py`.
/// Python `session.py:_windows_speaker_encoder` dynamically reads `profile.enabled` from the
/// DPAPI profile on each `live.start`, so speaker changes never require restarting the resident Brain.
pub(crate) fn validate_speaker_mode(req: &Value, service_home: &Path) -> Result<String, String> {
    let speaker = match req.get("speaker") {
        None | Some(Value::Null) => "off",
        Some(Value::String(s)) => s.trim(),
        Some(_) => return Err("请重新选择说话人校验模式。".into()),
    };
    if !matches!(speaker, "off" | "session" | "saved") {
        return Err("请重新选择说话人校验模式。".into());
    }
    if speaker == "saved" {
        let dir = service_home.join(".stardive");
        let profile = dir.join(WINDOWS_SPEAKER_PROFILE_FILE);
        if is_symlink_or_reparse(service_home) || is_symlink_or_reparse(&dir) || is_symlink_or_reparse(&profile) {
            return Err("声纹文件目录异常，请重新录入声纹。".into());
        }
        let Ok(meta) = fs::symlink_metadata(&profile) else {
            return Err("请先在语音设置里录入声纹，或改为仅本次通话。".into());
        };
        if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_SPEAKER_PROFILE_BYTES {
            return Err("请先在语音设置里录入声纹，或改为仅本次通话。".into());
        }
    }
    Ok(speaker.to_string())
}

fn parse_amount(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().filter(|x| x.is_finite()).unwrap_or(0.0),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|x| x.is_finite()).unwrap_or(0.0),
        _ => 0.0,
    }
}

pub fn is_auth_or_billing_error(msg: &str) -> bool {
    let trimmed = msg.trim();
    trimmed.contains("401")
        || trimmed.contains("402")
        || trimmed.contains("积分")
        || trimmed.contains("欠费")
        || trimmed.contains("登录已过期")
        || trimmed.contains("重新登录")
}

fn mark_raixis_profile_stale(profile: &Arc<Mutex<Option<RaixisProfile>>>) {
    if let Ok(mut guard) = profile.lock()
        && let Some(p) = guard.as_mut()
    {
        p.stale = true;
    }
}

/// Cached Raixis account status synced from `whoami` / `login` / `logout`.
#[derive(Debug, Clone)]
pub struct RaixisProfile {
    pub signed: bool,
    pub funnel_key: String,
    pub expired: bool,
    pub realtime: bool,
    pub qwen_realtime: bool,
    pub credits: f64,
    pub debt: f64,
    pub fetched_at: Instant,
    pub stale: bool,
}

impl Default for RaixisProfile {
    fn default() -> Self {
        Self {
            signed: false,
            funnel_key: String::new(),
            expired: false,
            realtime: false,
            qwen_realtime: false,
            credits: 0.0,
            debt: 0.0,
            fetched_at: Instant::now(),
            stale: false,
        }
    }
}

impl RaixisProfile {
    pub fn from_bridge_value(v: &Value) -> Self {
        Self {
            signed: v["signed"].as_bool().unwrap_or(false),
            funnel_key: v["funnelKey"].as_str().unwrap_or_default().to_owned(),
            expired: v["expired"].as_bool().unwrap_or(false),
            realtime: v["realtime"].as_bool().unwrap_or(false),
            qwen_realtime: v["qwenRealtime"].as_bool().unwrap_or(false),
            credits: parse_amount(&v["credits"]),
            debt: parse_amount(&v["debt"]),
            fetched_at: Instant::now(),
            stale: false,
        }
    }

    pub fn is_stale(&self, ttl: Duration) -> bool {
        self.stale || self.fetched_at.elapsed() >= ttl
    }

    pub fn needs_refresh(&self, ttl: Duration) -> bool {
        !self.signed || self.debt > 0.0 || self.credits <= 0.0 || self.is_stale(ttl)
    }

    pub fn validate_for_run(&self) -> Result<(), String> {
        if !self.signed {
            return Err(if self.expired {
                "登录已过期，请重新登录锐识账号。".into()
            } else {
                "请先登录锐识账号".into()
            });
        }
        if self.debt > 0.0 || self.credits <= 0.0 {
            return Err("锐识积分不足或存在欠费，请检查账号。".into());
        }
        Ok(())
    }
}

/// Active direct 20 ms WS binary audio uplink handle used by the WASAPI capture thread.
/// Uses a dedicated per-live-run bounded error channel (`SyncSender<String>`) instead of
/// cloning `HostCmd`'s `cmd_tx`, so dropping `SessionHost.cmd_tx` on shutdown always closes
/// the worker command channel cleanly without deadlocking.
struct LiveAudioBridge {
    run: RunInterrupt,
    stream_id: String,
    sender: PrioritizedSender,
    started: Instant,
    seq: AtomicU32,
    active: AtomicBool,
    error_tx: mpsc::SyncSender<String>,
}

impl LiveAudioBridge {
    fn send_20ms(&self, stream_id: &str, pcm: &[u8]) {
        if self.run.stopped()
            || stream_id != self.stream_id
            || !self.active.load(Ordering::Acquire)
            || pcm.len() != freefall_windows::audio::LIVE_PACKET_BYTES
        {
            return;
        }
        let seq = self.seq.fetch_add(1, Ordering::Relaxed).wrapping_add(1).max(1);
        let ts = self.started.elapsed().as_secs_f64();
        if let Err(err) = self.sender.send_audio_pcm16(ts, seq, pcm) {
            self.active.store(false, Ordering::Release);
            let _ = self.error_tx.try_send(err);
        }
    }
}

type Active = Arc<Mutex<Option<Arc<Run>>>>;

struct Run {
    desktop: std::sync::OnceLock<Arc<freefall_windows::win::desktop_guard::DesktopGuard>>,
    input: InputRun,
    monitor: Mutex<Option<Monitor>>,
    sender: Mutex<Option<PrioritizedSender>>,
    wake: mpsc::Sender<Instant>,
    is_idle_ui: bool,
}

impl Run {
    fn interrupt(&self) {
        // No window calls, socket writes or OS input on the low-level hook.
        if self.input.token.stop() {
            let _ = self.wake.send(Instant::now());
        }
    }

    fn desktop_reason(&self) -> Option<&'static str> {
        self.desktop.get()?.reason().map(|reason| reason.message())
    }

    fn check(&self) -> Result<(), String> {
        if let Some(guard) = self.desktop.get() {
            if let Err(reason) = guard.session_ok() {
                self.interrupt();
                return Err(reason.message().into());
            }
        } else if let Err(msg) = freefall_windows::win::desktop_guard::require_session() {
            self.interrupt();
            return Err(msg);
        }
        self.input
            .token
            .check()
            .map_err(|_| "已停止。已派发的操作结果待核对。".into())
    }

    fn finish(&self, slot: &mut Option<PersistentSession>, result: Result<Value, String>) -> Result<Value, String> {
        // The final probe itself can revoke the run. Dispose its session
        // in the same pass, before a later task can see the slot.
        let status = self.check();
        if status.is_err() || result.is_err() {
            self.input.scoped(|| {
                if self.input.token.stopped()
                    && let Some(s) = slot.as_mut()
                {
                    let _ = s.client.send_user_stop();
                }
                slot.take();
            });
        }
        status?;
        result
    }

    fn bind(self: &Arc<Self>, session: &mut PersistentSession) -> Result<(), String> {
        let interrupts_on_input = session.key.mode == Mode::Drive;
        let client = &mut session.client;
        client.final_gate().bind_run(self.input.token.clone());
        freefall_windows::win::monitor::attach_final_gate(
            client.final_gate(),
            client.started_at(),
            interrupts_on_input,
        );
        let weak = Arc::downgrade(self);
        client.set_user_monitor(Box::new(move || {
            weak.upgrade()
                .and_then(|r| r.monitor.lock().ok()?.as_ref().map(Monitor::drain))
                .unwrap_or_default()
        }));
        let mut sender = self.sender.lock().unwrap_or_else(|e| e.into_inner());
        self.check()?;
        session
            .sender
            .bind_emergency(self.input.token.clone(), client.emergency_notice())?;
        *sender = Some(session.sender.clone());
        Ok(())
    }
}
/// Both workers exist before the task can post input. Creating a thread
/// after revocation can delay key-up delivery, even with an idle session.
/// Neither a blocked native release nor a blocked notification stalls the other.
fn prepare_cleanup(
    rx: mpsc::Receiver<Instant>,
    token: RunInterrupt,
    release: impl FnOnce() -> bool + Send + 'static,
    cancel: impl FnOnce() + Send + 'static,
) -> Result<JoinHandle<()>, String> {
    let (notify, pending) = mpsc::channel();
    let notifications = thread::Builder::new()
        .name("stardive-stop-notify".into())
        .spawn(move || {
            if pending.recv().is_ok() {
                cancel();
            }
        })
        .map_err(|_| "无法启动停止通知线程")?;
    thread::Builder::new()
        .name("stardive-release".into())
        .spawn(move || {
            let Ok(start) = rx.recv() else { return };
            let stopped = token.stopped();
            if stopped {
                let _ = notify.send(());
            }
            drop(notify);
            // A normal return can also leave a partially posted chord.
            let released = release();
            if stopped {
                eprintln!(
                    "emergency release ok={released} elapsed_us={}",
                    start.elapsed().as_micros()
                );
            } else if !released {
                eprintln!("input release unverified");
            }
            let _ = notifications.join();
        })
        .map_err(|_| "无法启动安全释放线程".into())
}

/// Reserved at IPC entry, before account lookup or connecting to the brain.
/// Keep the next run out until the previous release thread has finished.
pub(super) struct Reservation {
    active: Active,
    active_cleared: Arc<Condvar>,
    run: Arc<Run>,
    cleanup: Option<JoinHandle<()>>,
}

impl Reservation {
    pub(super) fn monitor(&self, background: bool) -> Result<(), String> {
        self.run.check()?;
        let weak = Arc::downgrade(&self.run);
        let monitor = Monitor::start_for_run(background, move || {
            if let Some(run) = weak.upgrade() {
                run.interrupt();
            }
        })
        .map_err(|_| freefall_windows::win::desktop_guard::Reason::Monitor.message())?;
        let _ = self.run.desktop.set(monitor.guard());
        *self.run.monitor.lock().unwrap_or_else(|e| e.into_inner()) = Some(monitor);
        self.run.check()
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.run.monitor.lock().unwrap_or_else(|e| e.into_inner()).take();
        let _ = self.run.wake.send(Instant::now());
        if let Some(handle) = self.cleanup.take() {
            let _ = handle.join();
        }
        self.active.lock().unwrap_or_else(|e| e.into_inner()).take();
        self.active_cleared.notify_all();
    }
}

enum HostCmd {
    RunTask {
        run: Arc<Run>,
        app: AppHandle,
        req: Value,
        reply: mpsc::SyncSender<Result<Value, String>>,
    },
    RunLive {
        run: Arc<Run>,
        app: AppHandle,
        req: Value,
        reply: mpsc::SyncSender<Result<Value, String>>,
    },
    LiveAudio {
        stream_id: String,
        active: bool,
    },
    LiveText {
        stream_id: String,
        text: String,
    },
    DismissInk {
        latest: bool,
    },
    ConfirmDecision {
        confirm_id: String,
        approved: bool,
    },
    UiAction {
        app: AppHandle,
        action: freefall_client_core::protocol::UiAction,
    },
    AnswerInsert {
        app: AppHandle,
        text: String,
    },
    MemorySync {
        text: String,
        enabled: Option<bool>,
        clear: Option<bool>,
    },
    Disconnect,
    Shutdown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SessionKey {
    brain_pid: u32,
    ws_url: String,
    mode: Mode,
    scope_tag: String,
    confirm_risky: bool,
    pointer_tolerance: String,
    pointer_visual: bool,
    // A completed recording must never enter a previously active Live stream.
    live: bool,
}

struct PersistentSession {
    key: SessionKey,
    client: Client<PrioritizedWsTransport>,
    sender: PrioritizedSender,
    provider: String,
    provider_spec: String,
    scope_description: String,
    created: SessionCreated,
}

/// Tauri Managed State hosting the persistent Rust Core WebSocket session.
pub struct SessionHost {
    official: bool,
    cmd_tx: Mutex<Option<mpsc::Sender<HostCmd>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    worker_done: Arc<(Mutex<bool>, Condvar)>,
    shutdown_flag: Arc<AtomicBool>,
    active: Active,
    active_cleared: Arc<Condvar>,
    live_audio: Arc<Mutex<Option<Arc<LiveAudioBridge>>>>,
    voice_player: Arc<NativeVoicePlayer>,
    voice_enabled: Arc<AtomicBool>,
    raixis_profile: Arc<Mutex<Option<RaixisProfile>>>,
}

impl SessionHost {
    pub fn new(official: bool, overlay: NativeOverlayService) -> Self {
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let worker_done = Arc::new((Mutex::new(false), Condvar::new()));
        let active = Active::default();
        let active_cleared = Arc::new(Condvar::new());
        let live_audio = Arc::new(Mutex::new(None));
        let voice_player = Arc::new(NativeVoicePlayer::new());
        let voice_enabled = Arc::new(AtomicBool::new(true));
        let raixis_profile = Arc::new(Mutex::new(None));

        let (tx, rx) = mpsc::channel::<HostCmd>();
        let shutdown_w = Arc::clone(&shutdown_flag);
        let done_w = Arc::clone(&worker_done);
        let active_w = Arc::clone(&active);
        let cleared_w = Arc::clone(&active_cleared);
        let live_w = Arc::clone(&live_audio);
        let vp_w = Arc::clone(&voice_player);
        let ve_w = Arc::clone(&voice_enabled);
        let prof_w = Arc::clone(&raixis_profile);

        let handle = thread::Builder::new()
            .name("stardive-session-host".into())
            .spawn(move || {
                run_session_worker(
                    official, overlay, rx, shutdown_w, active_w, cleared_w, live_w, vp_w, ve_w, prof_w,
                );
                let (lock, cv) = &*done_w;
                if let Ok(mut done) = lock.lock() {
                    *done = true;
                    cv.notify_all();
                }
            })
            .expect("spawn stardive-session-host thread");

        Self {
            official,
            cmd_tx: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(handle)),
            worker_done,
            shutdown_flag,
            active,
            active_cleared,
            live_audio,
            voice_player,
            voice_enabled,
            raixis_profile,
        }
    }

    pub fn is_busy(&self) -> bool {
        self.active.lock().map_or(true, |g| g.is_some())
    }

    pub fn update_raixis_profile(&self, profile: Option<RaixisProfile>) {
        if let Ok(mut guard) = self.raixis_profile.lock() {
            *guard = profile;
        }
    }

    pub fn invalidate_raixis_profile(&self) {
        mark_raixis_profile_stale(&self.raixis_profile);
    }

    pub fn cached_raixis_profile(&self) -> Option<RaixisProfile> {
        self.raixis_profile.lock().ok().and_then(|g| g.clone())
    }

    pub(super) fn reserve(&self, app: AppHandle) -> Result<Reservation, String> {
        let mut active = self.active.lock().map_err(|_| "会话状态异常")?;
        if self.shutdown_flag.load(Ordering::Acquire) {
            return Err("本机桌面会话已关闭。".into());
        }
        // A new explicit user task/live request seamlessly preempts an idle A2UI
        // turn and waits briefly for its OS monitor to tear down cleanly.
        if let Some(existing) = active.as_ref()
            && existing.is_idle_ui
        {
            existing.interrupt();
            let (guard, _) = self
                .active_cleared
                .wait_timeout_while(active, Duration::from_secs(2), |slot| {
                    slot.as_ref().is_some_and(|r| r.is_idle_ui)
                })
                .map_err(|_| "会话状态异常")?;
            active = guard;
        }
        if self.shutdown_flag.load(Ordering::Acquire) {
            return Err("本机桌面会话已关闭。".into());
        }
        if active.is_some() {
            return Err("请先停止当前任务".into());
        }
        let (wake, rx) = mpsc::channel();
        let run = Arc::new(Run {
            desktop: Default::default(),
            input: InputRun::default(),
            monitor: Mutex::new(None),
            sender: Mutex::new(None),
            wake,
            is_idle_ui: false,
        });
        let r = run.clone();
        let voice = self.voice_player.clone();
        let input = run.input.clone();
        let cleanup = prepare_cleanup(
            rx,
            input.token.clone(),
            move || input.release(),
            move || {
                if let Some(sender) = r.sender.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    sender.interrupt();
                }
                voice.flush();
                super::cancel_local(&app, r.desktop_reason());
            },
        )?;
        *active = Some(run.clone());
        Ok(Reservation {
            active: self.active.clone(),
            active_cleared: self.active_cleared.clone(),
            run,
            cleanup: Some(cleanup),
        })
    }

    pub(super) fn run(&self, reservation: &Reservation, app: AppHandle, req: Value) -> Result<Value, String> {
        let run = reservation.run.clone();
        run.check()?;
        let (reply, rx) = mpsc::sync_channel(1);
        let cmd = if req["op"] == "task" || req["op"] == "voice" {
            HostCmd::RunTask { app, req, reply, run }
        } else {
            let speech = match req.get("speech") {
                None | Some(Value::Null) => "raixis-live",
                Some(Value::String(s)) => s.as_str(),
                Some(_) => "",
            };
            validate_live_speech_mode(speech)?;
            HostCmd::RunLive { app, req, reply, run }
        };
        self.send_cmd(cmd)?;
        let result = rx.recv().unwrap_or_else(|_| Err("本机桌面会话已中断。".into()));
        reservation.run.check()?;
        result
    }

    /// Forward one raw 20 ms (960 B) PCM16LE mic frame straight to the WS audio lane.
    /// Returns `true` if `stream_id` is currently owned by `SessionHost`.
    pub fn push_live_pcm20ms(&self, stream_id: &str, pcm: &[u8]) -> bool {
        let bridge = self.live_audio.lock().ok().and_then(|g| g.clone());
        if let Some(b) = bridge
            && b.stream_id == stream_id
        {
            b.send_20ms(stream_id, pcm);
            return true;
        }
        false
    }

    /// Revoke input and any pending confirmation before the worker can process replies.
    pub fn stop_active(&self) -> bool {
        let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(run) = active.as_ref() {
            run.interrupt();
            true
        } else {
            false
        }
    }

    /// Mute or unmute the live microphone over the persistent WS control lane.
    pub fn set_live_audio(&self, stream_id: String, active: bool) -> Result<(), String> {
        if !active {
            if let Ok(guard) = self.live_audio.lock()
                && let Some(b) = guard.as_ref()
                && b.stream_id == stream_id
            {
                b.active.store(false, Ordering::Release);
                self.voice_player.flush();
                b.sender.clear_pending_media();
            }
        }
        self.send_cmd(HostCmd::LiveAudio { stream_id, active })
    }

    /// Submit a live text reply (e.g. option chip click) over the persistent WS control lane.
    pub fn send_live_text(&self, stream_id: String, text: String) -> Result<(), String> {
        self.send_cmd(HostCmd::LiveText { stream_id, text })
    }

    pub fn dismiss_ink(&self, latest: bool) {
        let _ = self.send_cmd(HostCmd::DismissInk { latest });
    }

    /// Submit a user confirmation decision from the island overlay over the WS control lane.
    pub fn reply_confirm(&self, confirm_id: String, approved: bool) -> Result<(), String> {
        self.send_cmd(HostCmd::ConfirmDecision { confirm_id, approved })
    }

    /// Submit a structured `ui.action` emitted from an island or pinned micro-surface.
    pub fn send_ui_action(
        &self,
        app: AppHandle,
        action: freefall_client_core::protocol::UiAction,
    ) -> Result<(), String> {
        self.send_cmd(HostCmd::UiAction { app, action })
    }

    /// Submit an `answer.insert` request from a KeyValue micro-surface row.
    pub fn send_answer_insert(&self, app: AppHandle, text: String) -> Result<(), String> {
        self.send_cmd(HostCmd::AnswerInsert { app, text })
    }

    /// Synchronize memory state (`memory.set`) with the resident Brain immediately.
    /// When memory is turned off or cleared, passes `text = ""` (and `clear = Some(true)`
    /// for explicit clear) to trigger cascade clearing of short-term history,
    /// `VoiceContext`, and the StarDive 4-table cold/hot store.
    pub fn sync_memory(&self, text: String, enabled: Option<bool>, clear: Option<bool>) {
        let _ = self.send_cmd(HostCmd::MemorySync { text, enabled, clear });
    }

    /// Close the active persistent WS session (e.g. after logout, API key update, or hotfix).
    pub fn disconnect(&self) {
        self.stop_active();
        self.voice_player.flush();
        if let Ok(mut guard) = self.live_audio.lock() {
            *guard = None;
        }
        let _ = self.send_cmd(HostCmd::Disconnect);
    }

    /// Shut down the worker thread and native voice player cleanly on app exit.
    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::Release);
        self.stop_active();
        let _ = self.send_cmd(HostCmd::Shutdown);
        if let Ok(mut tx) = self.cmd_tx.lock() {
            *tx = None;
        }
        let finished = {
            let (lock, cv) = &*self.worker_done;
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            let (guard, _) = cv
                .wait_timeout_while(guard, SHUTDOWN_JOIN_TIMEOUT, |done| !*done)
                .unwrap_or_else(|e| e.into_inner());
            *guard
        };
        if finished
            && let Ok(mut w) = self.worker.lock()
            && let Some(handle) = w.take()
        {
            let _ = handle.join();
        }
        self.voice_player.shutdown();
    }

    fn send_cmd(&self, cmd: HostCmd) -> Result<(), String> {
        let guard = self.cmd_tx.lock().map_err(|_| "会话状态异常".to_string())?;
        guard
            .as_ref()
            .ok_or_else(|| "会话宿主已关闭".to_string())?
            .send(cmd)
            .map_err(|_| "会话宿主不可用".to_string())
    }
}

impl Drop for SessionHost {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ---------------------------------------------------------------------------
// Dedicated session worker thread
// ---------------------------------------------------------------------------

fn ui_surface_targets(op: &str, lifecycle: &str, placement: &str) -> &'static [&'static str] {
    if op == "patch_data" {
        &["island", "pinned"]
    } else if lifecycle == "pinned" || placement == "corner_pill" {
        &["pinned"]
    } else {
        &["island"]
    }
}

fn emit_ui_surface(app: &AppHandle, surface: &freefall_client_core::protocol::UiSurface) {
    for &target in ui_surface_targets(&surface.op, &surface.lifecycle, &surface.placement) {
        let _ = app.emit_to(target, "ui_surface", surface);
    }
}

enum IdleUiRequest {
    Action(freefall_client_core::protocol::UiAction),
    AnswerInsert(String),
}

struct IdleTurnTracker {
    started: Instant,
    last_activity: Instant,
    saw_activity: bool,
    busy_seen: bool,
    task_active: bool,
}

impl IdleTurnTracker {
    fn new(now: Instant) -> Self {
        Self {
            started: now,
            last_activity: now,
            saw_activity: false,
            busy_seen: false,
            task_active: false,
        }
    }

    fn note_activity(&mut self, now: Instant) {
        self.saw_activity = true;
        self.last_activity = now;
    }

    fn reset_for_followup(&mut self, now: Instant) {
        self.started = now;
        self.last_activity = now;
        self.saw_activity = false;
        self.busy_seen = false;
        self.task_active = false;
    }

    /// Update state from one incoming `BrainEvent`. Returns `true` when the turn is complete.
    fn on_event(&mut self, event: &BrainEvent, now: Instant) -> bool {
        match event {
            BrainEvent::TaskUpdated(t) => {
                self.note_activity(now);
                match t.state.as_str() {
                    "active" => {
                        self.task_active = true;
                        self.busy_seen = true;
                        false
                    }
                    "done" | "stopped" => {
                        self.task_active = false;
                        !self.busy_seen
                    }
                    _ => false,
                }
            }
            BrainEvent::Label(l) => {
                self.note_activity(now);
                if matches!(l.label.as_str(), "Listening" | "Paused") {
                    self.busy_seen && !self.task_active
                } else {
                    self.busy_seen = true;
                    false
                }
            }
            BrainEvent::Error(_) => {
                self.note_activity(now);
                !self.task_active
            }
            BrainEvent::Say(_)
            | BrainEvent::UiSurface(_)
            | BrainEvent::UiSurfaceClose(_)
            | BrainEvent::ConfirmRequest(_) => {
                self.note_activity(now);
                false
            }
            BrainEvent::LiveTranscript(tr) if tr.role == Speaker::Agent && tr.is_final == Some(true) => {
                self.note_activity(now);
                false
            }
            _ => false,
        }
    }

    fn timed_out(&self, now: Instant, has_pending_confirm: bool) -> bool {
        if now.saturating_duration_since(self.started) >= TASK_TIMEOUT {
            return true;
        }
        if has_pending_confirm {
            return false;
        }
        if !self.saw_activity {
            return now.saturating_duration_since(self.started) >= IDLE_UI_INITIAL_ACK_TIMEOUT;
        }
        if !self.busy_seen && !self.task_active {
            return now.saturating_duration_since(self.last_activity) >= IDLE_UI_QUIET_SETTLE;
        }
        false
    }
}

fn reserve_idle_ui(
    active: &Active,
    active_cleared: &Arc<Condvar>,
    shutdown_flag: &AtomicBool,
    voice_player: &Arc<NativeVoicePlayer>,
    app: &AppHandle,
    background: bool,
) -> Result<Reservation, String> {
    let mut slot = active.lock().map_err(|_| "会话状态异常".to_string())?;
    if shutdown_flag.load(Ordering::Acquire) {
        return Err("本机桌面会话已关闭。".into());
    }
    if slot.is_some() {
        return Err("已有正在执行的任务。".into());
    }
    let (wake, rx) = mpsc::channel();
    let run = Arc::new(Run {
        desktop: Default::default(),
        input: InputRun::default(),
        monitor: Mutex::new(None),
        sender: Mutex::new(None),
        wake,
        is_idle_ui: true,
    });
    let r = run.clone();
    let voice = voice_player.clone();
    let input = run.input.clone();
    let app_cancel = app.clone();
    let cleanup = prepare_cleanup(
        rx,
        input.token.clone(),
        move || input.release(),
        move || {
            if let Some(sender) = r.sender.lock().unwrap_or_else(|e| e.into_inner()).take() {
                sender.interrupt();
            }
            voice.flush();
            super::cancel_local(&app_cancel, r.desktop_reason());
        },
    )?;
    *slot = Some(run.clone());
    drop(slot);
    let reservation = Reservation {
        active: active.clone(),
        active_cleared: active_cleared.clone(),
        run,
        cleanup: Some(cleanup),
    };
    reservation.monitor(background)?;
    Ok(reservation)
}

#[allow(clippy::too_many_arguments)]
fn execute_idle_ui_turn(
    run: &Arc<Run>,
    slot: &mut Option<PersistentSession>,
    app: &AppHandle,
    request: IdleUiRequest,
    rx: &mpsc::Receiver<HostCmd>,
    shutdown_flag: &AtomicBool,
    pending_cmd: &mut Option<HostCmd>,
) -> Result<Value, String> {
    let Some(session) = slot.as_mut() else {
        return Err("当前没有活动会话。".into());
    };
    session.client.reset_stopped_for_new_run();
    run.bind(session)?;
    if let Err(err) = session.client.capture_once() {
        *slot = None;
        return Err(format!("无法继续捕获所选范围：{err}"));
    }
    if session.client.stopped() {
        return Err("已连续按两次 Esc 停止。".into());
    }
    run.check()?;
    let send_res = match request {
        IdleUiRequest::Action(action) => session.client.send_ui_action(&action),
        IdleUiRequest::AnswerInsert(text) => session.client.send_answer_insert(&text),
    };
    if let Err(err) = send_res {
        *slot = None;
        return Err(format!("本机执行连接中断：{err}"));
    }

    let started = Instant::now();
    let mut tracker = IdleTurnTracker::new(started);
    let mut pacer = FramePacer::default();
    pacer.note_sent(started, session.client.last_frame_captured_at());
    let mut last_sample = started;
    let mut action_armed_at: Option<Instant> = None;
    let mut pending_confirm: Option<Card> = None;
    let mut drop_session = false;
    let scope_desc = session.scope_description.clone();
    let provider_name = session.provider.clone();

    let outcome: Result<(), String> = loop {
        run.check()?;
        if shutdown_flag.load(Ordering::Acquire) {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = session.client.send_user_stop();
            drop_session = true;
            break Err("已停止。".into());
        }
        if tracker.timed_out(Instant::now(), pending_confirm.is_some()) {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            break Ok(());
        }

        let mut decision = None;
        let mut stop_err: Option<String> = None;
        let mut preempted = false;
        loop {
            run.check()?;
            match rx.try_recv() {
                Ok(cmd @ (HostCmd::RunTask { .. } | HostCmd::RunLive { .. })) => {
                    *pending_cmd = Some(cmd);
                    fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
                    let _ = session.client.send_user_stop();
                    preempted = true;
                    break;
                }
                Ok(HostCmd::DismissInk { latest }) => {
                    let _ = if latest {
                        session.client.dismiss_latest()
                    } else {
                        session.client.dismiss_ink()
                    };
                }
                Ok(HostCmd::ConfirmDecision { confirm_id, approved }) => {
                    if pending_confirm.as_ref().is_some_and(|c| c.id == confirm_id) {
                        decision.get_or_insert((confirm_id, approved));
                    }
                }
                Ok(HostCmd::MemorySync {
                    text: m,
                    enabled,
                    clear,
                }) => {
                    let _ = session.client.send_memory_set(&m, enabled, clear);
                }
                Ok(HostCmd::UiAction { action, .. }) => {
                    if let Err(err) = session.client.send_ui_action(&action) {
                        drop_session = true;
                        stop_err = Some(format!("本机执行连接中断：{err}"));
                        break;
                    }
                    tracker.reset_for_followup(Instant::now());
                }
                Ok(HostCmd::AnswerInsert { text: insert_text, .. }) => {
                    if let Err(err) = session.client.send_answer_insert(&insert_text) {
                        drop_session = true;
                        stop_err = Some(format!("本机执行连接中断：{err}"));
                        break;
                    }
                    tracker.reset_for_followup(Instant::now());
                }
                Ok(HostCmd::Disconnect) => {
                    fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
                    let _ = session.client.send_user_stop();
                    drop_session = true;
                    stop_err = Some("已停止。".into());
                    break;
                }
                Ok(HostCmd::Shutdown) | Err(mpsc::TryRecvError::Disconnected) => {
                    shutdown_flag.store(true, Ordering::Release);
                    fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
                    let _ = session.client.send_user_stop();
                    drop_session = true;
                    stop_err = Some("已停止。".into());
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Ok(_) => {}
            }
        }
        if preempted {
            break Ok(());
        }
        if let Some(err) = stop_err {
            break Err(err);
        }

        if let Err(err) = session.client.poll_user() {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            drop_session = true;
            break Err(format!("键鼠安全监控异常：{err}"));
        }
        if session.client.stopped() {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = app.emit_to("island", "ui_surface_escape", json!({}));
            let _ = app.emit_to("pinned", "ui_surface_escape", json!({}));
            break Err("已连续按两次 Esc 停止。".into());
        }
        if let Err(err) = poll_confirmation(app, &mut session.client, &mut pending_confirm, decision) {
            drop_session = true;
            break Err(format!("确认回传失败：{err}"));
        }

        let now = Instant::now();
        let mut wait = LOCAL_SAMPLE_INTERVAL
            .saturating_sub(now.saturating_duration_since(last_sample))
            .min(Duration::from_millis(25));
        if let Some(due) = pacer.next_due_in(now) {
            wait = wait.min(due);
        }
        if let Some(card) = &pending_confirm {
            wait = wait.min(card.deadline.saturating_duration_since(now));
        }

        let prev_results = session.client.results_total();
        let ev = match session.client.pump(wait) {
            Ok(ev) => ev,
            Err(err) => {
                drop_session = true;
                break Err(format!("本机执行连接中断：{err}"));
            }
        };
        if session.client.stopped() {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = app.emit_to("island", "ui_surface_escape", json!({}));
            let _ = app.emit_to("pinned", "ui_surface_escape", json!({}));
            break Err("已连续按两次 Esc 停止。".into());
        }
        if session.client.results_total() != prev_results {
            tracker.note_activity(Instant::now());
        }

        if let Some(ref event) = ev {
            if confirmation::invalidates_card(event) {
                fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            }
            match event {
                BrainEvent::UiSurface(surface) => {
                    emit_ui_surface(app, surface);
                }
                BrainEvent::UiSurfaceClose(close) => {
                    let _ = app.emit_to("island", "ui_surface_close", close);
                    let _ = app.emit_to("pinned", "ui_surface_close", close);
                }
                BrainEvent::Say(s) => {
                    let is_q = s.kind.as_deref() == Some("question");
                    let options = if is_q {
                        clean_options(s.options.as_deref())
                    } else {
                        Vec::new()
                    };
                    let _ = app.emit(
                        "progress",
                        json!({"idleUi": true, "event": "answer", "text": s.text, "question": is_q, "options": options}),
                    );
                }
                BrainEvent::LiveTranscript(tr) if tr.role == Speaker::Agent && tr.is_final == Some(true) => {
                    if !tr.text.trim().is_empty() {
                        let _ = app.emit("progress", json!({"idleUi": true, "event": "answer", "text": tr.text}));
                    }
                }
                BrainEvent::ConfirmRequest(r) => {
                    begin_island_confirm(
                        app,
                        &mut session.client,
                        &mut pending_confirm,
                        &Value::Null,
                        &scope_desc,
                        r,
                        confirmation::LIVE_LIMIT,
                    );
                }
                BrainEvent::Error(e) => {
                    let msg = friendly_problem(&e.message, &provider_name);
                    let _ = app.emit("progress", json!({"idleUi": true, "event": "error", "text": msg}));
                }
                BrainEvent::Label(l) => {
                    let _ = app.emit(
                        "progress",
                        json!({"idleUi": true, "event": "status", "text": label_cn(&l.label)}),
                    );
                }
                _ => {}
            }
            if tracker.on_event(event, Instant::now()) {
                break Ok(());
            }
        }

        if let Err(err) = step_frame_pacer(
            &mut session.client,
            &mut pacer,
            &mut last_sample,
            &mut action_armed_at,
            prev_results,
            ev.as_ref(),
        ) {
            drop_session = true;
            break Err(format!("画面捕获中断：{err}"));
        }
    };

    if let Some(ref mut s) = *slot {
        fail_closed_confirm(app, &mut s.client, &mut pending_confirm);
        let _ = s.client.release_input();
    } else if let Some(card) = pending_confirm.take() {
        dismiss_card(app, &card, false);
    }
    if drop_session {
        *slot = None;
    }
    outcome.map(|()| json!({"ok": true}))
}

#[allow(clippy::too_many_arguments)]
fn run_session_worker(
    official: bool,
    overlay: NativeOverlayService,
    rx: mpsc::Receiver<HostCmd>,
    shutdown_flag: Arc<AtomicBool>,
    active: Active,
    active_cleared: Arc<Condvar>,
    live_audio: Arc<Mutex<Option<Arc<LiveAudioBridge>>>>,
    voice_player: Arc<NativeVoicePlayer>,
    voice_enabled: Arc<AtomicBool>,
    raixis_profile: Arc<Mutex<Option<RaixisProfile>>>,
) {
    let _com = freefall_windows::win::init().ok();

    let mut session: Option<PersistentSession> = None;
    let mut pending_cmd: Option<HostCmd> = None;

    loop {
        if shutdown_flag.load(Ordering::Acquire) {
            if let Ok(mut g) = live_audio.lock() {
                *g = None;
            }
            session.take();
            break;
        }
        let next = match pending_cmd.take() {
            Some(cmd) => Ok(cmd),
            None => rx.recv_timeout(Duration::from_millis(120)),
        };
        match next {
            Ok(HostCmd::Shutdown) => {
                shutdown_flag.store(true, Ordering::Release);
                if let Ok(mut g) = live_audio.lock() {
                    *g = None;
                }
                session.take();
                break;
            }
            Ok(HostCmd::Disconnect) => {
                if let Some(ref mut s) = session {
                    s.client.stop_capture();
                }
                overlay.clear();
                if let Ok(mut g) = live_audio.lock() {
                    *g = None;
                }
                session.take();
            }
            Ok(HostCmd::DismissInk { latest }) => {
                if let Some(s) = &mut session {
                    let _ = if latest {
                        s.client.dismiss_latest()
                    } else {
                        s.client.dismiss_ink()
                    };
                }
            }
            Ok(HostCmd::MemorySync { text, enabled, clear }) => {
                if let Some(ref mut s) = session
                    && s.client.send_memory_set(&text, enabled, clear).is_err()
                {
                    session = None;
                }
            }
            Ok(HostCmd::UiAction { app, action }) => {
                let connected = session
                    .as_ref()
                    .filter(|s| !s.sender.is_closed() && s.sender.fatal_error().is_none())
                    .map(|s| s.key.mode == Mode::Background);
                let Some(background) = connected else {
                    session = None;
                    crate::log_bridge_note("WARNING", "idle_ui_action_no_session", None, None, None);
                    let _ = app.emit(
                        "progress",
                        json!({"idleUi": true, "event": "error", "text": "当前没有活动会话，请先发起一次任务。"}),
                    );
                    continue;
                };
                match reserve_idle_ui(
                    &active,
                    &active_cleared,
                    &shutdown_flag,
                    &voice_player,
                    &app,
                    background,
                ) {
                    Ok(reservation) => {
                        let res = reservation.run.input.scoped(|| {
                            execute_idle_ui_turn(
                                &reservation.run,
                                &mut session,
                                &app,
                                IdleUiRequest::Action(action),
                                &rx,
                                &shutdown_flag,
                                &mut pending_cmd,
                            )
                        });
                        let res = reservation.run.finish(&mut session, res);
                        if let Some(ref mut s) = session {
                            s.client.stop_capture();
                        }
                        overlay.clear();
                        if let Err(err) = res {
                            crate::log_bridge_note("WARNING", "idle_ui_action_failed", None, None, None);
                            let _ = app.emit("progress", json!({"idleUi": true, "event": "error", "text": err}));
                        }
                        drop(reservation);
                    }
                    Err(_) => {
                        crate::log_bridge_note("WARNING", "idle_ui_action_reserve_failed", None, None, None);
                    }
                }
            }
            Ok(HostCmd::AnswerInsert { app, text }) => {
                let connected = session
                    .as_ref()
                    .filter(|s| !s.sender.is_closed() && s.sender.fatal_error().is_none())
                    .map(|s| s.key.mode == Mode::Background);
                let Some(background) = connected else {
                    session = None;
                    crate::log_bridge_note("WARNING", "idle_answer_insert_no_session", None, None, None);
                    let _ = app.emit(
                        "progress",
                        json!({"idleUi": true, "event": "error", "text": "当前没有活动会话，请先发起一次任务。"}),
                    );
                    continue;
                };
                match reserve_idle_ui(
                    &active,
                    &active_cleared,
                    &shutdown_flag,
                    &voice_player,
                    &app,
                    background,
                ) {
                    Ok(reservation) => {
                        let res = reservation.run.input.scoped(|| {
                            execute_idle_ui_turn(
                                &reservation.run,
                                &mut session,
                                &app,
                                IdleUiRequest::AnswerInsert(text),
                                &rx,
                                &shutdown_flag,
                                &mut pending_cmd,
                            )
                        });
                        let res = reservation.run.finish(&mut session, res);
                        if let Some(ref mut s) = session {
                            s.client.stop_capture();
                        }
                        overlay.clear();
                        if let Err(err) = res {
                            crate::log_bridge_note("WARNING", "idle_answer_insert_failed", None, None, None);
                            let _ = app.emit("progress", json!({"idleUi": true, "event": "error", "text": err}));
                        }
                        drop(reservation);
                    }
                    Err(_) => {
                        crate::log_bridge_note("WARNING", "idle_answer_insert_reserve_failed", None, None, None);
                    }
                }
            }
            Ok(HostCmd::LiveAudio { .. }) | Ok(HostCmd::LiveText { .. }) | Ok(HostCmd::ConfirmDecision { .. }) => {
                // Late control messages arriving after a run already exited are safely ignored.
            }
            Ok(HostCmd::RunTask { run, app, req, reply }) => {
                if req["op"] == "voice" {
                    let result = run.input.scoped(|| {
                        let model = recording_model(&req, official)?;
                        if model == "raixis" {
                            let p = raixis_profile.lock().map_err(|_| "账号状态异常")?;
                            p.as_ref().ok_or("请先登录锐识账号。")?.validate_for_run()?;
                        }
                        let pcm = req["pcm"]
                            .as_str()
                            .and_then(crate::decode_pcm)
                            .ok_or("录音格式无效。")?;
                        let service = resolve_service(&req, official)?;
                        let (s, _) = ensure_connected_session(
                            &run,
                            &mut session,
                            official,
                            &overlay,
                            &app,
                            &req,
                            &service,
                            &shutdown_flag,
                            &voice_player,
                            &voice_enabled,
                        )?;
                        transcribe_recording(&run, s, model, &pcm)
                    });
                    let result = run.finish(&mut session, result);
                    if req["speech"] == "raixis" {
                        mark_raixis_profile_stale(&raixis_profile);
                    }
                    let _ = reply.send(result);
                    continue;
                }
                let started = SystemTime::now();
                let res = run.input.scoped(|| {
                    execute_task(
                        &run,
                        &mut session,
                        official,
                        &overlay,
                        &app,
                        &req,
                        &rx,
                        &shutdown_flag,
                        &voice_player,
                        &voice_enabled,
                        &raixis_profile,
                    )
                });
                let res = run.finish(&mut session, res);
                if let Some(ref mut s) = session {
                    s.client.stop_capture();
                }
                overlay.clear();
                let (status_str, result_str) = match &res {
                    Ok(val) => (
                        if val["needs_input"] == true {
                            "needs_input"
                        } else {
                            "done"
                        },
                        val["text"].as_str().unwrap_or("").to_string(),
                    ),
                    Err(err) => (
                        if err.starts_with("已停止") || err.starts_with("已取消") || err.starts_with("已连续")
                        {
                            "stopped"
                        } else {
                            "error"
                        },
                        err.clone(),
                    ),
                };
                if let Ok(paths) = BrainRuntimePaths::discover_desktop() {
                    if let Err(message) =
                        record_task_history(&paths.service_home, &req, status_str, &result_str, started)
                    {
                        let _ = app.emit_to("main", "storage-warning", message);
                    }
                }
                if req["provider"].as_str().unwrap_or("raixis") == "raixis"
                    || res.as_ref().is_err_and(|e| is_auth_or_billing_error(e))
                {
                    mark_raixis_profile_stale(&raixis_profile);
                }
                let _ = app.emit_to("main", "memory-changed", ());
                let _ = reply.send(res);
                if shutdown_flag.load(Ordering::Acquire) {
                    session.take();
                    break;
                }
            }
            Ok(HostCmd::RunLive { run, app, req, reply }) => {
                let res = run.input.scoped(|| {
                    execute_live(
                        &run,
                        &mut session,
                        official,
                        &overlay,
                        &app,
                        &req,
                        &rx,
                        &shutdown_flag,
                        &live_audio,
                        &voice_player,
                        &voice_enabled,
                        &raixis_profile,
                    )
                });
                let res = run.finish(&mut session, res);
                if let Some(ref mut s) = session {
                    s.client.stop_capture();
                }
                overlay.clear();
                if let Ok(mut g) = live_audio.lock() {
                    *g = None;
                }
                app.state::<NativeAudioService>().interrupt();
                voice_player.flush();
                mark_raixis_profile_stale(&raixis_profile);
                let _ = app.emit_to("main", "memory-changed", ());
                let _ = reply.send(res);
                if shutdown_flag.load(Ordering::Acquire) {
                    session.take();
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Idle keepalive: drain pings or detect disconnected resident Brain cleanly.
                if session.as_mut().is_some_and(|s| {
                    // There is no active generation. Never execute a late
                    // command or replay voice while keeping the socket warm.
                    freefall_windows::win::desktop_guard::require_session().is_err()
                        || s.sender.is_closed()
                        || s.sender.fatal_error().is_some()
                        || s.client.discard_idle().is_err()
                }) {
                    session = None;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                session.take();
                break;
            }
        }
    }
}

struct ResolvedService {
    provider: String,
    spec: String,
    base_url: Option<String>,
    keys: BTreeMap<String, String>,
}

struct ResolvedScope {
    private: Option<(TargetBinding, String)>,
    description: String,
    scope_tag: String,
}

#[allow(clippy::too_many_arguments)]
fn ensure_connected_session<'a>(
    run: &Arc<Run>,
    slot: &'a mut Option<PersistentSession>,
    official: bool,
    overlay: &NativeOverlayService,
    app: &AppHandle,
    req: &Value,
    service: &ResolvedService,
    shutdown_flag: &AtomicBool,
    voice_player: &Arc<NativeVoicePlayer>,
    voice_enabled: &Arc<AtomicBool>,
) -> Result<(&'a mut PersistentSession, ResolvedScope), String> {
    run.check()?;
    if shutdown_flag.load(Ordering::Acquire) {
        return Err("已停止。".into());
    }
    let mode_str = req["mode"].as_str().unwrap_or("drive");
    let mode = Mode::parse(mode_str).ok_or_else(|| "请检查操作模式。".to_string())?;
    let confirm_risky = confirmation::enabled(req);
    let tolerance_str = req["tolerance"].as_str().unwrap_or("standard").to_string();
    let pointer_visual = req["pointer"].as_bool().unwrap_or(true);

    let scope = resolve_scope(req, mode)?;
    run.check()?;
    if mode == Mode::Drive {
        // Dispatch window style update onto the UI thread instead of calling
        // synchronous cross-thread `SetWindowPos` from the worker thread (avoids AB-BA deadlock).
        let app_ui = app.clone();
        let _ = app.run_on_main_thread(move || {
            if let Some(island_win) = app_ui.get_webview_window("island") {
                island::set_no_activate(&island_win, true);
            }
        });
        if let Some(required_pid) = island::restore_target_pid(req) {
            run.check()?;
            app.state::<island::FocusTracker>().restore_external_focus(required_pid);
        }
    }

    let mut fp = BrainFingerprint::new(service.spec.clone(), official);
    fp.base_url = service.base_url.clone();
    fp.extra_args = vec!["--stt".into(), "off".into()];
    // These local-only settings participate in the resident brain fingerprint.
    // A new live call reads its calibration from disk, never from the WebView.
    if req["op"] == "live" {
        let uid = req["micProfile"].as_str().unwrap_or("default");
        if uid != "default" && (uid.len() != 64 || !uid.bytes().all(|b| b.is_ascii_hexdigit())) {
            return Err("麦克风标识无效，请重新选择设备。".into());
        }
        fp.extra_env.insert("STARDIVE_WINDOWS_MIC".into(), uid.to_owned());
        fp.extra_env.insert(
            "STARDIVE_SPEAKER".into(),
            req["speaker"].as_str().unwrap_or("off").trim().to_owned(),
        );
    }
    if let Some(lang) = req["speechLanguage"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
        fp.extra_env.insert("STARDIVE_SPEECH_LANGUAGE".into(), lang.to_string());
    }
    if let Some(pace) = req["pace"].as_u64() {
        let clamped = pace.min(2);
        fp.extra_env.insert("STARDIVE_PACE".into(), clamped.to_string());
    }
    let _ = app.emit(
        "progress",
        json!({"journalId": req["journalId"], "event": "status", "text": "正在连接本机服务"}),
    );
    let endpoint = app
        .state::<BrainManager>()
        .ensure_running_with_keys(fp, &service.keys)?;
    crate::log_bridge_note(
        "INFO",
        "session_brain_ready",
        None,
        None,
        Some(i64::from(endpoint.port)),
    );

    if shutdown_flag.load(Ordering::Acquire) {
        return Err("已停止。".into());
    }

    run.check()?;
    let desired_key = SessionKey {
        brain_pid: endpoint.pid,
        ws_url: endpoint.ws_url.clone(),
        mode,
        scope_tag: scope.scope_tag.clone(),
        confirm_risky,
        pointer_tolerance: tolerance_str.clone(),
        pointer_visual,
        live: req["op"] == "live",
    };

    let reusable = slot
        .as_ref()
        .is_some_and(|s| s.key == desired_key && !s.sender.is_closed() && s.sender.fatal_error().is_none());

    // Pass the selected display explicitly to WinCapture/WinInput instead of
    // mutating process-wide `STARDIVE_DISPLAY` (avoids UB and child env pollution).
    let display_key = scope.scope_tag.strip_prefix("screen:");

    if !reusable {
        *slot = None;

        let mut backends = freefall_windows::win::backends_with_overlay(
            scope.private.as_ref().map(|(binding, _)| *binding),
            mode == Mode::Background,
            Some(overlay.clone()),
            display_key,
        )?;

        if mode == Mode::Drive && scope.private.is_none() {
            backends.input = Box::new(freefall_windows::win::input::WinInput::desktop_with_display(
                display_key.map(str::to_owned),
            ));
            freefall_windows::win::catalog::prewarm_async();
        }

        run.check()?;
        let mut transport =
            PrioritizedWsTransport::connect(&endpoint.ws_url, CONNECT_TIMEOUT, BackpressureConfig::default())?;
        run.check()?;
        transport.set_media_guard_verdict(freefall_windows::win::desktop_guard::media_verdict);
        let sender = transport.sender();

        let mut cfg = ClientConfig::new(freefall_windows::CLIENT_NAME);
        cfg.mode = mode;
        cfg.scope = scope.capture_scope(backends.capture.selected_display())?;
        confirmation::configure(&mut cfg, confirm_risky);
        cfg.advertise_live = true;
        cfg.advertise_ui_surface = true;
        cfg.advertise_ui_pinned = true;
        cfg.pointer_visual = pointer_visual;
        cfg.takeover_cooldown_secs = 0.45;
        cfg.owner_token = Some(endpoint.owner_token.clone());

        let mut client = Client::new(cfg, transport, backends);
        client.final_gate().bind_run(run.input.token.clone());
        client.set_voice_output(Box::new(SharedVoiceOutput::new(
            Arc::clone(voice_player),
            Arc::clone(voice_enabled),
        )));
        if mode == Mode::Drive {
            client.set_pointer_tolerance(match tolerance_str.as_str() {
                "sensitive" => PointerTolerance::Sensitive,
                "assistive" => PointerTolerance::Assistive,
                _ => PointerTolerance::Standard,
            });
        }

        // Bidirectional owner_nonce / owner_proof HMAC-SHA256 handshake (cancels probe EXE).
        crate::log_bridge_note("INFO", "session_ws_connected", None, None, None);
        let created = client.start(CONNECT_TIMEOUT)?;
        run.check()?;
        crate::log_bridge_note("INFO", "session_created", None, None, None);
        verify_disclosure(&created, service)?;

        *slot = Some(PersistentSession {
            key: desired_key,
            client,
            sender,
            provider: service.provider.clone(),
            provider_spec: service.spec.clone(),
            scope_description: scope.description.clone(),
            created,
        });
    }

    let session = slot.as_mut().expect("session just initialized");
    session.client.reset_stopped_for_new_run();
    run.bind(session)?;
    // Bind the current run before queuing any post-handshake user data.
    if !reusable
        && let Ok(paths) = BrainRuntimePaths::discover_desktop()
        && matches!(service.provider.as_str(), "raixis" | "ark")
        && let Ok(mem) = load_dpapi_memory(&paths.service_home, &service.provider)
    {
        run.check()?;
        if mem.enabled {
            let _ = session.client.send_memory_set(&mem.format_context(), Some(true), None);
        } else {
            let _ = session.client.send_memory_set("", Some(false), None);
        }
    }
    Ok((session, scope))
}

#[allow(clippy::too_many_arguments)]
fn execute_task(
    run: &Arc<Run>,
    slot: &mut Option<PersistentSession>,
    official: bool,
    overlay: &NativeOverlayService,
    app: &AppHandle,
    req: &Value,
    rx: &mpsc::Receiver<HostCmd>,
    shutdown_flag: &AtomicBool,
    voice_player: &Arc<NativeVoicePlayer>,
    voice_enabled: &Arc<AtomicBool>,
    raixis_profile: &Arc<Mutex<Option<RaixisProfile>>>,
) -> Result<Value, String> {
    let text = req["text"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "请输入指令。".to_string())?
        .to_string();
    let journal_id = req["journalId"].as_str().unwrap_or("").to_string();
    journal::append(&journal_id, json!({"event": "embedded_task_start"}));

    let service = resolve_service(req, official)?;
    let profile = if service.provider == "raixis" {
        let prof = raixis_profile.lock().ok().and_then(|g| g.clone());
        if let Some(ref p) = prof {
            p.validate_for_run()?;
        }
        prof
    } else {
        None
    };

    let (session, scope) = ensure_connected_session(
        run,
        slot,
        official,
        overlay,
        app,
        req,
        &service,
        shutdown_flag,
        voice_player,
        voice_enabled,
    )?;

    let _ = app.emit(
        "progress",
        json!({"journalId": req["journalId"], "event": "status", "text": format!("正在处理 · {}", scope.description)}),
    );

    let report = |stage| {
        crate::funnel::report(
            app,
            profile.as_ref(),
            &service.provider,
            stage,
            req["mode"].as_str().unwrap_or("drive"),
        );
    };
    report(crate::funnel::Stage::Share);
    // Windows grants access per capture target. Do not infer permission from the scope picker.
    match session.client.capture_once() {
        Ok(true) => report(crate::funnel::Stage::Permissions),
        Ok(false) => {}
        Err(err) => {
            *slot = None;
            return Err(format!("无法继续捕获所选范围：{err}"));
        }
    }
    if session.client.stopped() {
        return Err("已连续按两次 Esc 停止。".into());
    }

    let live_provider = if service.provider == "raixis" && profile.as_ref().is_some_and(|p| p.qwen_realtime) {
        Some(RAIXIS_QWEN_LIVE)
    } else {
        None
    };
    let live_text = live_provider.is_some();

    run.check()?;
    if let Err(err) = session.client.send_text_with_live_provider(&text, live_provider) {
        *slot = None;
        return Err(format!("本机执行连接中断：{err}"));
    }
    report(crate::funnel::Stage::Command);

    let started = Instant::now();
    let mut pacer = FramePacer::default();
    pacer.note_sent(started, session.client.last_frame_captured_at());
    let mut last_sample = started;
    let mut action_armed_at: Option<Instant> = None;

    let mut answers: Vec<String> = Vec::new();
    let mut needs_input = false;
    let mut question_options: Vec<String> = Vec::new();
    let mut our_task_id: Option<Value> = None;
    let mut task_state: Option<String> = None;
    let mut busy_seen = false;
    let mut last_error: Option<String> = None;
    let mut drop_session = false;
    let mut pending_confirm: Option<Card> = None;

    let outcome: Result<(), String> = loop {
        run.check()?;
        if shutdown_flag.load(Ordering::Acquire) {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = session.client.send_user_stop();
            drop_session = true;
            break Err("已停止。".into());
        }
        if started.elapsed() >= TASK_TIMEOUT {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = session.client.send_user_stop();
            break Err("任务超时，操作结果待核对。".into());
        }

        let mut decision = None;
        // Drain urgent host commands without blocking.
        let mut stop_err: Option<String> = None;
        loop {
            run.check()?;
            match rx.try_recv() {
                Ok(HostCmd::DismissInk { latest }) => {
                    let _ = if latest {
                        session.client.dismiss_latest()
                    } else {
                        session.client.dismiss_ink()
                    };
                }
                Ok(HostCmd::ConfirmDecision { confirm_id, approved }) => {
                    if pending_confirm.as_ref().is_some_and(|c| c.id == confirm_id) {
                        decision.get_or_insert((confirm_id, approved));
                    }
                }
                Ok(HostCmd::MemorySync {
                    text: m,
                    enabled,
                    clear,
                }) => {
                    let _ = session.client.send_memory_set(&m, enabled, clear);
                }
                Ok(HostCmd::UiAction { action, .. }) => {
                    let _ = session.client.send_ui_action(&action);
                }
                Ok(HostCmd::AnswerInsert { text: insert_text, .. }) => {
                    let _ = session.client.send_answer_insert(&insert_text);
                }
                Ok(HostCmd::Disconnect) => {
                    fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
                    let _ = session.client.send_user_stop();
                    drop_session = true;
                    stop_err = Some("已停止。".into());
                    break;
                }
                Ok(HostCmd::Shutdown) | Err(mpsc::TryRecvError::Disconnected) => {
                    // Propagate shutdown via `shutdown_flag` so outer `run_session_worker` exits immediately.
                    shutdown_flag.store(true, Ordering::Release);
                    fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
                    let _ = session.client.send_user_stop();
                    drop_session = true;
                    stop_err = Some("已停止。".into());
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Ok(_) => {}
            }
        }
        if let Some(err) = stop_err {
            break Err(err);
        }

        if let Err(err) = session.client.poll_user() {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            drop_session = true;
            break Err(format!("键鼠安全监控异常：{err}"));
        }
        if session.client.stopped() {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = app.emit_to("island", "ui_surface_escape", json!({}));
            let _ = app.emit_to("pinned", "ui_surface_escape", json!({}));
            break Err("已连续按两次 Esc 停止。".into());
        }

        // Process Stop and physical takeover before acting on a queued click.
        if let Err(err) = poll_confirmation(app, &mut session.client, &mut pending_confirm, decision) {
            drop_session = true;
            break Err(format!("确认回传失败：{err}"));
        }
        let now = Instant::now();
        let mut wait = if session.client.has_pending_inspect() {
            Duration::ZERO
        } else {
            LOCAL_SAMPLE_INTERVAL
                .saturating_sub(now.saturating_duration_since(last_sample))
                .min(Duration::from_millis(25))
        };
        if let Some(due) = pacer.next_due_in(now) {
            wait = wait.min(due);
        }

        if let Some(card) = &pending_confirm {
            wait = wait.min(card.deadline.saturating_duration_since(now));
        }
        let prev_results = session.client.results_total();
        let ev = match session.client.pump(wait) {
            Ok(ev) => ev,
            Err(err) => {
                drop_session = true;
                break Err(format!("本机执行连接中断：{err}"));
            }
        };
        if session.client.stopped() {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = app.emit_to("island", "ui_surface_escape", json!({}));
            let _ = app.emit_to("pinned", "ui_surface_escape", json!({}));
            break Err("已连续按两次 Esc 停止。".into());
        }

        if let Some(ref event) = ev {
            if confirmation::invalidates_card(event) {
                fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            }
            match event {
                BrainEvent::UiSurface(surface) => {
                    emit_ui_surface(app, surface);
                }
                BrainEvent::UiSurfaceClose(close) => {
                    let _ = app.emit_to("island", "ui_surface_close", close);
                    let _ = app.emit_to("pinned", "ui_surface_close", close);
                }
                BrainEvent::Say(s) => {
                    let is_q = s.kind.as_deref() == Some("question");
                    if is_q {
                        needs_input = true;
                        question_options = clean_options(s.options.as_deref());
                    } else {
                        question_options.clear();
                    }
                    answers.push(s.text.clone());
                    let _ = app.emit(
                        "progress",
                        json!({"journalId": req["journalId"], "event": "answer", "text": s.text, "question": is_q, "options": question_options}),
                    );
                }
                BrainEvent::LiveTranscript(tr) if tr.role == Speaker::Agent && tr.is_final == Some(true) => {
                    let is_q = tr.kind.as_deref() == Some("question");
                    if is_q {
                        needs_input = true;
                        question_options = clean_options(tr.options.as_deref());
                    }
                    if !tr.text.trim().is_empty() {
                        answers.push(tr.text.clone());
                        let _ = app.emit(
                            "progress",
                            json!({"journalId": req["journalId"], "event": "answer", "text": tr.text}),
                        );
                    }
                }
                BrainEvent::ConfirmRequest(r) => {
                    begin_island_confirm(
                        app,
                        &mut session.client,
                        &mut pending_confirm,
                        &req["journalId"],
                        &scope.description,
                        r,
                        confirmation::task_limit(req),
                    );
                }
                BrainEvent::Error(e) => {
                    if is_auth_or_billing_error(&e.message)
                        || matches!(e.code.as_str(), "insufficient_credits" | "auth_expired")
                    {
                        mark_raixis_profile_stale(raixis_profile);
                    }
                    last_error = Some(friendly_problem(&e.message, &service.provider));
                    if task_state.is_none()
                        && (e.code == "missing_key"
                            || (live_text
                                && matches!(
                                    e.code.as_str(),
                                    "task" | "insufficient_credits" | "auth_expired" | "live_error"
                                )))
                    {
                        break Err(last_error.clone().unwrap());
                    }
                }
                BrainEvent::Label(l) => {
                    let _ = app.emit(
                        "progress",
                        json!({"journalId": req["journalId"], "event": "status", "text": label_cn(&l.label)}),
                    );
                    if l.label == "Paused" {
                        let was_busy = std::mem::take(&mut busy_seen);
                        if live_text && task_state.is_none() {
                            break Err(last_error.clone().unwrap_or_else(|| "任务已停止。".into()));
                        }
                        if was_busy {
                            match task_state.as_deref() {
                                Some("done") => break Ok(()),
                                Some("stopped") => {
                                    break Err(last_error.clone().unwrap_or_else(|| "任务已停止。".into()));
                                }
                                _ => {}
                            }
                        }
                    } else if l.label == "Listening" {
                        if std::mem::take(&mut busy_seen) {
                            if live_text && task_state.is_none() {
                                break Ok(());
                            }
                            match task_state.as_deref() {
                                Some("done") => break Ok(()),
                                Some("stopped") => {
                                    break Err(last_error.clone().unwrap_or_else(|| "任务已停止。".into()));
                                }
                                _ => {}
                            }
                        }
                    } else {
                        busy_seen = true;
                    }
                }
                BrainEvent::TaskUpdated(t) => {
                    if our_task_id.is_none() && t.origin.as_deref() == Some("model") {
                        // Ignore unrelated model tasks.
                    } else {
                        if our_task_id.is_none() && t.state == "active" && t.title == text {
                            our_task_id = Some(t.task_id.clone());
                        }
                        let mine = match &our_task_id {
                            Some(id) => *id == t.task_id,
                            None => t.title == text,
                        };
                        if mine && (our_task_id.is_some() || matches!(t.state.as_str(), "done" | "stopped")) {
                            task_state = Some(t.state.clone());
                        }
                        if mine && !busy_seen {
                            match task_state.as_deref() {
                                Some("done") => break Ok(()),
                                Some("stopped") => {
                                    break Err(last_error.clone().unwrap_or_else(|| "任务已停止。".into()));
                                }
                                _ => {}
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Frame pacing refresh while task executes.
        if let Err(err) = step_frame_pacer(
            &mut session.client,
            &mut pacer,
            &mut last_sample,
            &mut action_armed_at,
            prev_results,
            ev.as_ref(),
        ) {
            drop_session = true;
            break Err(format!("画面捕获中断：{err}"));
        }
    };

    if let Some(ref mut s) = *slot {
        fail_closed_confirm(app, &mut s.client, &mut pending_confirm);
        let _ = s.client.release_input();
    } else if let Some(card) = pending_confirm.take() {
        dismiss_card(app, &card, false);
    }
    if drop_session {
        *slot = None;
    }
    journal::append(
        &journal_id,
        json!({"event": "embedded_task_exit", "ok": outcome.is_ok()}),
    );

    outcome?;

    // Record completed user task into local DPAPI memory so Settings UI stays in sync.
    if let Ok(paths) = BrainRuntimePaths::discover_desktop()
        && matches!(service.provider.as_str(), "raixis" | "ark")
    {
        match record_memory(&paths.service_home, &service.provider, &text) {
            Ok(Some(mem)) => {
                if let Some(ref mut s) = *slot {
                    let _ = s.client.send_memory_set(&mem.format_context(), Some(mem.enabled), None);
                }
            }
            Err(message) => {
                let _ = app.emit_to("main", "storage-warning", message);
            }
            Ok(None) => {}
        }
    }

    let mut out = json!({
        "text": if answers.is_empty() {
            "任务已结束，请核对结果。".to_string()
        } else {
            answers.join("\n")
        },
        "needs_input": needs_input,
    });
    if !question_options.is_empty() {
        out["options"] = json!(question_options);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn execute_live(
    run: &Arc<Run>,
    slot: &mut Option<PersistentSession>,
    official: bool,
    overlay: &NativeOverlayService,
    app: &AppHandle,
    req: &Value,
    rx: &mpsc::Receiver<HostCmd>,
    shutdown_flag: &AtomicBool,
    live_audio: &Arc<Mutex<Option<Arc<LiveAudioBridge>>>>,
    voice_player: &Arc<NativeVoicePlayer>,
    voice_enabled: &Arc<AtomicBool>,
    raixis_profile: &Arc<Mutex<Option<RaixisProfile>>>,
) -> Result<Value, String> {
    let stream_id = req["stream"]
        .as_str()
        .filter(|s| s.len() == 36)
        .ok_or_else(|| "实时语音会话标识无效。".to_string())?
        .to_string();
    let provider_name = req["provider"].as_str().unwrap_or("raixis");
    if provider_name != "raixis" {
        return Err("StarDive 仅支持通过锐识网关使用连续语音，请从小岛使用前台或后台模式。".into());
    }
    let speech = match req.get("speech") {
        None | Some(Value::Null) => "raixis-live",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => "",
    };
    // Never reinterpret a stale on-device preference as permission for cloud audio.
    validate_live_speech_mode(speech)?;

    let paths = BrainRuntimePaths::discover_desktop()?;
    let _speaker = validate_speaker_mode(req, &paths.service_home)?;

    let profile = raixis_profile.lock().ok().and_then(|g| g.clone());
    if let Some(ref p) = profile {
        p.validate_for_run()?;
    }

    let (live_provider, speak_voice, hosted) =
        if speech == "raixis-live" && profile.as_ref().is_some_and(|p| p.signed && p.realtime) {
            if profile.as_ref().is_some_and(|p| p.qwen_realtime) {
                // Fast-brain (ADR 0002): Audio In Only (`speak: false`).
                (RAIXIS_QWEN_LIVE, false, true)
            } else {
                // Seed-Realtime: native WASAPI streaming downlink voice (`speak: true`).
                (RAIXIS_REALTIME_LIVE, true, true)
            }
        } else {
            (RAIXIS_SEED, false, false)
        };

    voice_enabled.store(speak_voice, Ordering::Release);
    let _ = app.emit_to(
        "island",
        "live",
        json!({"stream": stream_id, "kind": "route", "hosted": hosted}),
    );

    let service = resolve_service(req, official)?;
    let (session, scope) = ensure_connected_session(
        run,
        slot,
        official,
        overlay,
        app,
        req,
        &service,
        shutdown_flag,
        voice_player,
        voice_enabled,
    )?;

    if session.created.voice_local == Some(true) {
        return Err("本机服务已启用本地转写，无法开启连续语音。".into());
    }

    let report = |stage| {
        crate::funnel::report(
            app,
            profile.as_ref(),
            &service.provider,
            stage,
            req["mode"].as_str().unwrap_or("drive"),
        );
    };
    report(crate::funnel::Stage::Share);
    // Windows grants access per capture target. Do not infer permission from the scope picker.
    match session.client.capture_once() {
        Ok(true) => report(crate::funnel::Stage::Permissions),
        Ok(false) => {}
        Err(err) => {
            *slot = None;
            return Err(format!("无法继续捕获所选范围：{err}"));
        }
    }
    crate::log_bridge_note("INFO", "live_capture_ok", Some("live"), None, None);
    if session.client.stopped() {
        return Err("已连续按两次 Esc 停止。".into());
    }

    // Bind 20 ms raw WASAPI capture directly to `PrioritizedSender` (kind 2 binary frames)
    // with a dedicated per-run error channel decoupled from `HostCmd`.
    let (audio_err_tx, audio_err_rx) = mpsc::sync_channel::<String>(1);
    let bridge = Arc::new(LiveAudioBridge {
        run: run.input.token.clone(),
        stream_id: stream_id.clone(),
        sender: session.sender.clone(),
        started: session.client.started_at(),
        seq: AtomicU32::new(0),
        active: AtomicBool::new(false),
        error_tx: audio_err_tx,
    });
    if let Ok(mut g) = live_audio.lock() {
        *g = Some(Arc::clone(&bridge));
    }

    // Drain any stray idle events before starting a new live turn.
    if !drain_live_backlog(&mut session.client) {
        *slot = None;
        return Err("旧语音会话未清空，请重新提交。".into());
    }
    run.check()?;
    let _ = app.emit(
        "progress",
        json!({"journalId": req["journalId"], "event": "status", "text": "正在启动语音"}),
    );
    if let Err(err) = session.client.start_live(Some(live_provider), speak_voice) {
        *slot = None;
        return Err(format!("实时语音启动失败：{err}"));
    }
    crate::log_bridge_note("INFO", "live_start_sent", Some("live"), None, None);

    let started = Instant::now();
    let mut saw_live_state = false;
    let mut resuming_audio = false;
    let mut need_stop_drain = false;
    let mut pacer = FramePacer::default();
    pacer.note_sent(started, session.client.last_frame_captured_at());
    let mut last_sample = started;
    let mut action_armed_at: Option<Instant> = None;
    let mut task_active = false;
    let mut muted = false;
    let mut last_answers: Vec<String> = Vec::new();
    let mut end_error: Option<String> = None;
    let mut ended_muted = false;
    let live_max = freefall_client_core::runner::live_max_duration();
    let mut hit_limit = false;
    let mut pending_confirm: Option<Card> = None;
    let mut card_audio_floor = u32::MAX;
    let mut spoken_answer = None;

    loop {
        run.check()?;
        if shutdown_flag.load(Ordering::Acquire) {
            bridge.active.store(false, Ordering::Release);
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = session.client.stop_live(false);
            let _ = session.client.release_input();
            *slot = None;
            return Err("已停止。".into());
        }
        if let Ok(error) = audio_err_rx.try_recv() {
            bridge.active.store(false, Ordering::Release);
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = session.client.release_input();
            *slot = None;
            return Err(format!("实时音频通道已断开：{error}"));
        }
        if !saw_live_state && started.elapsed() >= LIVE_START_TIMEOUT {
            crate::log_bridge_note("WARNING", "live_start_timeout", Some("live"), None, None);
            bridge.active.store(false, Ordering::Release);
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = session.client.stop_live(false);
            let _ = session.client.release_input();
            *slot = None;
            return Err("实时语音启动超时，请重试。".into());
        }
        if live_max.is_some_and(|limit| started.elapsed() >= limit) {
            hit_limit = true;
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = session.client.stop_live(false);
            need_stop_drain = true;
            break;
        }

        let mut decision = spoken_answer.take();
        // Process urgent host commands (`LiveAudio`, `LiveText`, `ConfirmDecision`, `MemorySync`).
        let mut stop_now = false;
        loop {
            run.check()?;
            match rx.try_recv() {
                Ok(HostCmd::LiveAudio { stream_id: sid, active }) if sid == stream_id => {
                    if !active {
                        muted = true;
                        resuming_audio = false;
                        bridge.active.store(false, Ordering::Release);
                        bridge.sender.clear_pending_media();
                        voice_player.flush();
                        let keep = task_active;
                        if let Err(err) = session.client.stop_live(keep) {
                            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
                            let _ = session.client.release_input();
                            *slot = None;
                            return Err(format!("实时语音控制失败：{err}"));
                        }
                        if keep {
                            let _ = app.emit_to(
                                "island",
                                "live",
                                json!({"stream": stream_id, "kind": "audio_paused", "paused": true}),
                            );
                        } else {
                            ended_muted = true;
                            let _ = app.emit_to(
                                "island",
                                "live",
                                json!({"stream": stream_id, "kind": "state", "on": false}),
                            );
                            need_stop_drain = true;
                            stop_now = true;
                            break;
                        }
                    } else if let Err(err) = session.client.start_live(Some(live_provider), speak_voice) {
                        // Roll back muted state when resuming audio fails so UI and host stay in sync.
                        muted = true;
                        resuming_audio = false;
                        bridge.active.store(false, Ordering::Release);
                        let _ = app.emit_to(
                            "island",
                            "live",
                            json!({
                                "stream": stream_id,
                                "kind": "audio_paused",
                                "paused": true,
                                "error": format!("恢复收音失败：{err}")
                            }),
                        );
                    } else {
                        // Wait for Brain `live.state(on=True)` before enabling uplink PCM frames.
                        muted = false;
                        resuming_audio = true;
                    }
                }
                Ok(HostCmd::LiveText { stream_id: sid, text }) if sid == stream_id => {
                    fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
                    if let Err(err) = session.client.send_text(&text) {
                        let _ = session.client.release_input();
                        *slot = None;
                        return Err(format!("实时文本发送失败：{err}"));
                    }
                    report(crate::funnel::Stage::Command);
                }
                Ok(HostCmd::DismissInk { latest }) => {
                    let _ = if latest {
                        session.client.dismiss_latest()
                    } else {
                        session.client.dismiss_ink()
                    };
                }
                Ok(HostCmd::ConfirmDecision { confirm_id, approved }) => {
                    if pending_confirm.as_ref().is_some_and(|c| c.id == confirm_id) {
                        decision.get_or_insert((confirm_id, approved));
                    }
                }
                Ok(HostCmd::MemorySync {
                    text: m,
                    enabled,
                    clear,
                }) => {
                    let _ = session.client.send_memory_set(&m, enabled, clear);
                }
                Ok(HostCmd::UiAction { action, .. }) => {
                    let _ = session.client.send_ui_action(&action);
                }
                Ok(HostCmd::AnswerInsert { text: insert_text, .. }) => {
                    let _ = session.client.send_answer_insert(&insert_text);
                }
                Ok(HostCmd::Disconnect) => {
                    bridge.active.store(false, Ordering::Release);
                    fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
                    let _ = session.client.stop_live(false);
                    let _ = session.client.release_input();
                    *slot = None;
                    return Err("已停止。".into());
                }
                Ok(HostCmd::Shutdown) | Err(mpsc::TryRecvError::Disconnected) => {
                    // Propagate shutdown via `shutdown_flag` so outer `run_session_worker` exits immediately.
                    shutdown_flag.store(true, Ordering::Release);
                    bridge.active.store(false, Ordering::Release);
                    fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
                    let _ = session.client.stop_live(false);
                    let _ = session.client.release_input();
                    *slot = None;
                    return Err("已停止。".into());
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Ok(_) => {}
            }
        }
        if stop_now {
            break;
        }

        if let Err(err) = session.client.poll_user() {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = session.client.release_input();
            *slot = None;
            return Err(format!("键鼠安全监控异常：{err}"));
        }
        if session.client.stopped() {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = app.emit_to("island", "ui_surface_escape", json!({}));
            let _ = app.emit_to("pinned", "ui_surface_escape", json!({}));
            let _ = session.client.stop_live(false);
            let _ = session.client.release_input();
            if !drain_live_stop_ack(&mut session.client, LIVE_STOP_DRAIN_TIMEOUT) {
                *slot = None;
            }
            return Err("已连续按两次 Esc 停止。".into());
        }

        // Process Stop and physical takeover before acting on a queued click.
        if let Err(err) = poll_confirmation(app, &mut session.client, &mut pending_confirm, decision) {
            let _ = session.client.release_input();
            *slot = None;
            return Err(format!("确认回传失败：{err}"));
        }
        let now = Instant::now();
        let mut wait = if session.client.has_pending_inspect() {
            Duration::ZERO
        } else {
            LOCAL_SAMPLE_INTERVAL
                .saturating_sub(now.saturating_duration_since(last_sample))
                .min(Duration::from_millis(20))
        };
        if let Some(due) = pacer.next_due_in(now) {
            wait = wait.min(due);
        }

        if let Some(card) = &pending_confirm {
            wait = wait.min(card.deadline.saturating_duration_since(now));
        }
        let prev_results = session.client.results_total();
        let ev = match session.client.pump(wait) {
            Ok(ev) => ev,
            Err(err) => {
                if let Some(card) = pending_confirm.take() {
                    dismiss_card(app, &card, false);
                }
                let _ = session.client.release_input();
                *slot = None;
                return Err(format!("实时连接已断开：{err}"));
            }
        };
        if session.client.stopped() {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            let _ = app.emit_to("island", "ui_surface_escape", json!({}));
            let _ = app.emit_to("pinned", "ui_surface_escape", json!({}));
            let _ = session.client.stop_live(false);
            let _ = session.client.release_input();
            if !drain_live_stop_ack(&mut session.client, LIVE_STOP_DRAIN_TIMEOUT) {
                *slot = None;
            }
            return Err("已连续按两次 Esc 停止。".into());
        }

        if let Some(ref event) = ev {
            if confirmation::invalidates_card(event) {
                fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            }
            match event {
                BrainEvent::UiSurface(surface) => {
                    emit_ui_surface(app, surface);
                }
                BrainEvent::UiSurfaceClose(close) => {
                    let _ = app.emit_to("island", "ui_surface_close", close);
                    let _ = app.emit_to("pinned", "ui_surface_close", close);
                }
                BrainEvent::LiveState(st) => {
                    saw_live_state = true;
                    crate::log_bridge_note(
                        "INFO",
                        if st.on { "live_state_on" } else { "live_state_off" },
                        Some("live"),
                        None,
                        None,
                    );
                    if !st.on && st.task_active == Some(true) {
                        muted = true;
                        resuming_audio = false;
                        bridge.active.store(false, Ordering::Release);
                        let _ = app.emit_to(
                            "island",
                            "live",
                            json!({"stream": stream_id, "kind": "audio_paused", "paused": true}),
                        );
                    } else {
                        let live_on = st.on;
                        if let Some(active) = st.task_active {
                            task_active = active;
                        }
                        bridge.active.store(live_on && !muted, Ordering::Release);
                        if live_on && !muted && resuming_audio {
                            resuming_audio = false;
                            let _ = app.emit_to(
                                "island",
                                "live",
                                json!({"stream": stream_id, "kind": "audio_paused", "paused": false}),
                            );
                        }
                        let _ = app.emit_to(
                            "island",
                            "live",
                            json!({"stream": stream_id, "kind": "state", "on": live_on}),
                        );
                        if !live_on {
                            if let Some(err) = st.error.as_deref().filter(|e| !e.is_empty()) {
                                if is_auth_or_billing_error(err) {
                                    mark_raixis_profile_stale(raixis_profile);
                                }
                                end_error = Some(friendly_problem(err, "raixis"));
                            } else if muted {
                                ended_muted = true;
                            }
                            break;
                        }
                    }
                }
                BrainEvent::LiveTranscript(tr) if tr.confirm_id.is_some() => {
                    if let Some(card) = &pending_confirm
                        && Instant::now() < card.deadline
                        && session.client.review_active(&card.wire_id)
                        && bridge.active.load(Ordering::Acquire)
                        && let Some(approved) =
                            spoken_decision(tr, &card.wire_id, card_audio_floor, bridge.seq.load(Ordering::Acquire))
                    {
                        // Drain Stop, disconnect and physical takeover before a spoken answer, too.
                        spoken_answer = Some((card.id.clone(), approved));
                    }
                }
                BrainEvent::LiveTranscript(tr) => {
                    let role = match tr.role {
                        Speaker::User => "user",
                        Speaker::Agent => "agent",
                    };
                    let is_final = tr.is_final == Some(true);
                    if crate::funnel::final_voice(bridge.active.load(Ordering::Acquire), role, is_final, tr.after_reply)
                    {
                        report(crate::funnel::Stage::Command);
                    }
                    let is_question = role == "agent" && tr.kind.as_deref() == Some("question");
                    let options = if is_question {
                        clean_options(tr.options.as_deref())
                    } else {
                        Vec::new()
                    };
                    if role == "agent" && is_final && !tr.text.trim().is_empty() {
                        last_answers.push(tr.text.clone());
                    }
                    let mut payload = json!({
                        "stream": stream_id,
                        "kind": "transcript",
                        "role": role,
                        "final": is_final,
                        "text": tr.text.chars().take(400).collect::<String>(),
                    });
                    if is_question {
                        payload["question"] = json!(true);
                        if !options.is_empty() {
                            payload["options"] = json!(options);
                        }
                    }
                    if tr.after_reply == Some(true) {
                        payload["after_reply"] = json!(true);
                    }
                    if tr.acting == Some(true) {
                        payload["acting"] = json!(true);
                    }
                    let _ = app.emit_to("island", "live", payload);
                }
                BrainEvent::LiveActivity(act) => {
                    if crate::funnel::voice_end(act.who.as_deref(), act.active, act.manual_input) {
                        report(crate::funnel::Stage::Command);
                    }
                    if act.interrupted == Some(true) {
                        let _ = app.emit_to("island", "live", json!({"stream": stream_id, "kind": "interrupted"}));
                    } else if act.who.as_deref() == Some("user") && act.active == Some(false) {
                        let _ = app.emit_to("island", "live", json!({"stream": stream_id, "kind": "user_turn"}));
                    }
                }
                BrainEvent::TaskUpdated(t) => {
                    if let Some(stage) = crate::funnel::Stage::user_task(&t.state, t.origin.as_deref()) {
                        report(stage);
                    }
                    task_active = t.state == "active";
                    let _ = app.emit_to(
                        "island",
                        "live",
                        json!({"stream": stream_id, "kind": "task", "state": t.state}),
                    );
                }
                BrainEvent::Label(l) => {
                    if matches!(l.label.as_str(), "Listening" | "Working") {
                        let _ = app.emit_to(
                            "island",
                            "live",
                            json!({"stream": stream_id, "kind": "status", "label": l.label}),
                        );
                    }
                }
                BrainEvent::Say(s) => {
                    if !s.text.trim().is_empty() {
                        last_answers.push(s.text.clone());
                        let is_q = s.kind.as_deref() == Some("question");
                        let options = if is_q {
                            clean_options(s.options.as_deref())
                        } else {
                            Vec::new()
                        };
                        let mut payload = json!({
                            "stream": stream_id,
                            "kind": "transcript",
                            "role": "agent",
                            "final": true,
                            "text": s.text.chars().take(400).collect::<String>(),
                        });
                        if is_q {
                            payload["question"] = json!(true);
                            if !options.is_empty() {
                                payload["options"] = json!(options);
                            }
                        }
                        let _ = app.emit_to("island", "live", payload);
                    }
                }
                BrainEvent::ConfirmRequest(r) => {
                    // No speech already in flight can authorize this card. Discard 300 ms of settling audio.
                    voice_player.flush();
                    card_audio_floor = bridge.seq.load(Ordering::Acquire).saturating_add(15);
                    begin_island_confirm(
                        app,
                        &mut session.client,
                        &mut pending_confirm,
                        &req["journalId"],
                        &scope.description,
                        r,
                        confirmation::LIVE_LIMIT,
                    );
                }
                BrainEvent::Error(e) => {
                    if is_auth_or_billing_error(&e.message)
                        || matches!(e.code.as_str(), "insufficient_credits" | "auth_expired")
                    {
                        mark_raixis_profile_stale(raixis_profile);
                    }
                    let msg = friendly_problem(&e.message, "raixis");
                    let _ = app.emit_to(
                        "island",
                        "live",
                        json!({"stream": stream_id, "kind": "turn_error", "text": msg}),
                    );
                }
                _ => {}
            }
        }

        if let Err(err) = step_frame_pacer(
            &mut session.client,
            &mut pacer,
            &mut last_sample,
            &mut action_armed_at,
            prev_results,
            ev.as_ref(),
        ) {
            fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
            *slot = None;
            return Err(format!("画面捕获中断：{err}"));
        }
    }

    bridge.active.store(false, Ordering::Release);
    fail_closed_confirm(app, &mut session.client, &mut pending_confirm);
    let _ = session.client.release_input();
    if need_stop_drain && !drain_live_stop_ack(&mut session.client, LIVE_STOP_DRAIN_TIMEOUT) {
        *slot = None;
    }

    if let Some(err) = end_error {
        return Err(err);
    }
    if hit_limit {
        return Ok(json!({
            "text": "本次通话已达到设定时限，已停止共享。请核对最后一步。",
            "limit": true,
        }));
    }
    if ended_muted {
        return Ok(json!({
            "text": if last_answers.is_empty() {
                "已暂停聆听，停止语音和画面共享。".to_string()
            } else {
                last_answers.join("\n")
            },
            "muted": true,
        }));
    }
    Ok(json!({
        "text": if last_answers.is_empty() {
            "已停止语音和画面共享。".to_string()
        } else {
            last_answers.join("\n")
        }
    }))
}

fn step_frame_pacer(
    client: &mut Client<PrioritizedWsTransport>,
    pacer: &mut FramePacer,
    last_sample: &mut Instant,
    action_armed_at: &mut Option<Instant>,
    prev_results: usize,
    ev: Option<&BrainEvent>,
) -> Result<(), String> {
    let now = Instant::now();
    let mut flush_now = false;
    if let Some(posted) = client.take_action_posted_at() {
        *action_armed_at = Some(posted);
        if pacer.note_boundary(Some(posted), true) {
            flush_now = true;
        }
    } else if prev_results != client.results_total() {
        *action_armed_at = Some(now);
        if pacer.note_boundary(Some(now), true) {
            flush_now = true;
        }
    }
    if matches!(ev, Some(BrainEvent::Label(l)) if matches!(l.label.as_str(), "Listening" | "Thinking"))
        && pacer.note_boundary(None, false)
    {
        flush_now = true;
    }

    if let Some(max_edge) = client.take_pending_inspect() {
        pacer.note_attempt(now);
        if client.capture_inspect(max_edge)? {
            if !client.last_inspect_was_roi() {
                let done = Instant::now();
                pacer.note_sent(done, client.last_frame_captured_at());
                if !pacer.has_action_boundary() {
                    *action_armed_at = None;
                }
                *last_sample = done;
            }
            return Ok(());
        }
    }

    if flush_now {
        pacer.note_attempt(now);
        let _ = client.capture_once()?;
        let done = Instant::now();
        pacer.note_sent(done, client.last_frame_captured_at());
        if !pacer.has_action_boundary() {
            *action_armed_at = None;
        }
        *last_sample = done;
        return Ok(());
    }

    if now.saturating_duration_since(*last_sample) >= LOCAL_SAMPLE_INTERVAL
        || pacer.next_due_in(now).is_some_and(|d| d.is_zero())
        || action_armed_at.is_some()
    {
        *last_sample = now;
        match client.sample_for_pacing()? {
            SampleResult::Unsupported => {
                if pacer.next_due_in(now).is_some_and(|d| d.is_zero()) {
                    pacer.note_attempt(now);
                    let _ = client.capture_once()?;
                    let done = Instant::now();
                    pacer.note_sent(done, client.last_frame_captured_at());
                }
            }
            SampleResult::Sampled {
                changed, captured_at, ..
            } => {
                if pacer.on_sample(changed, now, captured_at, false) == PaceDecision::SendNow {
                    pacer.note_attempt(now);
                    let _ = client.capture_once()?;
                    let done = Instant::now();
                    pacer.note_sent(done, client.last_frame_captured_at());
                    if !pacer.has_action_boundary() {
                        *action_armed_at = None;
                    }
                }
            }
            SampleResult::Idle { captured_at } => {
                let confirmed_idle = action_armed_at
                    .filter(|&posted| now.saturating_duration_since(posted) >= ACTION_IDLE_CONFIRM)
                    .map(|_| now);
                if pacer.on_idle(now, confirmed_idle.or(captured_at)) == PaceDecision::SendNow {
                    pacer.note_attempt(now);
                    let prev_cap = client.last_frame_captured_at();
                    let _ = if confirmed_idle.is_some() {
                        client.capture_idle_confirm()?
                    } else {
                        client.capture_once()?
                    };
                    let done = Instant::now();
                    let sent_cap = client.last_frame_captured_at();
                    pacer.note_sent(done, sent_cap);
                    if !pacer.has_action_boundary() || (confirmed_idle.is_some() && sent_cap == prev_cap) {
                        *action_armed_at = None;
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Service / Scope / Disclosure / DPAPI / Memory / Confirm helpers
// ---------------------------------------------------------------------------

fn resolve_service(req: &Value, official: bool) -> Result<ResolvedService, String> {
    let provider = req["provider"].as_str().unwrap_or("raixis").trim();
    if provider == "raixis" {
        return Ok(ResolvedService {
            provider: "raixis".into(),
            spec: RAIXIS_SEED.into(),
            base_url: None,
            keys: BTreeMap::new(),
        });
    }
    if official {
        return Err("官方版仅支持锐识账号接入，请先登录锐识账号。".into());
    }
    let paths = BrainRuntimePaths::discover_desktop()?;
    resolve_oss_service(provider, req, &paths.service_home)
}

fn resolve_oss_service(provider: &str, req: &Value, service_home: &Path) -> Result<ResolvedService, String> {
    let base_url = req["baseUrl"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(validate_base_url)
        .transpose()?;

    if provider == "ollama" {
        let raw_model = req["model"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| req["ollamaModel"].as_str())
            .unwrap_or("");
        let model = validate_model_id("ollama", raw_model)?;
        return Ok(ResolvedService {
            provider: "ollama".into(),
            spec: format!("ollama:{model}"),
            base_url,
            keys: BTreeMap::new(),
        });
    }

    let (label, default_model, key_env, key_optional) = match provider {
        "ark" => ("火山方舟北京区", "coze-2-2-turbo-261215", "ARK_API_KEY", false),
        "deepseek" => ("DeepSeek", "deepseek-flash", "DEEPSEEK_API_KEY", false),
        "bailian" => ("千问", "qwen3-vl-plus", "DASHSCOPE_API_KEY", false),
        "openai" => ("OpenAI", "gpt-6-luna", "OPENAI_API_KEY", false),
        "anthropic" => ("Anthropic", "claude-haiku-5-5", "ANTHROPIC_API_KEY", false),
        "gemini" => ("Gemini", "gemini-3.1-flash-lite", "GEMINI_API_KEY", false),
        "openrouter" => ("OpenRouter", "anthropic/claude-haiku-5.5", "OPENROUTER_API_KEY", false),
        "openai-compatible" => ("自定义（OpenAI 兼容）", "", "OPENAI_COMPATIBLE_API_KEY", true),
        _ => return Err("请重新选择模型服务。".into()),
    };

    if provider == "openai-compatible" && base_url.is_none() {
        return Err("请填写自定义（OpenAI 兼容）服务的接口地址（Base URL）。".into());
    }
    let raw_model = req["model"].as_str().unwrap_or("").trim();
    let model = if raw_model.is_empty() {
        if default_model.is_empty() {
            return Err(format!("请填写{label}的模型 ID，例如 gpt-4o-mini。"));
        }
        default_model.to_string()
    } else {
        validate_model_id(provider, raw_model)?
    };

    let key = read_dpapi_api_key(service_home, provider)?;
    if key.is_none() && !key_optional {
        return Err(format!("请先在「模型与语音」保存 {label} API Key。"));
    }
    let mut keys = BTreeMap::new();
    if let Some(k) = key {
        keys.insert(key_env.to_string(), k);
    }

    Ok(ResolvedService {
        provider: provider.to_string(),
        spec: format!("{provider}:{model}"),
        base_url,
        keys,
    })
}

fn validate_model_id(provider: &str, raw: &str) -> Result<String, String> {
    let model = raw.trim();
    if model.is_empty() || model.len() > 128 {
        return Err(if provider == "ollama" {
            "请填写本机 Ollama 的视觉模型名称，例如 qwen3-vl:4b-instruct。".into()
        } else {
            "模型 ID 格式无效。".into()
        });
    }
    let valid = if provider == "ollama" {
        !model.to_ascii_lowercase().ends_with("-cloud")
            && !model.to_ascii_lowercase().ends_with(":cloud")
            && model
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'/' | b':'))
    } else {
        model
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'@' | b'/' | b'+' | b'-'))
    };
    if !valid {
        return Err("模型 ID 仅支持字母、数字及 . _ : @ / + -，且不能包含空格或换行。".into());
    }
    Ok(model.to_string())
}

fn recording_model(req: &Value, official: bool) -> Result<String, String> {
    match req["speech"].as_str() {
        Some("raixis") if req["provider"] == "raixis" => Ok("raixis".into()),
        Some("whisper-local") if !official => Ok("whisper-local".into()),
        Some("local") if !official => resolve_windows_asr_model(req),
        _ => Err("请重新选择可用的转写方式。".into()),
    }
}

// A transcription does not authorize input execution. Read the reply without
// pumping desktop commands or starting screen capture. The UI rechecks scope.
fn transcribe_recording(
    run: &Run,
    session: &mut PersistentSession,
    model: String,
    pcm: &[u8],
) -> Result<Value, String> {
    use freefall_client_core::transport::{Incoming, Transport};
    if session.created.stt.as_deref() != Some("off") || (model == "raixis" && session.created.voice_local == Some(true))
    {
        return Err("当前会话的转写设置已变化，请重新录音。".into());
    }
    if !(9600..=1_440_000).contains(&pcm.len()) || pcm.len() & 1 != 0 {
        return Err("录音长度无效，请重试。".into());
    }
    run.check()?;
    let seq = session.sender.send_recording(session.client.now(), pcm)?;
    run.check()?;
    session.client.request_transcript(model)?;
    let deadline = Instant::now() + Duration::from_secs(45);
    while Instant::now() < deadline {
        run.check()?;
        match session.client.transport_mut().recv(Duration::from_millis(50))? {
            Some(Incoming::Closed) => return Err("本机转写连接已关闭。".into()),
            Some(Incoming::Text(line)) => match BrainEvent::parse(&line)? {
                BrainEvent::LiveTranscript(t)
                    if t.role == Speaker::User
                        && t.is_final == Some(true)
                        && t.acting == Some(false)
                        && t.recording_seq == Some(seq)
                        && t.audio_seq.is_none()
                        && t.confirm_id.is_none() =>
                {
                    return Ok(json!({"text": t.text}));
                }
                BrainEvent::Error(e) => return Err(friendly_problem(&e.message, &session.provider)),
                _ => {}
            },
            _ => {}
        }
    }
    Err("转写超时，请重新录音。".into())
}

fn resolve_windows_asr_model(req: &Value) -> Result<String, String> {
    let raw = req["asrModel"].as_str().map(str::trim).unwrap_or("");
    let spec = if raw.is_empty() { "sensevoice:small" } else { raw };
    if matches!(spec, "sensevoice:small" | "qwen3-asr:0.6b" | "qwen3-asr:1.7b") {
        Ok(spec.to_string())
    } else {
        Err("请选择支持的本机语音模型。".into())
    }
}

// Outside an active turn, pump() could execute a stale computer.commands
// packet, play audio, or send a confirmation. Only consume wire frames.
fn drain_live_backlog<T: freefall_client_core::transport::Transport>(client: &mut Client<T>) -> bool {
    use freefall_client_core::transport::Incoming;
    let deadline = Instant::now() + LIVE_STOP_DRAIN_TIMEOUT;
    while Instant::now() < deadline {
        match client.transport_mut().recv(Duration::ZERO) {
            Ok(None) => return true,
            Ok(Some(Incoming::Closed)) | Err(_) => return false,
            Ok(Some(_)) => {}
        }
    }
    false
}

/// Briefly drain incoming WS events after sending `live.stop(false)` so the
/// matching `live.state(on=False)` acknowledgement is consumed before the
/// persistent session is reused for the next live run. Returns `true` if the
/// stop ack arrived cleanly, or `false` if the caller should drop and reconnect
/// the session to avoid stale state leaking into a subsequent run.
fn drain_live_stop_ack<T: freefall_client_core::transport::Transport>(
    client: &mut Client<T>,
    timeout: Duration,
) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return false;
        }
        use freefall_client_core::transport::Incoming;
        match client.transport_mut().recv(left.min(Duration::from_millis(50))) {
            Ok(Some(Incoming::Closed)) | Err(_) => return false,
            Ok(Some(Incoming::Text(text))) => match BrainEvent::parse(&text) {
                Ok(BrainEvent::LiveState(st)) if !st.on => return true,
                Err(_) => return false,
                _ => {}
            },
            Ok(_) => {}
        }
    }
}

fn validate_base_url(raw: &str) -> Result<String, String> {
    let url = raw.trim();
    if url.len() > 2048 || url.bytes().any(|b| b <= 32 || b == 127) {
        return Err("接口地址包含无效字符或长度超限。".into());
    }
    let lower = url.to_ascii_lowercase();
    if !(lower.starts_with("https://") || lower.starts_with("http://")) {
        return Err("接口地址无效：请使用 https://（本机地址可用 http://）。".into());
    }
    let rest = url.split_once("://").map(|(_, r)| r).unwrap_or("");
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err("接口地址无效：不能包含用户名或密码。".into());
    }
    if lower.starts_with("http://") {
        let host = if authority.starts_with('[') {
            authority.split(']').next().unwrap_or("").trim_start_matches('[')
        } else {
            authority.split(':').next().unwrap_or("")
        };
        let is_loopback =
            host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
        if !is_loopback {
            return Err("接口地址无效：非本机地址必须使用 https://。".into());
        }
    }
    Ok(url.trim_end_matches('/').to_string())
}

impl ResolvedScope {
    fn capture_scope(&self, selected_display: Option<u32>) -> Result<CaptureScope, String> {
        if let Some((binding, name)) = &self.private {
            return Ok(CaptureScope::Private {
                display: 1,
                binding: *binding,
                name: name.clone(),
            });
        }
        // A Windows HMONITOR is not the one-based display index used by capture.
        let display = selected_display.ok_or("请重新选择共享范围。")?;
        Ok(CaptureScope::FullScreen { display })
    }
}

fn resolve_scope(req: &Value, mode: Mode) -> Result<ResolvedScope, String> {
    let kind = req["scope"].as_str().unwrap_or("screen");
    let target = req["target"].as_str().unwrap_or("pointer");
    if kind == "app" {
        let apps = desktop_enum::apps()?;
        let found = apps
            .into_iter()
            .find(|a| a.key == target)
            .ok_or_else(|| "所选应用已关闭或重启，请重新选择。".to_string())?;
        let (pid_s, st_s) = found
            .key
            .split_once(',')
            .ok_or_else(|| "所选应用标识无效，请重新选择。".to_string())?;
        let expected = TargetBinding {
            pid: pid_s.parse().map_err(|_| "所选应用标识无效。".to_string())?,
            start_time: st_s.parse().map_err(|_| "所选应用标识无效。".to_string())?,
        };
        let binding = freefall_windows::win::prepare_target(&found.exec, Some(expected), mode == Mode::Background)?;
        if binding != expected {
            return Err("所选应用已变化，请重新选择。".into());
        }
        return Ok(ResolvedScope {
            private: Some((binding, found.exec)),
            description: format!("仅共享应用 {} 的窗口", found.display_name),
            scope_tag: format!("app:{}", found.key),
        });
    }
    if kind == "screen" {
        let screens = desktop_enum::screens()?;
        let chosen = if target == "pointer" {
            screens.iter().find(|s| s.pointer).or_else(|| screens.first())
        } else {
            screens.iter().find(|s| s.key == target)
        }
        .ok_or_else(|| "请重新选择共享范围。".to_string())?;
        return Ok(ResolvedScope {
            private: None,
            description: format!("{} 上所有可见内容（可跨应用）", chosen.label),
            scope_tag: format!("screen:{}", chosen.key),
        });
    }
    Err("请重新选择共享范围。".into())
}

fn verify_disclosure(created: &SessionCreated, service: &ResolvedService) -> Result<(), String> {
    let provider_on_wire = created.provider.as_deref().map(str::trim).unwrap_or("");
    if provider_on_wire != service.spec {
        return Err("本机服务模型配置不符，已取消共享。".into());
    }
    let env_lookup = |name: &str| -> Option<String> {
        let expected_env = format!(
            "FREEFALL_{}_BASE_URL",
            service.provider.to_ascii_uppercase().replace('-', "_")
        );
        if name == expected_env {
            service.base_url.clone()
        } else {
            None
        }
    };
    let line = disclosure::line(created, &env_lookup);
    if !line.starts_with("hosted services") {
        return Err("本机服务接收方声明无效，已取消共享。".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// DPAPI decryption / encryption (compatible with raixis_auth._windows_session_bytes)
// ---------------------------------------------------------------------------

pub(crate) fn dpapi_unprotect(encrypted: &[u8]) -> Result<Vec<u8>, String> {
    if encrypted.is_empty() {
        return Err("DPAPI 密文为空".into());
    }
    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(encrypted.len()).map_err(|_| "DPAPI 数据过大".to_string())?,
        pbData: encrypted.as_ptr() as *mut u8,
    };
    let mut out_blob = CRYPT_INTEGER_BLOB::default();
    // SAFETY: valid input buffer and out-blob; Windows allocates `out_blob.pbData` freed via `LocalFree`.
    unsafe {
        CryptUnprotectData(
            &in_blob,
            None,
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
        .map_err(|_| "无法解密本机 DPAPI 数据".to_string())?;
        let result = if out_blob.cbData > 0 && !out_blob.pbData.is_null() {
            let len = out_blob.cbData as usize;
            let copied = std::slice::from_raw_parts(out_blob.pbData, len).to_vec();
            for idx in 0..len {
                std::ptr::write_volatile(out_blob.pbData.add(idx), 0);
            }
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            copied
        } else {
            Vec::new()
        };
        if !out_blob.pbData.is_null() {
            let _ = LocalFree(Some(HLOCAL(out_blob.pbData.cast())));
        }
        Ok(result)
    }
}

pub(crate) fn dpapi_protect(plain: &[u8]) -> Result<Vec<u8>, String> {
    // DPAPI requires a valid input pointer even when cbData is zero.
    let mut empty = 0u8;
    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(plain.len()).map_err(|_| "DPAPI 数据过大".to_string())?,
        pbData: if plain.is_empty() {
            &raw mut empty
        } else {
            plain.as_ptr() as *mut u8
        },
    };
    let mut out_blob = CRYPT_INTEGER_BLOB::default();
    // SAFETY: valid input buffer and out-blob; Windows allocates `out_blob.pbData` freed via `LocalFree`.
    unsafe {
        CryptProtectData(
            &in_blob,
            None,
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
        .map_err(|_| "无法加密本机 DPAPI 数据".to_string())?;
        let result = if out_blob.cbData > 0 && !out_blob.pbData.is_null() {
            let len = out_blob.cbData as usize;
            std::slice::from_raw_parts(out_blob.pbData, len).to_vec()
        } else {
            Vec::new()
        };
        if !out_blob.pbData.is_null() {
            let _ = LocalFree(Some(HLOCAL(out_blob.pbData.cast())));
        }
        if result.is_empty() {
            return Err("DPAPI 加密输出为空".into());
        }
        Ok(result)
    }
}

fn read_dpapi_api_key(service_home: &Path, provider: &str) -> Result<Option<String>, String> {
    let dir = service_home.join(".stardive");
    let path = dir.join(format!("{provider}_key.bin"));
    if is_symlink_or_reparse(service_home) || is_symlink_or_reparse(&dir) || is_symlink_or_reparse(&path) {
        return Err("密钥目录异常。".into());
    }
    let Ok(meta) = fs::symlink_metadata(&path) else {
        return Ok(None);
    };
    if !meta.is_file() || meta.len() == 0 || meta.len() > 8192 {
        return Ok(None);
    }
    let bytes = fs::read(&path).map_err(|_| "无法读取密钥文件".to_string())?;
    let Ok(mut raw) = dpapi_unprotect(&bytes) else {
        return Ok(None);
    };
    let prefix = format!("stardive-{provider}-v1\0");
    let parsed = raw
        .strip_prefix(prefix.as_bytes())
        .and_then(|rest| std::str::from_utf8(rest).ok())
        .filter(|key| !key.is_empty() && key.len() <= 4096 && key.bytes().all(|b| (0x21..=0x7E).contains(&b)))
        .map(str::to_string);
    zeroize_bytes(&mut raw);
    Ok(parsed)
}

// ---------------------------------------------------------------------------
// Local DPAPI Memory store (exact format parity with windows_memory.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LocalMemory {
    pub enabled: bool,
    pub tasks: Vec<String>,
    pub preferences: Vec<String>,
}

impl Default for LocalMemory {
    fn default() -> Self {
        Self {
            enabled: true,
            tasks: Vec::new(),
            preferences: Vec::new(),
        }
    }
}

impl LocalMemory {
    /// Format memory context identically to `windows_memory.py::Memory.context()`.
    pub fn format_context(&self) -> String {
        if !self.enabled {
            return String::new();
        }
        let mut lines = Vec::new();
        if !self.preferences.is_empty() {
            lines.push(format!("Stated preferences: {}", self.preferences.join(" | ")));
        }
        if !self.tasks.is_empty() {
            lines.push(format!("Recent tasks (newest first): {}", self.tasks.join(" | ")));
        }
        lines.join("\n").chars().take(1500).collect()
    }

    /// Format memory context directly from a `bridge.py` `op == "memory"` JSON snapshot.
    pub fn format_from_snapshot(val: &Value) -> (String, bool) {
        let enabled = val["enabled"].as_bool().unwrap_or(false);
        let to_vec = |arr: &Value| -> Vec<String> {
            arr.as_array()
                .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                .unwrap_or_default()
        };
        let mem = LocalMemory {
            enabled,
            tasks: to_vec(&val["tasks"]),
            preferences: to_vec(&val["preferences"]),
        };
        (mem.format_context(), enabled)
    }

    pub fn record_task(&mut self, title: &str) -> bool {
        if !self.enabled {
            return false;
        }
        let cleaned = clean_memory_text(title, 200);
        if cleaned.is_empty() {
            return false;
        }
        push_recent(&mut self.tasks, cleaned);
        true
    }
}

fn push_recent(items: &mut Vec<String>, text: String) {
    let key = text.to_lowercase();
    items.retain(|existing| existing.to_lowercase() != key);
    items.insert(0, text);
    items.truncate(MEMORY_ENTRY_LIMIT);
}

fn clean_memory_text(text: &str, limit: usize) -> String {
    let lower = text.to_lowercase();
    for bad in [
        "password",
        "passwd",
        "passcode",
        "api key",
        "api_key",
        "api-key",
        "secret",
        "token",
        "private key",
        "private_key",
        "credential",
        "密码",
        "口令",
        "验证码",
        "密钥",
        "令牌",
        "私钥",
        "助记词",
        "银行卡号",
        "身份证号",
        "sk-",
        "ghp_",
        "gho_",
        "github_pat_",
        "akia",
        "eyj",
    ] {
        if lower.contains(bad) {
            return String::new();
        }
    }
    let words: Vec<&str> = text
        .split_whitespace()
        .filter(|w| {
            let core = w.trim_matches(|c: char| ".,:;()[]{}'\"<>，。；：！“”".contains(c));
            !(core.len() >= 20
                && core.chars().all(|c| c.is_ascii_alphanumeric() || "_./+=-".contains(c))
                && core.chars().any(|c| c.is_ascii_alphabetic())
                && core.chars().any(|c| c.is_ascii_digit()))
        })
        .collect();
    words.join(" ").chars().take(limit).collect()
}

fn memory_path(home: &Path, provider: &str) -> PathBuf {
    home.join(".stardive").join(format!("memory-{provider}.bin"))
}

fn decode_memory(bytes: &[u8], tag: &str) -> Result<Value, String> {
    let mut raw = dpapi_unprotect(bytes)?;
    let parsed = raw
        .strip_prefix(tag.as_bytes())
        .ok_or_else(|| "记忆校验标记不符".to_string())
        .and_then(|body| serde_json::from_slice::<Value>(body).map_err(|_| "记忆格式异常".to_string()));
    zeroize_bytes(&mut raw);
    parsed
}

fn encode_memory(data: &Value, tag: &str) -> Result<Vec<u8>, String> {
    let mut payload = tag.as_bytes().to_vec();
    let result = serde_json::to_writer(&mut payload, data)
        .map_err(|_| "无法序列化记忆".to_string())
        .and_then(|_| dpapi_protect(&payload));
    zeroize_bytes(&mut payload);
    result
}

fn memory_entries(value: &Value) -> Result<Vec<String>, String> {
    value
        .as_array()
        .filter(|a| a.len() <= MEMORY_ENTRY_LIMIT)
        .ok_or("记忆列表异常")?
        .iter()
        .map(|v| {
            v.as_str()
                .filter(|t| !t.is_empty() && t.chars().count() <= 200)
                .map(str::to_owned)
                .ok_or_else(|| "记忆内容异常".to_owned())
        })
        .collect()
}

fn load_dpapi_memory(home: &Path, provider: &str) -> Result<LocalMemory, String> {
    memory_transaction(home, provider, None).map(|(mem, _)| mem)
}

fn record_memory(home: &Path, provider: &str, text: &str) -> Result<Option<LocalMemory>, String> {
    memory_transaction(home, provider, Some(text)).map(|(mem, changed)| changed.then_some(mem))
}

// Use the same provider-scoped encrypted delta, privacy epoch and committed
// retry id as windows_memory.py. Never replay an old snapshot over settings.
fn memory_transaction(home: &Path, provider: &str, text: Option<&str>) -> Result<(LocalMemory, bool), String> {
    let path = memory_path(home, provider);
    let (_guard, raw) = storage::lock(&path).map_err(|_| "无法锁定本机记忆")?;
    let tag = format!("stardive-memory-{provider}-v1\0");
    let mut data = match &raw {
        None => json!({"enabled":true,"tasks":[],"preferences":[]}),
        Some(bytes) => decode_memory(bytes, &tag)?,
    };
    let mut mem = LocalMemory {
        enabled: data["enabled"].as_bool().ok_or("记忆开关异常")?,
        tasks: memory_entries(&data["tasks"])?,
        preferences: memory_entries(&data["preferences"])?,
    };
    if !mem.enabled {
        return Ok((mem, false));
    }
    let pending = path.with_extension("pending.bin");
    let retry_tag = format!("stardive-memory-{provider}-pending-v1\0");
    let previous = storage::read(&pending).map_err(|_| "无法读取暂存记忆")?;
    let mut retry_tasks = Vec::new();
    let mut retry_prefs = Vec::new();
    let mut replay = false;
    if let Some(bytes) = &previous {
        let delta = decode_memory(bytes, &retry_tag)?;
        let id = delta["id"].as_str().ok_or("暂存记忆标记异常")?;
        if delta["epoch"] == data["_storageEpoch"] && data["_appliedRetry"] != id {
            retry_tasks = memory_entries(&delta["tasks"])?;
            retry_prefs = memory_entries(&delta["preferences"])?;
            for task in retry_tasks.iter().rev() {
                push_recent(&mut mem.tasks, task.clone());
            }
            for pref in retry_prefs.iter().rev() {
                push_recent(&mut mem.preferences, pref.clone());
            }
            data["_appliedRetry"] = json!(id);
            replay = true;
        }
    }
    let added = text.is_some_and(|title| mem.record_task(title));
    if added || replay {
        data["tasks"] = json!(mem.tasks);
        data["preferences"] = json!(mem.preferences);
        let encrypted = encode_memory(&data, &tag)?;
        if storage::replace(&path, &encrypted, raw.as_deref()).is_err() {
            if added {
                push_recent(&mut retry_tasks, mem.tasks[0].clone());
                let id = windows::core::GUID::new().map_err(|_| "无法生成暂存编号")?;
                let delta = json!({"id":format!("{id:?}"),"tasks":retry_tasks,
                    "preferences":retry_prefs,"epoch":data["_storageEpoch"]});
                let bytes = encode_memory(&delta, &retry_tag)?;
                storage::replace(&pending, &bytes, previous.as_deref())
                    .map_err(|_| "本机记忆未保存，请检查存储权限。")?;
            }
            return Err("本机记忆已加密暂存，恢复访问后将重试。".into());
        }
    }
    if previous.is_some() && storage::read(&pending).is_ok_and(|current| current == previous) {
        let _ = fs::remove_file(pending);
    }
    Ok((mem, added || replay))
}

// ---------------------------------------------------------------------------
// Island overlay confirmation (non-blocking, fail-closed) + history + errors
// ---------------------------------------------------------------------------

fn wait_for_island(rx: &mpsc::Receiver<bool>, deadline: Instant, run: &RunInterrupt) -> bool {
    while !run.stopped() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        match rx.recv_timeout(remaining.min(LOCAL_SAMPLE_INTERVAL)) {
            Ok(visible) => return visible && Instant::now() < deadline && !run.stopped(),
            Err(mpsc::RecvTimeoutError::Disconnected) => return false,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
        }
    }
    false
}

fn spoken_decision(
    tr: &freefall_client_core::protocol::brain::LiveTranscript,
    id: &str,
    floor: u32,
    latest: u32,
) -> Option<bool> {
    if tr.role != Speaker::User
        || tr.is_final != Some(true)
        || tr.confirm_id.as_deref() != Some(id)
        || !tr.audio_seq.is_some_and(|seq| seq > floor && seq <= latest)
    {
        return None;
    }
    match tr.text.as_str() {
        "确认" | "允许本次" | "allow once" => Some(true),
        "取消" | "拒绝" => Some(false),
        _ => None,
    }
}

fn begin_island_confirm(
    app: &AppHandle,
    client: &mut Client<PrioritizedWsTransport>,
    pending: &mut Option<Card>,
    journal_id: &Value,
    scope_note: &str,
    request: &freefall_client_core::protocol::ConfirmRequest,
    limit: Duration,
) {
    let Some(run) = client.final_gate().run() else { return };
    if run.stopped() {
        return;
    }
    let now = Instant::now();
    if pending.as_ref().is_some_and(|c| c.wire_id == request.confirm_id) {
        return; // A duplicate cannot extend the original deadline.
    }
    fail_closed_confirm(app, client, pending);
    let local = request.confirm_id.starts_with("local-");
    if local && !client.review_active(&request.confirm_id) {
        let _ = client.send_confirm_reply(&request.confirm_id, false);
        return;
    }
    let Some(card) = Card::new(&request.confirm_id, request.countdown_s, limit, now) else {
        let _ = client.send_confirm_reply(&request.confirm_id, false);
        return;
    };
    // Window operations belong to the UI thread. Only the session worker waits
    // for visibility, and dispatch latency counts against the original deadline.
    let deadline = card.deadline;
    let app_ui = app.clone();
    let (tx, rx) = mpsc::sync_channel(1);
    let ui_run = run.clone();
    let shown = app
        .run_on_main_thread(move || {
            let visible = Instant::now() < deadline
                && !ui_run.stopped()
                && app_ui.get_webview_window("island").is_some_and(|win| {
                    use windows::Win32::UI::WindowsAndMessaging::{SW_SHOWNOACTIVATE, ShowWindow};
                    crate::island::set_no_activate(&win, true);
                    let Ok(hwnd) = win.hwnd() else { return false };
                    // SAFETY: the owned island is shown without activating it.
                    unsafe {
                        let _ = ShowWindow(windows::Win32::Foundation::HWND(hwnd.0 as _), SW_SHOWNOACTIVATE);
                    }
                    win.is_visible().unwrap_or(false)
                });
            let _ = tx.send(visible);
        })
        .is_ok()
        && wait_for_island(&rx, deadline, &run);
    let remaining = card.deadline.saturating_duration_since(Instant::now()).as_millis();
    let expires = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        + remaining;
    if local
        && shown
        && let Some(window) = app.get_webview_window("island")
        && let Ok(hwnd) = window.hwnd()
    {
        freefall_windows::win::monitor::set_confirm_window(hwnd.0 as isize);
    }
    if !shown
        || remaining == 0
        || request.summary.trim().is_empty()
        || run.stopped()
        || app
            .emit_to(
                "island",
                "confirm_request",
                json!({
                    "journalId": journal_id, "confirmId": card.id, "scope": scope_note, "summary": request.summary,
                    "expiresAtMs": expires, "remainingMs": remaining,
                }),
            )
            .is_err()
    {
        freefall_windows::win::monitor::set_confirm_window(0);
        let _ = client.send_confirm_reply(&card.wire_id, false);
        return;
    }
    *pending = Some(card);
    if run.stopped() {
        fail_closed_confirm(app, client, pending);
        return;
    }
    let _ = app.emit(
        "progress",
        json!({"journalId": journal_id, "event": "status", "text": "等待操作确认 · 请核对目标"}),
    );
}

fn poll_confirmation(
    app: &AppHandle,
    client: &mut Client<PrioritizedWsTransport>,
    pending: &mut Option<Card>,
    decision: Option<(String, bool)>,
) -> Result<(), String> {
    let Some(card) = pending.as_ref() else {
        return Ok(());
    };
    let visible = app
        .get_webview_window("island")
        .is_some_and(|w| w.is_visible().unwrap_or(false));
    let cancelled = !visible
        || (card.wire_id.starts_with("local-") && !client.review_active(&card.wire_id))
        || client.stopped()
        || client.interrupted();
    let answer = decision.as_ref().map(|(id, ok)| (id.as_str(), *ok));
    let now = Instant::now();
    if let Some((card, approved)) = Card::decide(pending, answer, now, cancelled) {
        dismiss_card(app, &card, now >= card.deadline);
        client.send_confirm_reply(&card.wire_id, approved)?;
    }
    Ok(())
}

fn dismiss_card(app: &AppHandle, card: &Card, expired: bool) {
    freefall_windows::win::monitor::set_confirm_window(0);
    let _ = app.emit_to(
        "island",
        "confirm_dismiss",
        json!({"confirmId": card.id, "expired": expired}),
    );
}

fn fail_closed_confirm(app: &AppHandle, client: &mut Client<PrioritizedWsTransport>, pending: &mut Option<Card>) {
    if let Some(card) = pending.take() {
        dismiss_card(app, &card, false);
        let _ = client.send_confirm_reply(&card.wire_id, false);
    }
}

fn record_task_history(
    service_home: &Path,
    req: &Value,
    status: &str,
    result: &str,
    started: SystemTime,
) -> Result<(), String> {
    let title = req["text"].as_str().unwrap_or("").trim();
    if title.is_empty() {
        return Ok(());
    }
    let started_ms = started.duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64;
    let duration_ms = started.elapsed().unwrap_or_default().as_millis() as u64;
    let id = format!("{:?}", windows::core::GUID::new().map_err(|_| "无法生成任务记录编号")?);
    let entry = json!({
        "id": id,
        "title": title.chars().take(200).collect::<String>(),
        "status": status,
        "mode": req["mode"].as_str().unwrap_or("drive"),
        "provider": req["provider"].as_str().unwrap_or("raixis"),
        "scope": req["label"].as_str().or_else(|| req["scope"].as_str()).unwrap_or(""),
        "result": result.chars().take(600).collect::<String>(),
        "startedAt": started_ms,
        "durationMs": duration_ms,
    });
    let dir = service_home.join(".stardive");
    if append_history(&dir, &entry).is_err() {
        let files = pending_history(&dir).map_err(|_| "无法读取暂存目录")?;
        let seq = files
            .last()
            .and_then(|name| name.strip_prefix(".task-pending-v2-"))
            .and_then(|rest| rest.split('-').next()?.parse::<u64>().ok())
            .unwrap_or(0)
            .saturating_add(1);
        let pending = dir.join(format!(".task-pending-v2-{seq:020}-{id}.json"));
        storage::replace(
            &pending,
            &serde_json::to_vec(&entry).map_err(|_| "无法编码任务记录")?,
            None,
        )
        .map_err(|_| "任务记录未保存，请检查存储权限。")?;
        return Err("任务记录已暂存，恢复访问后刷新任务记录即可合并。".into());
    }
    Ok(())
}

fn pending_history(dir: &Path) -> std::io::Result<Vec<String>> {
    let mut files = Vec::new();
    for file in fs::read_dir(dir)? {
        let name = file?.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.starts_with(".task-pending-") && name.ends_with(".json") {
            files.push(name.to_owned());
        }
    }
    files.sort_by(|a, b| {
        a.starts_with(".task-pending-v2-")
            .cmp(&b.starts_with(".task-pending-v2-"))
            .then(a.cmp(b))
    });
    Ok(files)
}

fn append_history(dir: &Path, entry: &Value) -> std::io::Result<()> {
    use std::io::ErrorKind::InvalidData;
    let path = dir.join("task-history.json");
    let (_guard, snapshot) = storage::lock(&path)?;
    let mut items: Vec<Value> = match &snapshot {
        None => Vec::new(),
        Some(bytes) => serde_json::from_slice(bytes)?,
    };
    let valid = |item: &Value| {
        item["id"].is_string()
            && item["title"].is_string()
            && (item.get("startedAt").is_none() || item["startedAt"].is_u64())
    };
    if !items.iter().all(valid) {
        return Err(InvalidData.into());
    }
    let mut pending = Vec::new();
    for name in pending_history(dir)? {
        let file = dir.join(&name);
        let raw = storage::read(&file)?.ok_or(InvalidData)?;
        let mut item: Value = serde_json::from_slice(&raw)?;
        if !valid(&item) {
            return Err(InvalidData.into());
        }
        let alternate = format!(
            "{}~{}",
            item["id"].as_str().ok_or(InvalidData)?,
            name.trim_end_matches(".json")
        );
        if items
            .iter()
            .any(|old| old["id"] == alternate || (old["id"] == item["id"] && old != &item))
        {
            item["id"] = json!(alternate);
        }
        match items.iter().find(|old| old["id"] == item["id"]) {
            None => items.insert(0, item),
            Some(old) if old == &item => {}
            Some(_) => return Err(InvalidData.into()),
        }
        pending.push((file, raw));
    }
    // Newest first in commit order. System time can move backwards.
    items.insert(0, entry.clone());
    items.truncate(HISTORY_LIMIT);
    storage::replace(&path, &serde_json::to_vec_pretty(&items)?, snapshot.as_deref())?;
    for (file, raw) in pending {
        if storage::read(&file).is_ok_and(|current| current.as_ref() == Some(&raw)) {
            let _ = fs::remove_file(file);
        }
    }
    Ok(())
}

fn clean_options(raw: Option<&[String]>) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in raw.unwrap_or(&[]) {
        let cleaned: String = item.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned.is_empty() || cleaned.chars().count() > 64 {
            continue;
        }
        let key = cleaned.to_lowercase();
        if seen.insert(key) {
            out.push(cleaned);
            if out.len() >= 4 {
                break;
            }
        }
    }
    out
}

fn label_cn(label: &str) -> String {
    match label {
        "Listening" => "已就绪".into(),
        "Thinking" => "正在思考".into(),
        "Working" => "正在执行".into(),
        "Paused" => "已暂停".into(),
        other => other.to_string(),
    }
}

fn friendly_problem(message: &str, provider: &str) -> String {
    let trimmed = message.trim();
    if provider == "ollama" {
        return "请检查 Ollama 服务是否已启动、接口地址是否正确，以及所选模型是否支持看图。".into();
    }
    if trimmed.contains("401") {
        return if provider == "raixis" {
            "请重新验证锐识登录状态。".into()
        } else {
            "模型服务鉴权失败（401），请在「模型与语音」核对 API Key。".into()
        };
    }
    if trimmed.contains("402") || trimmed.contains("积分") {
        return "请检查账号积分或余额。".into();
    }
    if !trimmed.is_empty() && trimmed.chars().count() <= 160 {
        trimmed.to_string()
    } else {
        "模型请求未完成，请检查网络和服务状态。".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_run() -> (Arc<Run>, mpsc::Receiver<Instant>) {
        let (wake, rx) = mpsc::channel();
        (
            Arc::new(Run {
                desktop: Default::default(),
                input: InputRun::default(),
                monitor: Mutex::new(None),
                sender: Mutex::new(None),
                wake,
                is_idle_ui: false,
            }),
            rx,
        )
    }

    #[test]
    fn release_uses_the_prepared_thread_and_does_not_wait_for_notification() {
        for stopped in [false, true] {
            let token = RunInterrupt::default();
            let (wake, rx) = mpsc::channel();
            let (released, posted) = mpsc::channel();
            let (notify, notified) = mpsc::channel();
            let (resume, blocked) = mpsc::channel();
            let timeout = Duration::from_secs(3);
            let worker = prepare_cleanup(
                rx,
                token.clone(),
                move || {
                    released.send(thread::current().id()).unwrap();
                    true
                },
                move || {
                    notify.send(()).unwrap();
                    blocked.recv_timeout(timeout).unwrap();
                },
            )
            .unwrap();
            let expected = worker.thread().id();
            if stopped {
                token.stop();
            }
            wake.send(Instant::now()).unwrap();
            assert_eq!(posted.recv_timeout(timeout).unwrap(), expected);
            if stopped {
                notified.recv_timeout(timeout).unwrap();
                resume.send(()).unwrap();
            }
            worker.join().unwrap();
            assert!(notified.try_recv().is_err());
        }
    }

    #[test]
    fn stop_while_worker_is_typing() {
        use freefall_client_core::plan::{Held, PlannedEvent};
        use freefall_windows::keys;
        let host = SessionHost {
            official: false,
            cmd_tx: Mutex::new(None),
            worker: Mutex::new(None),
            worker_done: Default::default(),
            shutdown_flag: Default::default(),
            active: Active::default(),
            active_cleared: Arc::new(Condvar::new()),
            live_audio: Default::default(),
            voice_player: Arc::new(NativeVoicePlayer::new()),
            voice_enabled: Default::default(),
            raixis_profile: Default::default(),
        };
        let mut samples = Vec::new();
        thread::scope(|scope| {
            let (entered, wait) = mpsc::sync_channel(0);
            let (resume, resumed) = mpsc::sync_channel(0);
            let host = &host;
            scope.spawn(move || {
                while wait.recv().is_ok() {
                    let start = Instant::now();
                    assert!(host.stop_active());
                    resume.send(start).unwrap();
                }
            });
            for _ in 0..100 {
                let (run, wake) = fake_run();
                *host.active.lock().unwrap() = Some(run.clone());
                let mut count = 0;
                let mut start = None;
                let result = keys::drive_checked(
                    &[PlannedEvent::Unicode {
                        text: "字".repeat(1000),
                    }],
                    [0, 0, 1920, 1080],
                    &|_| None,
                    &mut Held::default(),
                    &mut |records| {
                        count += 1;
                        if count == 10 {
                            entered.send(()).unwrap();
                            start = Some(resumed.recv_timeout(Duration::from_secs(3)).unwrap());
                            assert!(run.input.token.stopped());
                        }
                        records.len()
                    },
                    &mut |_| {},
                    &mut |_, _| Ok(()),
                    &|| run.input.token.check(),
                );
                assert_eq!(count, 10, "new business input after stop");
                assert!(result.is_err());
                samples.push(start.unwrap().elapsed());
                host.stop_active();
                wake.try_recv().unwrap();
                assert!(wake.try_recv().is_err());
            }
        });
        samples.sort();
        eprintln!("100 synthetic stops: P95={:?} max={:?}", samples[94], samples[99]);
        assert!(samples[94] <= Duration::from_millis(100));
    }

    #[test]
    fn interrupted_approval_cannot_cross_runs_even_if_wire_ids_repeat() {
        let (old, _) = fake_run();
        let (next, _) = fake_run();
        let now = Instant::now();
        let limit = Duration::from_secs(10);
        let mut first = Card::new("id", 10.0, limit, now);
        let old_id = first.as_ref().unwrap().id.clone();
        let mut second = Card::new("id", 10.0, limit, now);
        let decision = Some((old_id.as_str(), true));
        let later = now + Duration::from_secs(1);
        old.interrupt();
        assert!(
            !Card::decide(&mut first, decision, later, old.input.token.stopped())
                .unwrap()
                .1
        );
        assert!(Card::decide(&mut second, decision, later, next.input.token.stopped()).is_none());
        assert!(second.is_some());
        assert!(next.check().is_ok());
    }

    #[test]
    fn island_visibility_cannot_override_cancellation_or_expiry() {
        let cancelled = RunInterrupt::default();
        let (tx, rx) = mpsc::sync_channel(1);
        let deadline = Instant::now() + Duration::from_secs(3);
        tx.send(true).unwrap();
        assert!(wait_for_island(&rx, deadline, &cancelled));
        tx.send(false).unwrap();
        assert!(!wait_for_island(&rx, deadline, &cancelled));
        tx.send(true).unwrap();
        assert!(!wait_for_island(&rx, Instant::now(), &cancelled));
        cancelled.stop();
        assert!(!wait_for_island(&rx, deadline, &cancelled));
        drop(rx);
        let (tx, rx) = mpsc::channel();
        drop(tx);
        assert!(!wait_for_island(&rx, deadline, &RunInterrupt::default()));
    }

    #[test]
    fn idle_session_never_dispatches_late_desktop_commands() {
        use freefall_client_core::transport::{Transport, mem_pair};
        let (backends, _) = freefall_client_core::fakes::backends(None);
        let (end, mut peer) = mem_pair();
        let mut client = Client::new(ClientConfig::new("stardive-windows/0.1"), end, backends);
        peer.send_text(r#"{"type":"computer.commands","data":{"cmds":[{"cmd_id":"stale","line":"say 1","mode":"drive","frame_seq":1}]}}"#.into())
            .unwrap();
        client.discard_idle().unwrap();
        assert!(client.pump(Duration::ZERO).unwrap().is_none());
        assert!(client.results.is_empty());
        assert!(peer.recv(Duration::ZERO).unwrap().is_none());
    }

    #[test]
    fn desktop_revocation_blocks_even_an_active_microphone() {
        use freefall_client_core::transport::{Transport, mem_pair};
        let (client, mut peer) = mem_pair();
        let mut transport = PrioritizedWsTransport::from_transport(client, BackpressureConfig::default());
        let (checked, checks) = mpsc::channel();
        transport.set_media_guard(move || {
            checked.send(()).unwrap();
            false
        });
        let bridge = LiveAudioBridge {
            run: RunInterrupt::default(),
            stream_id: "current".into(),
            sender: transport.sender(),
            started: Instant::now(),
            seq: AtomicU32::new(0),
            active: AtomicBool::new(true),
            error_tx: mpsc::sync_channel(1).0,
        };
        bridge.send_20ms("current", &[0x55; freefall_windows::audio::LIVE_PACKET_BYTES]);
        checks.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(peer.recv(Duration::from_millis(50)).unwrap().is_none());
    }

    #[test]
    fn full_screen_requires_the_display_pinned_by_capture() {
        let scope = ResolvedScope {
            private: None,
            description: String::new(),
            scope_tag: "screen:65539,-1280,0,0,720".into(),
        };
        assert!(matches!(
            scope.capture_scope(Some(2)),
            Ok(CaptureScope::FullScreen { display: 2 })
        ));
        assert!(scope.capture_scope(None).is_err());
    }

    #[test]
    fn recorded_audio_precedes_end_without_realtime_drops() {
        use freefall_client_core::media::{self, MediaKind};
        use freefall_client_core::transport::{Incoming, Transport, mem_pair};
        let (client, mut peer) = mem_pair();
        let transport = PrioritizedWsTransport::from_transport(client, BackpressureConfig::default());
        let tx = transport.sender();
        assert!(tx.send_recording(0.0, &[0; 3]).is_err());
        assert!(tx.send_recording(0.0, &vec![0; 1_440_002]).is_err());
        let pcm: Vec<u8> = (0..30).flat_map(|n| vec![n; 48_000]).collect();
        let last = tx.send_recording(0.0, &pcm).unwrap();
        tx.send_control_text("end".into()).unwrap();
        for (index, chunk) in pcm.chunks(48_000).enumerate() {
            let Some(Incoming::Binary(frame)) = peer.recv(Duration::from_secs(2)).unwrap() else {
                panic!("missing recording frame");
            };
            let (kind, _, seq, bytes) = media::decode(&frame).unwrap();
            assert_eq!(kind, MediaKind::AudioIn);
            assert_eq!(seq, last - 29 + index as u32);
            assert_eq!(bytes, chunk);
        }
        assert!(matches!(peer.recv(Duration::from_secs(2)).unwrap(), Some(Incoming::Text(t)) if t == "end"));
    }

    #[test]
    fn ws_uplink_rejects_muted_stale_and_partial_audio_without_advancing_sequence() {
        use freefall_client_core::media::{self, MediaKind};
        use freefall_client_core::transport::{Incoming, Transport, mem_pair};
        let (client, mut peer) = mem_pair();
        let transport = PrioritizedWsTransport::from_transport(client, BackpressureConfig::default());
        let (error_tx, errors) = mpsc::sync_channel(1);
        let bridge = LiveAudioBridge {
            run: RunInterrupt::default(),
            stream_id: "current".into(),
            sender: transport.sender(),
            started: Instant::now(),
            seq: AtomicU32::new(0),
            active: AtomicBool::new(false),
            error_tx,
        };
        let pcm = [0x55; freefall_windows::audio::LIVE_PACKET_BYTES];
        bridge.send_20ms("current", &pcm);
        bridge.active.store(true, Ordering::Release);
        bridge.send_20ms("previous", &pcm);
        bridge.send_20ms("current", &pcm[..pcm.len() - 2]);
        bridge.send_20ms("current", &pcm);
        let Some(Incoming::Binary(frame)) = peer.recv(Duration::from_secs(2)).unwrap() else {
            panic!("missing audio frame");
        };
        let (kind, _, seq, bytes) = media::decode(&frame).unwrap();
        assert_eq!(kind, MediaKind::AudioIn);
        assert_eq!(seq, 1);
        assert_eq!(bytes, pcm);
        assert_eq!(bridge.seq.load(Ordering::Relaxed), 1);
        assert!(errors.try_recv().is_err());
        bridge.run.stop();
        bridge.send_20ms("current", &pcm);
        assert_eq!(bridge.seq.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn local_live_is_explicitly_rejected_fail_closed_by_session_host() {
        assert!(validate_live_speech_mode("raixis-live").is_ok());
        let err = validate_live_speech_mode("local-live").unwrap_err();
        assert!(err.contains("不支持连续语音"), "unexpected error: {err}");
        assert!(validate_live_speech_mode("whisper-local").is_err());
        assert!(validate_live_speech_mode("").is_err());
    }

    #[test]
    fn speaker_mode_validation_matches_bridge_contract() {
        let temp = std::env::temp_dir().join(format!("stardive-sh-spk-{}", std::process::id()));
        let _ = fs::remove_dir_all(&temp);
        fs::create_dir_all(temp.join(".stardive")).unwrap();

        assert_eq!(validate_speaker_mode(&json!({}), &temp).unwrap(), "off");
        assert_eq!(validate_speaker_mode(&json!({"speaker": "off"}), &temp).unwrap(), "off");
        assert_eq!(
            validate_speaker_mode(&json!({"speaker": "session"}), &temp).unwrap(),
            "session"
        );
        assert!(validate_speaker_mode(&json!({"speaker": "invalid"}), &temp).is_err());
        assert!(validate_speaker_mode(&json!({"speaker": 123}), &temp).is_err());

        // `saved` fails closed until the profile file exists and is non-empty.
        assert!(validate_speaker_mode(&json!({"speaker": "saved"}), &temp).is_err());
        fs::write(temp.join(".stardive").join(WINDOWS_SPEAKER_PROFILE_FILE), b"profile").unwrap();
        assert_eq!(
            validate_speaker_mode(&json!({"speaker": "saved"}), &temp).unwrap(),
            "saved"
        );
        let _ = fs::remove_dir_all(&temp);
    }

    #[test]
    fn shutdown_signal_propagates_out_of_nested_drain_without_deadlock() {
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel::<HostCmd>();
        let flag_w = Arc::clone(&shutdown_flag);
        let worker = thread::spawn(move || {
            // Simulate an active inner run loop consuming HostCmd::Shutdown, then returning
            // to the outer worker loop which checks `shutdown_flag` instead of blocking on `rx`.
            let inner_stopped = loop {
                match rx.try_recv() {
                    Ok(HostCmd::Shutdown) | Err(mpsc::TryRecvError::Disconnected) => {
                        flag_w.store(true, Ordering::Release);
                        break true;
                    }
                    Err(mpsc::TryRecvError::Empty) => thread::sleep(Duration::from_millis(5)),
                    Ok(_) => {}
                }
            };
            assert!(inner_stopped);
            assert!(flag_w.load(Ordering::Acquire));
        });
        tx.send(HostCmd::Shutdown).unwrap();
        drop(tx);
        worker.join().unwrap();
        assert!(shutdown_flag.load(Ordering::Acquire));
    }

    #[test]
    fn official_edition_blocks_non_raixis_providers_and_oss_allows_custom_models() {
        let req_ark = json!({"provider": "ark", "model": "coze-2-2-turbo-261215"});
        assert!(resolve_service(&req_ark, true).is_err());

        let req_raixis = json!({"provider": "raixis"});
        let resolved = resolve_service(&req_raixis, true).unwrap();
        assert_eq!(resolved.spec, RAIXIS_SEED);
        assert!(resolved.base_url.is_none());
        assert!(resolved.keys.is_empty());

        let temp = std::env::temp_dir().join(format!("stardive-sh-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&temp);
        let ollama = resolve_oss_service(
            "ollama",
            &json!({"model": "qwen3-vl:4b-instruct", "baseUrl": "http://127.0.0.1:11434/v1"}),
            &temp,
        )
        .unwrap();
        assert_eq!(ollama.spec, "ollama:qwen3-vl:4b-instruct");
        assert_eq!(ollama.base_url.as_deref(), Some("http://127.0.0.1:11434/v1"));
        assert!(validate_base_url("http://example.com/v1").is_err());
        assert!(validate_base_url("https://example.com/v1").is_ok());
        let _ = fs::remove_dir_all(&temp);
    }

    #[test]
    fn dpapi_round_trip_and_memory_formatting_match_python_contract() {
        let sample = b"stardive-memory-ark-v1\0{\"enabled\":true}";
        let protected = dpapi_protect(sample).unwrap();
        assert_ne!(protected.as_slice(), sample);
        let restored = dpapi_unprotect(&protected).unwrap();
        assert_eq!(restored.as_slice(), sample);

        let snap = json!({
            "enabled": true,
            "preferences": ["默认用中文回复"],
            "tasks": ["打开记事本"]
        });
        let (ctx, on) = LocalMemory::format_from_snapshot(&snap);
        assert!(on);
        assert_eq!(
            ctx,
            "Stated preferences: 默认用中文回复\nRecent tasks (newest first): 打开记事本"
        );

        let mut mem = LocalMemory::default();
        assert!(!mem.record_task("记住我的密码是123456"));
        assert!(mem.record_task("整理今天会议纪要"));
        assert_eq!(mem.tasks, vec!["整理今天会议纪要"]);

        // Empty ciphertext is rejected cleanly without UB; empty plaintext round-trips safely.
        assert!(dpapi_unprotect(&[]).is_err());
        let protected_empty = dpapi_protect(&[]).unwrap();
        assert!(dpapi_unprotect(&protected_empty).unwrap().is_empty());
    }

    #[test]
    #[ignore = "run with STARDIVE_TEST_PYTHON and PYTHONPATH=src for Windows bridge interop"]
    fn windows_storage_python_interop() {
        let home = std::env::temp_dir().join(format!("interop-{:?}", windows::core::GUID::new().unwrap()));
        fs::create_dir(&home).unwrap();
        let python = std::env::var_os("STARDIVE_TEST_PYTHON").expect("project Python");
        let run = |script: &str| {
            let status = std::process::Command::new(&python)
                .args(["-B", "-c", script])
                .env("USERPROFILE", &home)
                .env("HOME", &home)
                .arg(&home)
                .status()
                .unwrap();
            assert!(status.success());
        };
        record_memory(&home, "ark", "native").unwrap();
        let path = memory_path(&home, "ark");
        let guard = storage::lock(&path).unwrap();
        run(r#"
import sys
from pathlib import Path
from freefall.server.windows_memory import Memory
assert Path.home() == Path(sys.argv[1])
try:
    Memory("ark")
except TimeoutError:
    pass
else:
    raise AssertionError("Python acquired a Rust-held file lock")
"#);
        drop(guard);
        run(r#"
import sys
from pathlib import Path
from freefall.server.windows_memory import Memory
assert Path.home() == Path(sys.argv[1])
store = Memory("ark")
assert store.tasks == ["native"]
store.update(dict(action="add", text="python"))
"#);
        record_memory(&home, "ark", "next").unwrap();
        let saved = load_dpapi_memory(&home, "ark").unwrap();
        assert_eq!(saved.tasks, ["next", "native"]);
        assert_eq!(saved.preferences, ["python"]);
        let old = fs::read(&path).unwrap();
        let tag = "stardive-memory-ark-v1\0";
        let mut data = decode_memory(&old, tag).unwrap();
        data["future"] = json!({"keep": [1, "ok"]});
        storage::replace(&path, &encode_memory(&data, tag).unwrap(), Some(&old)).unwrap();
        let held = std::os::windows::fs::OpenOptionsExt::share_mode(fs::File::options().read(true), 1)
            .open(&path)
            .unwrap();
        assert!(record_memory(&home, "ark", "rust retry").is_err());
        drop(held);
        run(r#"
import sys
from pathlib import Path
from unittest.mock import patch
from freefall.server.windows_memory import Memory, storage
assert Path.home() == Path(sys.argv[1])
store = Memory("ark")
assert store.tasks == ["rust retry", "next", "native"]
with patch.object(storage, "_publish", side_effect=PermissionError):
    try:
        store.record("python retry")
    except PermissionError:
        pass
    else:
        raise AssertionError("expected write failure")
"#);
        let saved = load_dpapi_memory(&home, "ark").unwrap();
        assert_eq!(saved.tasks, ["python retry", "rust retry", "next", "native"]);
        let data = decode_memory(&fs::read(&path).unwrap(), tag).unwrap();
        assert_eq!(data["future"], json!({"keep": [1, "ok"]}));
        assert!(!path.with_extension("pending.bin").exists());
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn history_keeps_rewound_and_colliding_entries_and_rejects_stale_writes() {
        let home = std::env::temp_dir().join(format!("history-{:?}", windows::core::GUID::new().unwrap()));
        fs::create_dir(&home).unwrap();
        let dir = home.join(".stardive");
        let history = dir.join("task-history.json");
        let old: Vec<_> = (1..=200)
            .map(|i| json!({"id":i.to_string(),"title":"old","startedAt":i}))
            .collect();
        let bytes = serde_json::to_vec(&old).unwrap();
        storage::replace(&history, &bytes, None).unwrap();
        assert!(storage::replace(&history, b"[]", None).is_err());
        assert!(storage::replace(&history, b"[]", Some(b"stale")).is_err());
        assert_eq!(fs::read(&history).unwrap(), bytes);
        let pending = dir.join(".task-pending-1.json");
        let delta = br#"{"id":"1","title":"different","startedAt":0}"#;
        storage::replace(&pending, delta, None).unwrap();
        let new = json!({"id":"new","title":"today","startedAt":0});
        append_history(&dir, &new).unwrap();
        let items: Vec<Value> = serde_json::from_slice(&fs::read(&history).unwrap()).unwrap();
        assert_eq!(items.len(), 200);
        assert_eq!(items[0], new);
        assert_eq!(items[1]["title"], "different");
        assert_ne!(items[1]["id"], "1");
        assert_eq!(items[2..], old[..198]);
        // Simulate interruption after replace, before removing the pending entry.
        storage::replace(&pending, delta, None).unwrap();
        append_history(&dir, &json!({"id":"next","title":"next"})).unwrap();
        let items: Vec<Value> = serde_json::from_slice(&fs::read(&history).unwrap()).unwrap();
        assert_eq!(items.iter().filter(|item| item["title"] == "different").count(), 1);
        assert!(!pending.exists());
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn private_storage_round_trip_and_failed_replacement() {
        use std::os::windows::fs::OpenOptionsExt;
        let home = std::env::temp_dir().join(format!("storage-{:?}", windows::core::GUID::new().unwrap()));
        fs::create_dir(&home).unwrap();
        let dir = home.join(".stardive");
        record_memory(&home, "ark", "first").unwrap();
        let path = memory_path(&home, "ark");
        let old = fs::read(&path).unwrap();
        let hold = fs::File::options().read(true).share_mode(1).open(&path).unwrap();
        assert!(record_memory(&home, "ark", "second").is_err());
        assert_eq!(fs::read(&path).unwrap(), old);
        drop(hold);
        assert_eq!(load_dpapi_memory(&home, "ark").unwrap().tasks, ["second", "first"]);
        let corrupt = dpapi_protect(b"stardive-memory-ark-v1\0{}").unwrap();
        fs::write(&path, &corrupt).unwrap();
        assert!(record_memory(&home, "ark", "third").is_err());
        assert_eq!(fs::read(&path).unwrap(), corrupt);
        let history = dir.join("task-history.json");
        let old: Vec<_> = (0..50)
            .map(|i| json!({"id":i.to_string(),"title":"old","startedAt":i}))
            .collect();
        let bytes = serde_json::to_vec(&old).unwrap();
        fs::write(&history, &bytes).unwrap();
        let hold = fs::File::options().read(true).share_mode(0).open(&history).unwrap();
        let record = || record_task_history(&home, &json!({"text":"new"}), "done", "ok", SystemTime::now());
        assert!(record().is_err());
        drop(hold);
        assert_eq!(fs::read(&history).unwrap(), bytes);
        record().unwrap();
        let items: Vec<Value> = serde_json::from_slice(&fs::read(&history).unwrap()).unwrap();
        assert_eq!(items.len(), 52);
        assert!(old.iter().all(|item| items.contains(item)));
        fs::write(&history, b"{}").unwrap();
        assert!(record().is_err());
        assert_eq!(fs::read(&history).unwrap(), b"{}");
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn recording_route_is_explicit_and_cannot_reactivate_local_live() {
        for speech in ["local-live", "raixis-live", "unknown", ""] {
            assert!(recording_model(&json!({"speech":speech}), false).is_err());
        }
        let local = json!({"speech":"local","provider":"raixis","asrModel":"qwen3-asr:1.7b"});
        assert_eq!(recording_model(&local, false).unwrap(), "qwen3-asr:1.7b");
        assert!(recording_model(&local, true).is_err());
        assert!(recording_model(&json!({"speech":"raixis","provider":"ollama"}), false).is_err());
        assert_eq!(
            recording_model(&json!({"speech":"whisper-local"}), false).unwrap(),
            "whisper-local"
        );
        assert_eq!(
            recording_model(&json!({"speech":"raixis","provider":"raixis"}), true).unwrap(),
            "raixis"
        );
    }

    #[test]
    fn resolve_windows_asr_model_validates_supported_specs() {
        assert_eq!(resolve_windows_asr_model(&json!({})).unwrap(), "sensevoice:small");
        assert_eq!(
            resolve_windows_asr_model(&json!({"asrModel": "qwen3-asr:0.6b"})).unwrap(),
            "qwen3-asr:0.6b"
        );
        assert_eq!(
            resolve_windows_asr_model(&json!({"asrModel": "qwen3-asr:1.7b"})).unwrap(),
            "qwen3-asr:1.7b"
        );
        assert!(resolve_windows_asr_model(&json!({"asrModel": "evil:model"})).is_err());
    }

    #[test]
    fn drain_live_stop_ack_consumes_matching_off_state_and_times_out_cleanly() {
        use freefall_client_core::fakes;
        use freefall_client_core::transport::{Transport, mem_pair};

        let (backends, _) = fakes::backends(None);
        let (end, mut peer) = mem_pair();
        let mut client = Client::new(ClientConfig::new("stardive-windows/0.1"), end, backends);

        peer.send_text(r#"{"type":"computer.commands","data":{"cmds":[{"cmd_id":"stale","line":"say 1","mode":"drive","frame_seq":1}]}}"#.into())
            .unwrap();
        peer.send_text(r#"{"type":"live.transcript","data":{"role":"agent","text":"tail"}}"#.into())
            .unwrap();
        peer.send_text(r#"{"type":"live.state","data":{"on":false}}"#.into())
            .unwrap();
        assert!(drain_live_stop_ack(&mut client, Duration::from_millis(200)));

        assert!(client.results.is_empty(), "a stop drain dispatched a late command");
        peer.send_text(r#"{"type":"computer.commands","data":{"cmds":[{"cmd_id":"stale","line":"say 1","mode":"drive","frame_seq":1}]}}"#.into())
            .unwrap();
        assert!(drain_live_backlog(&mut client));
        assert!(client.pump(Duration::ZERO).unwrap().is_none());
        assert!(client.results.is_empty(), "live startup dispatched a late command");

        // Without an ack, drain returns false so caller drops the stale session.
        assert!(!drain_live_stop_ack(&mut client, Duration::from_millis(40)));
    }

    #[test]
    fn ui_surface_patch_data_routes_to_both_island_and_pinned() {
        assert_eq!(
            ui_surface_targets("patch_data", "ephemeral", "island_card"),
            &["island", "pinned"]
        );
        assert_eq!(
            ui_surface_targets("patch_data", "pinned", "corner_pill"),
            &["island", "pinned"]
        );
        assert_eq!(ui_surface_targets("render", "pinned", "island_card"), &["pinned"]);
        assert_eq!(ui_surface_targets("render", "ephemeral", "corner_pill"), &["pinned"]);
        assert_eq!(ui_surface_targets("render", "ephemeral", "island_card"), &["island"]);
    }

    #[test]
    fn idle_ui_turn_tracker_tracks_task_lifecycle_and_settle_timeouts() {
        use freefall_client_core::protocol::{LabelUpdated, Say, TaskUpdated};

        let t0 = Instant::now();
        let mut tracker = IdleTurnTracker::new(t0);
        assert!(!tracker.timed_out(t0 + Duration::from_secs(2), false));
        assert!(tracker.timed_out(t0 + IDLE_UI_INITIAL_ACK_TIMEOUT, false));

        // Direct answer without active task settles after quiet window.
        let say = BrainEvent::Say(Say {
            text: "已更新".into(),
            kind: None,
            options: None,
        });
        assert!(!tracker.on_event(&say, t0 + Duration::from_millis(100)));
        assert!(!tracker.timed_out(t0 + Duration::from_millis(400), false));
        assert!(tracker.timed_out(t0 + Duration::from_millis(100) + IDLE_UI_QUIET_SETTLE, false));

        // Active task waits until done + Listening label.
        let mut task_tracker = IdleTurnTracker::new(t0);
        let active = BrainEvent::TaskUpdated(TaskUpdated {
            task_id: json!(1),
            title: "t".into(),
            state: "active".into(),
            origin: Some("user".into()),
        });
        assert!(!task_tracker.on_event(&active, t0 + Duration::from_millis(50)));
        assert!(!task_tracker.timed_out(t0 + Duration::from_secs(10), false));
        let done = BrainEvent::TaskUpdated(TaskUpdated {
            task_id: json!(1),
            title: "t".into(),
            state: "done".into(),
            origin: Some("user".into()),
        });
        assert!(!task_tracker.on_event(&done, t0 + Duration::from_secs(2)));
        let listening = BrainEvent::Label(LabelUpdated {
            label: "Listening".into(),
            detail: None,
            nack_id: None,
        });
        assert!(task_tracker.on_event(&listening, t0 + Duration::from_secs(2)));
    }

    #[test]
    fn raixis_profile_parses_fractional_and_string_amounts_and_tracks_staleness() {
        let frac = RaixisProfile::from_bridge_value(&json!({
            "signed": true,
            "realtime": true,
            "qwenRealtime": true,
            "credits": 0.5,
            "debt": 0
        }));
        assert!((frac.credits - 0.5).abs() < 1e-9);
        assert_eq!(frac.debt, 0.0);
        assert!(frac.validate_for_run().is_ok());
        assert!(!frac.is_stale(Duration::from_secs(60)));
        assert!(!frac.needs_refresh(Duration::from_secs(60)));
        assert!(frac.is_stale(Duration::ZERO));
        assert!(frac.needs_refresh(Duration::ZERO));

        let frac_debt = RaixisProfile::from_bridge_value(&json!({
            "signed": true,
            "credits": "88.9",
            "debt": "0.25"
        }));
        assert!((frac_debt.credits - 88.9).abs() < 1e-9);
        assert!((frac_debt.debt - 0.25).abs() < 1e-9);
        assert!(frac_debt.validate_for_run().is_err());
        assert!(frac_debt.needs_refresh(Duration::from_secs(60)));

        let bad_str = RaixisProfile::from_bridge_value(&json!({
            "signed": true,
            "credits": "not-a-number",
            "debt": null
        }));
        assert_eq!(bad_str.credits, 0.0);
        assert!(bad_str.validate_for_run().is_err());
        assert!(bad_str.needs_refresh(Duration::from_secs(60)));

        let slot = Arc::new(Mutex::new(Some(frac)));
        mark_raixis_profile_stale(&slot);
        let invalidated = slot.lock().unwrap().clone().unwrap();
        assert!(invalidated.is_stale(Duration::from_secs(60)));
        assert!(invalidated.needs_refresh(Duration::from_secs(60)));

        assert!(is_auth_or_billing_error("HTTP 402"));
        assert!(is_auth_or_billing_error("锐识积分不足，请充值后恢复监听。"));
        assert!(is_auth_or_billing_error("锐识登录已过期，请重新登录。"));
        assert!(!is_auth_or_billing_error("网络超时，请重试。"));
    }
}

#[test]
fn spoken_authority_is_final_exact_and_bound_to_fresh_microphone_audio() {
    let mut tr: freefall_client_core::protocol::brain::LiveTranscript = serde_json::from_value(
        json!({"role":"user","text":"确认","final":true,"confirm_id":"local-c1","audio_seq":50}),
    )
    .unwrap();
    let decide = |t: &freefall_client_core::protocol::brain::LiveTranscript| spoken_decision(t, "local-c1", 30, 70);
    assert_eq!(decide(&tr), Some(true));
    tr.text = "取消".into();
    assert_eq!(decide(&tr), Some(false));
    tr.text = "不确认".into();
    assert_eq!(decide(&tr), None);
    tr.text = "确认".into();
    for seq in [None, Some(30), Some(71)] {
        tr.audio_seq = seq;
        assert_eq!(decide(&tr), None);
    }
    tr.audio_seq = Some(50);
    tr.role = Speaker::Agent;
    assert_eq!(decide(&tr), None);
    tr.role = Speaker::User;
    tr.is_final = Some(false);
    assert_eq!(decide(&tr), None);
    tr.is_final = Some(true);
    tr.confirm_id = Some("old".into());
    assert_eq!(decide(&tr), None);
}
