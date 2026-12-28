use super::*;
use crate::ax_guard::{AxReadOutcome, AxTargetSnapshot};
use crate::backend::{Accessibility, Capture, Frame, Overlay};
use crate::fakes::{self, FakeHandles};
use crate::transport::{MemTransport, mem_pair};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

#[derive(Clone, Default)]
struct Desktop {
    evidence: Rc<Cell<u8>>,
    copied: Rc<Cell<Option<[u32; 4]>>>,
    drawn: Rc<RefCell<Vec<String>>>,
    secure: Rc<Cell<bool>>,
}
impl Capture for Desktop {
    fn displays(&self) -> Vec<DisplayInfo> {
        vec![]
    }
    fn display_bounds(&self, _: u32) -> Option<[f64; 4]> {
        None
    }
    fn windows(&self) -> Vec<privacy::WindowInfo> {
        vec![]
    }
    fn grab(&mut self, _: u32, _: &privacy::CapturePlan) -> Result<Frame, String> {
        unreachable!()
    }
    fn review_stamp(&mut self, _: u32, _: Option<(i32, i32)>) -> Option<Vec<u8>> {
        Some(vec![self.evidence.get()])
    }
    fn copy_region(&mut self, seq: u32, r: [u32; 4]) -> Result<(), String> {
        assert_eq!(seq, 1);
        self.copied.set(Some(r));
        Ok(())
    }
}
impl Accessibility for Desktop {
    fn tree(&mut self, _: TargetBinding, _: [f64; 4], _: [u32; 2]) -> Result<Vec<privacy::AxNode>, String> {
        unreachable!()
    }
    fn act(&mut self, _: TargetBinding, _: &AxElement, _: &AxAction) -> Result<&'static str, String> {
        unreachable!()
    }
    fn review_point(&mut self, x: f64, _: f64, _: Option<TargetBinding>) -> AxReadOutcome {
        if x > 50. {
            return AxReadOutcome::TimedOut;
        }
        AxReadOutcome::Resolved(AxTargetSnapshot {
            role: "Button".into(),
            title: "删除 secret".into(),
            value: "draft".into(),
            ..Default::default()
        })
    }
}
impl Overlay for Desktop {
    fn dismiss_latest(&mut self) -> Option<Vec<String>> {
        Some(vec!["foo".into()])
    }
    fn supports_draw(&self) -> bool {
        true
    }
    fn check_area(&mut self, _: &str, _: &Value, _: Mapping) -> Result<(), String> {
        if self.secure.get() {
            Err("secure_input".into())
        } else {
            Ok(())
        }
    }
    fn annotate(&mut self, shape: &str, args: Value, m: Mapping) -> Result<(), String> {
        self.check_area(shape, &args, m)?;
        self.drawn.borrow_mut().push(shape.into());
        Ok(())
    }
    fn draw(&mut self, _: &InkDraw, _: [f64; 4], _: Option<[u32; 2]>) {}
    fn clear(&mut self) {
        self.drawn.borrow_mut().push("clear".into());
    }
}

fn fixture() -> (Client<MemTransport>, MemTransport, Desktop, FakeHandles) {
    let (tx, rx) = mem_pair();
    let (mut b, h) = fakes::backends(None);
    let d = Desktop::default();
    b.capture = Box::new(d.clone());
    b.ax = Box::new(d.clone());
    b.overlay = Some(Box::new(d.clone()));
    let mut cfg = ClientConfig::new("windows");
    cfg.platform = Some("windows".into());
    cfg.owner_token = Some("owner".into());
    cfg.confirm = ConfirmPolicy::Defer;
    let mut c = Client::new(cfg, tx, b);
    c.session = Some("test".into());
    c.frames.push_back((
        1,
        Mapping {
            frame: [800, 600],
            region: [0., 0., 800., 600.],
        },
    ));
    c.seq = 1;
    (c, rx, d, h)
}

fn cmd(line: &str) -> WireCommand {
    serde_json::from_value(json!({"cmd_id":"c1","line":line,"seq":1,"frame_seq":1,"mode":"drive"})).unwrap()
}

#[test]
fn emergency_revokes_local_card_before_worker_cleanup() {
    use crate::final_gate::RunInterrupt;

    let (mut c, _peer, _, h) = fixture();
    let run = RunInterrupt::default();
    c.final_gate().bind_run(run.clone());
    let mut action = cmd("click 10 20");
    action.confirm_handoff = Some(true);
    action.sensitive_intent = Some(true);
    let obs = c.execute(&action).observed.unwrap();
    let id = "local-c1";
    c.handle(&BrainEvent::ConfirmRequest(ConfirmRequest {
        confirm_id: id.into(),
        cmd_id: Some("c1".into()),
        summary: obs["confirm_summary"].as_str().unwrap().into(),
        countdown_s: 30.,
    }))
    .unwrap();
    assert!(c.review_active(id));
    run.stop();
    assert!(!c.review_active(id));
    assert!(c.send_confirm_reply(id, true).is_err());
    c.send_user_stop().unwrap();
    c.reset_stopped_for_new_run();
    c.final_gate().bind_run(RunInterrupt::default());
    assert!(!c.review_active(id));
    assert!(!c.stopped());
    assert!(h.posted.borrow().is_empty());
}

#[test]
fn local_gate_only_releases_the_exact_approved_action_once() {
    for line in ["click 10 20", "click 100 40", "press alt+f4"] {
        for case in [
            "accept",
            "deny",
            "timeout",
            "no_decision",
            "drift",
            "restored",
            "mismatch",
            "token",
            "missing",
            "wrong_id",
            "interrupt",
            "epoch",
            "read_only",
            "stop",
        ] {
            let (mut c, _peer, d, h) = fixture();
            let mut a = cmd(line);
            a.confirm_handoff = Some(true);
            a.sensitive_intent = Some(true);
            let refusal = c.execute(&a);
            assert_eq!(refusal.error.as_deref(), Some("local_ax_guard_confirm"), "{line}");
            let obs = refusal.observed.unwrap();
            assert_eq!(obs["posted"], "0");
            assert_eq!(obs["via"], "none");
            assert!(!obs.to_string().contains("secret") && !obs.to_string().contains("draft"));
            assert!(h.posted.borrow().is_empty());
            let id = "local-c1";
            c.handle(&BrainEvent::ConfirmRequest(ConfirmRequest {
                confirm_id: id.into(),
                cmd_id: Some("c1".into()),
                summary: obs["confirm_summary"].as_str().unwrap().into(),
                countdown_s: 30.,
            }))
            .unwrap();
            if case == "timeout" {
                c.review.as_mut().unwrap().deadline = Instant::now();
            }
            if case != "no_decision" {
                c.send_confirm_reply(id, case != "deny").unwrap();
            }
            a.confirm_token = Some(obs["confirm_token"].as_str().unwrap().into());
            a.confirm_handoff = None;
            match case {
                "drift" => d.evidence.set(1),
                "restored" => {
                    d.evidence.set(1);
                    c.review.as_mut().unwrap().checked -= Duration::from_secs(1);
                    c.poll_user().unwrap();
                    d.evidence.set(0);
                }
                "mismatch" => a.line = "click 7 8".into(),
                "missing" => {
                    a.confirm_token = None;
                    a.sensitive_intent = None;
                }
                "wrong_id" => a.cmd_id = "another".into(),
                "interrupt" => {
                    c.final_gate.record_interrupt(1., true);
                }
                "token" => a.confirm_token = Some("wrong".into()),
                "epoch" => a.epoch = Some(9),
                "read_only" => a.readonly_mode = Some(true),
                "stop" => {
                    c.release_input();
                }
                _ => {}
            }
            let result = c.execute(&a);
            assert_eq!(result.ok, case == "accept", "{line} {case} {result:?}");
            let count = h.posted.borrow().len();
            assert_eq!(count > 0, case == "accept");
            a.confirm_token = Some(obs["confirm_token"].as_str().unwrap().into());
            assert!(!c.execute(&a).ok);
            assert_eq!(h.posted.borrow().len(), count);
        }
    }
}

#[test]
fn command_stream_draws_copies_and_clears_without_injecting_input() {
    let (mut c, mut peer, d, h) = fixture();
    for line in [
        "box 1 2 80 40 @foo keep",
        "circle 8 9 3",
        "ellipse 1 2 30 40",
        "line 0 1 2 3",
        "arrow 1 2 3 4",
        "stroke 1 2 3 4",
        "pen 1 2 3 4",
        "step 2 20 30",
        "label 20 30 \"hi\"",
        "card 20 30 \"hi\"",
        "text 20 30 \"hi\"",
        "marker 20 30 1 2",
        "highlight 1 2 3 4",
        "erase @foo",
        "erase 1 2 3 4",
        "clear",
        "answer \"ok\"",
    ] {
        let result = c.execute(&cmd(line));
        assert!(result.ok, "{line}: {result:?}");
        assert_eq!(
            d.drawn.borrow().last().unwrap(),
            line.split_whitespace().next().unwrap()
        );
    }
    let mut copy = cmd("copy 1 2 40 30");
    copy.readonly_mode = Some(true);
    assert!(!c.execute(&copy).ok);
    copy.readonly_mode = None;
    d.secure.set(true);
    assert!(!c.execute(&copy).ok);
    assert!(!c.execute(&cmd("box 1 2 40 30")).ok);
    d.secure.set(false);
    for bad in [
        "box 790 5 50 50",
        "copy -1 0 8 8",
        "copy 1 2 900 50",
        "step 100 5 5",
        "stroke 1 1",
    ] {
        assert!(!c.execute(&cmd(bad)).ok, "{bad}");
    }
    assert!(d.copied.get().is_none());
    let receipt = c.execute(&copy).observed.unwrap();
    assert_eq!(receipt["copied"], "picture");
    assert_eq!(receipt["highlighted"], true);
    assert_eq!(d.copied.get(), Some([1, 2, 40, 30]));
    c.on_user_event(UserEvent {
        kind: safety::UserEventKind::KeyDown { escape: true },
        tag: 0,
        t: 1.,
    })
    .unwrap();
    assert_eq!(d.drawn.borrow().last().unwrap(), "clear");
    let Some(Incoming::Text(msg)) = peer.recv(Duration::ZERO).unwrap() else {
        panic!()
    };
    assert!(msg.contains("draw.event") && msg.contains("cleared"));
    c.dismiss_latest().unwrap();
    let Some(Incoming::Text(msg)) = peer.recv(Duration::ZERO).unwrap() else {
        panic!()
    };
    assert!(msg.contains("dismissed") && msg.contains("foo"));
    assert!(h.posted.borrow().is_empty());
}

#[derive(Clone)]
struct InspectCap {
    requests: Rc<RefCell<Vec<Option<u32>>>>,
    display_scale: f64,
}

impl Capture for InspectCap {
    fn displays(&self) -> Vec<DisplayInfo> {
        vec![DisplayInfo {
            id: 1,
            width_pt: 3840.0,
            height_pt: 2160.0,
            scale: self.display_scale,
            origin: [0.0, 0.0],
        }]
    }
    fn display_bounds(&self, display: u32) -> Option<[f64; 4]> {
        (display == 1).then_some([0.0, 0.0, 3840.0, 2160.0])
    }
    fn windows(&self) -> Vec<privacy::WindowInfo> {
        vec![]
    }
    fn grab(&mut self, _: u32, _: &privacy::CapturePlan) -> Result<Frame, String> {
        self.grab_with_options(
            1,
            &privacy::CapturePlan {
                region: [0.0, 0.0, 3840.0, 2160.0],
                keep: None,
                windows: None,
            },
            crate::backend::GrabOptions::default(),
        )
        .map(|(f, _)| f)
    }
    fn supports_frame_inspect(&self) -> bool {
        true
    }
    fn grab_with_options(
        &mut self,
        _: u32,
        _: &privacy::CapturePlan,
        opts: crate::backend::GrabOptions,
    ) -> Result<(Frame, crate::backend::FrameCaptureTime), String> {
        self.requests.borrow_mut().push(opts.inspect_max_edge);
        let (width, height) = match opts.inspect_max_edge {
            Some(edge) => (edge, (edge * 9) / 16),
            None => (1920, 1080),
        };
        Ok((
            Frame {
                jpeg: fakes::FIXTURE_JPEG.to_vec(),
                width,
                height,
                owner: None,
            },
            crate::backend::FrameCaptureTime::Unsupported,
        ))
    }
}

#[test]
fn frame_inspect_advertises_capability_coalesces_requests_and_keeps_display_scale_constant() {
    let (tx, mut peer) = mem_pair();
    let (mut b, _) = fakes::backends(None);
    let requests = Rc::new(RefCell::new(Vec::new()));
    b.capture = Box::new(InspectCap {
        requests: Rc::clone(&requests),
        display_scale: 1.0,
    });
    let mut cfg = ClientConfig::new("stardive-windows/0.1");
    cfg.mode = Mode::Drive;
    let mut c = Client::new(cfg, tx, b);

    peer.send_text(
        json!({
            "type": "session.created",
            "id": "b1",
            "session": "s1",
            "ts": 0.1,
            "data": {"session": "s1", "brain": "test", "mode": "drive", "modes": ["drive"]}
        })
        .to_string(),
    )
    .unwrap();
    c.start(Duration::from_secs(1)).unwrap();

    let created = match peer.recv(Duration::ZERO).unwrap().unwrap() {
        Incoming::Text(t) => serde_json::from_str::<Value>(&t).unwrap(),
        _ => panic!("expected session.create"),
    };
    let caps = created["data"]["capabilities"].as_array().unwrap();
    assert!(caps.iter().any(|v| v == "frame.inspect"));

    // Send cruise frame first.
    assert!(c.capture_once().unwrap());
    let mut metas = Vec::new();
    while let Some(inc) = peer.recv(Duration::ZERO).unwrap() {
        if let Incoming::Text(t) = inc {
            let v: Value = serde_json::from_str(&t).unwrap();
            if v["type"] == ev::FRAME_META {
                metas.push(v["data"].clone());
            }
        }
    }
    assert_eq!(metas.len(), 1);
    assert_eq!(metas[0]["width"], 1920);
    assert_eq!(metas[0]["height"], 1080);
    assert_eq!(metas[0]["scale"], 1.0);

    // Out-of-range max_edge is ignored; valid requests coalesce to max().
    for edge in [640u32, 2048, 2560, 8192] {
        peer.send_text(
            json!({
                "type": "frame.request",
                "id": "r",
                "session": "s1",
                "ts": 0.2,
                "data": {"max_edge": edge}
            })
            .to_string(),
        )
        .unwrap();
        let _ = c.pump(Duration::ZERO).unwrap();
    }
    assert_eq!(c.take_pending_inspect(), Some(2560));
    assert_eq!(c.take_pending_inspect(), None);

    // High-res inspect frame keeps DisplayInfo.scale constant (1.0) so brain's
    // `same_surface_geometry` matches cruise <-> inspect seamlessly.
    assert!(c.capture_inspect(2560).unwrap());
    while let Some(inc) = peer.recv(Duration::ZERO).unwrap() {
        if let Incoming::Text(t) = inc {
            let v: Value = serde_json::from_str(&t).unwrap();
            if v["type"] == ev::FRAME_META {
                metas.push(v["data"].clone());
            }
        }
    }
    assert_eq!(metas.len(), 2);
    assert_eq!(metas[1]["width"], 2560);
    assert_eq!(metas[1]["height"], 1440);
    assert_eq!(metas[1]["scale"], 1.0);
    assert_eq!(*requests.borrow(), vec![None, Some(2560)]);

    // Stale `pending_inspect_max_edge` MUST be cleared on interrupt, Paused/Listening,
    // stop_live(false), send_user_stop, and Esc-twice KillAll.
    let queue_inspect = |peer: &mut MemTransport, c: &mut Client<MemTransport>| {
        peer.send_text(
            json!({
                "type": "frame.request",
                "id": "r_clear",
                "session": "s1",
                "ts": 0.3,
                "data": {"max_edge": 2048}
            })
            .to_string(),
        )
        .unwrap();
        let _ = c.pump(Duration::ZERO).unwrap();
        assert!(c.has_pending_inspect());
    };

    queue_inspect(&mut peer, &mut c);
    peer.send_text(
        json!({
            "type": "live.activity",
            "id": "la1",
            "session": "s1",
            "ts": 0.35,
            "data": {"interrupted": true, "cancel_actions": true}
        })
        .to_string(),
    )
    .unwrap();
    let _ = c.pump(Duration::ZERO).unwrap();
    assert!(!c.has_pending_inspect(), "cancel_actions must clear pending inspect");

    for label in ["Paused", "Listening"] {
        queue_inspect(&mut peer, &mut c);
        peer.send_text(
            json!({
                "type": "computer.label.updated",
                "id": "lbl",
                "session": "s1",
                "ts": 0.4,
                "data": {"label": label}
            })
            .to_string(),
        )
        .unwrap();
        let _ = c.pump(Duration::ZERO).unwrap();
        assert!(!c.has_pending_inspect(), "{label} must clear pending inspect");
    }

    queue_inspect(&mut peer, &mut c);
    c.stop_live(false).unwrap();
    assert!(!c.has_pending_inspect(), "stop_live(false) must clear pending inspect");

    queue_inspect(&mut peer, &mut c);
    c.send_user_stop().unwrap();
    assert!(!c.has_pending_inspect(), "send_user_stop must clear pending inspect");

    c.reset_stopped_for_new_run();
    queue_inspect(&mut peer, &mut c);
    c.on_user_event(safety::UserEvent {
        kind: safety::UserEventKind::KeyDown { escape: true },
        tag: 0,
        t: 1.0,
    })
    .unwrap();
    c.on_user_event(safety::UserEvent {
        kind: safety::UserEventKind::KeyDown { escape: true },
        tag: 0,
        t: 1.2,
    })
    .unwrap();
    assert!(c.stopped());
    assert!(!c.has_pending_inspect(), "Esc twice KillAll must clear pending inspect");
}

struct PrivateClickInput;
impl crate::backend::Input for PrivateClickInput {
    fn supports_private_click(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "win32"
    }
    fn post(&mut self, _: &[plan::PlannedEvent], _: Mode, _: Option<TargetBinding>) -> Result<&'static str, String> {
        Ok("win32")
    }
}

#[test]
fn windows_private_click_session_omits_frame_inspect_to_protect_proof_chain() {
    let token = "0123456789abcdef".repeat(4);
    let (tx, mut peer) = mem_pair();
    let (mut b, _) = fakes::backends(None);
    b.capture = Box::new(InspectCap {
        requests: Rc::new(RefCell::new(Vec::new())),
        display_scale: 1.0,
    });
    b.input = Box::new(PrivateClickInput);
    let mut cfg = ClientConfig::new("stardive-windows/0.1");
    cfg.mode = Mode::Background;
    cfg.scope = CaptureScope::Private {
        display: 1,
        binding: TargetBinding { pid: 42, start_time: 7 },
        name: "notepad".into(),
    };
    cfg.owner_token = Some(token.clone());
    let mut c = Client::new(cfg, tx, b);

    // Reply with a valid brain owner_proof matching the nonce in session.create.
    let t = std::thread::spawn(move || {
        let mut created_caps = None;
        for _ in 0..50 {
            if let Ok(Some(Incoming::Text(txt))) = peer.recv(Duration::from_millis(10)) {
                let v: Value = serde_json::from_str(&txt).unwrap();
                if v["type"] == ev::SESSION_CREATE {
                    let nonce = v["data"]["owner_nonce"].as_str().unwrap();
                    created_caps = Some(v["data"]["capabilities"].clone());
                    let proof = crate::owner::proof(&token, crate::owner::Role::Brain, nonce);
                    peer.send_text(
                        json!({
                            "type": "session.created",
                            "id": "b1",
                            "session": "s1",
                            "ts": 0.1,
                            "data": {
                                "session": "s1",
                                "brain": "test",
                                "mode": "background",
                                "modes": ["background"],
                                "owner_proof": proof
                            }
                        })
                        .to_string(),
                    )
                    .unwrap();
                    break;
                }
            }
        }
        (peer, created_caps.unwrap())
    });
    c.start(Duration::from_secs(2)).unwrap();
    let (mut peer, caps_val) = t.join().unwrap();
    let caps = caps_val.as_array().unwrap();
    assert!(caps.iter().any(|v| v == "input.private_click"));
    assert!(
        !caps.iter().any(|v| v == "frame.inspect"),
        "private_click session must not advertise frame.inspect"
    );
    assert!(
        !caps.iter().any(|v| v == "frame.inspect.region"),
        "private_click session must not advertise frame.inspect.region"
    );
    // Even if a peer sends `frame.request` during active Raixis-Qwen private_click,
    // it must be ignored so private_chain & bound_text stay intact.
    c.start_live(Some("raixis-realtime:qwen3.8-omni-flash-realtime"), false)
        .unwrap();
    peer.send_text(
        json!({
            "type": "frame.request",
            "id": "r_priv",
            "session": "s1",
            "ts": 0.2,
            "data": {"max_edge": 2048}
        })
        .to_string(),
    )
    .unwrap();
    let _ = c.pump(Duration::ZERO).unwrap();
    assert!(!c.has_pending_inspect());
}

struct InspectRegionCap {
    regions: Rc<RefCell<Vec<Option<[u32; 4]>>>>,
    last_crop: Option<[f64; 4]>,
}

impl Capture for InspectRegionCap {
    fn displays(&self) -> Vec<DisplayInfo> {
        vec![DisplayInfo {
            id: 1,
            width_pt: 3840.0,
            height_pt: 2160.0,
            scale: 1.0,
            origin: [0.0, 0.0],
        }]
    }
    fn display_bounds(&self, id: u32) -> Option<[f64; 4]> {
        (id == 1).then_some([0.0, 0.0, 3840.0, 2160.0])
    }
    fn windows(&self) -> Vec<crate::privacy::WindowInfo> {
        vec![]
    }
    fn grab(&mut self, d: u32, plan: &privacy::CapturePlan) -> Result<Frame, String> {
        self.grab_with_options(d, plan, crate::backend::GrabOptions::default())
            .map(|(f, _)| f)
    }
    fn supports_frame_inspect(&self) -> bool {
        true
    }
    fn supports_frame_inspect_region(&self) -> bool {
        true
    }
    fn take_last_crop_region(&mut self) -> Option<[f64; 4]> {
        self.last_crop.take()
    }
    fn grab_with_options(
        &mut self,
        _: u32,
        _: &privacy::CapturePlan,
        opts: crate::backend::GrabOptions,
    ) -> Result<(Frame, crate::backend::FrameCaptureTime), String> {
        self.regions.borrow_mut().push(opts.inspect_region);
        let (width, height) = if let Some([rx, ry, rw, rh]) = opts.inspect_region {
            self.last_crop = Some([rx as f64, ry as f64, rw as f64, rh as f64]);
            (992, 640)
        } else {
            self.last_crop = None;
            (1920, 1080)
        };
        Ok((
            Frame {
                jpeg: fakes::FIXTURE_JPEG.to_vec(),
                width,
                height,
                owner: None,
            },
            crate::backend::FrameCaptureTime::Unsupported,
        ))
    }
}

#[test]
fn frame_inspect_region_advertises_capability_emits_crop_region_and_preserves_full_surface_mappings() {
    let (tx, mut peer) = mem_pair();
    let (mut b, _) = fakes::backends(None);
    let regions = Rc::new(RefCell::new(Vec::new()));
    b.capture = Box::new(InspectRegionCap {
        regions: Rc::clone(&regions),
        last_crop: None,
    });
    let mut cfg = ClientConfig::new("stardive-windows/0.1");
    cfg.mode = Mode::Drive;
    let mut c = Client::new(cfg, tx, b);

    peer.send_text(
        json!({
            "type": "session.created",
            "id": "b1",
            "session": "s1",
            "ts": 0.1,
            "data": {"session": "s1", "brain": "test", "mode": "drive", "modes": ["drive"]}
        })
        .to_string(),
    )
    .unwrap();
    c.start(Duration::from_secs(1)).unwrap();

    let created = match peer.recv(Duration::ZERO).unwrap().unwrap() {
        Incoming::Text(t) => serde_json::from_str::<Value>(&t).unwrap(),
        _ => panic!("expected session.create"),
    };
    let caps = created["data"]["capabilities"].as_array().unwrap();
    assert!(caps.iter().any(|v| v == "frame.inspect"));
    assert!(caps.iter().any(|v| v == "frame.inspect.region"));

    // Baseline full-surface frame (seq 1).
    assert!(c.capture_once().unwrap());
    let mut metas = Vec::new();
    while let Some(inc) = peer.recv(Duration::ZERO).unwrap() {
        if let Incoming::Text(t) = inc {
            let v: Value = serde_json::from_str(&t).unwrap();
            if v["type"] == ev::FRAME_META {
                metas.push(v["data"].clone());
            }
        }
    }
    assert_eq!(metas.len(), 1);
    assert!(metas[0].get("crop_region").is_none());

    // Invalid region is ignored cleanly.
    peer.send_text(
        json!({
            "type": "frame.request",
            "id": "r_bad",
            "session": "s1",
            "ts": 0.2,
            "data": {"max_edge": 1280, "region": [100, 100, 0, 100]}
        })
        .to_string(),
    )
    .unwrap();
    let _ = c.pump(Duration::ZERO).unwrap();
    assert!(!c.has_pending_inspect());

    // Valid region request flows through take_pending_inspect -> capture_inspect and emits crop_region.
    peer.send_text(
        json!({
            "type": "frame.request",
            "id": "r_roi",
            "session": "s1",
            "ts": 0.3,
            "data": {"max_edge": 1280, "region": [120, 380, 330, 326]}
        })
        .to_string(),
    )
    .unwrap();
    let _ = c.pump(Duration::ZERO).unwrap();
    let edge = c.take_pending_inspect().unwrap();
    assert_eq!(edge, 1280);
    assert!(c.capture_inspect(edge).unwrap());
    assert!(c.last_inspect_was_roi());

    while let Some(inc) = peer.recv(Duration::ZERO).unwrap() {
        if let Incoming::Text(t) = inc {
            let v: Value = serde_json::from_str(&t).unwrap();
            if v["type"] == ev::FRAME_META {
                metas.push(v["data"].clone());
            }
        }
    }
    assert_eq!(metas.len(), 2);
    assert_eq!(metas[1]["width"], 992);
    assert_eq!(metas[1]["height"], 640);
    assert_eq!(metas[1]["crop_region"], json!([120.0, 380.0, 330.0, 326.0]));
    assert!(metas[1].get("tile_grid").is_none());
    assert!(metas[1].get("diff_tiles").is_none());
    assert_eq!(*regions.borrow(), vec![None, Some([120, 380, 330, 326])]);

    // A newer full-surface frame.request (region: None) supersedes a queued ROI request instead of
    // keeping the stale ROI region.
    peer.send_text(
        json!({
            "type": "frame.request",
            "id": "r_roi2",
            "session": "s1",
            "ts": 0.4,
            "data": {"max_edge": 1280, "region": [200, 200, 400, 400]}
        })
        .to_string(),
    )
    .unwrap();
    peer.send_text(
        json!({
            "type": "frame.request",
            "id": "r_full",
            "session": "s1",
            "ts": 0.5,
            "data": {"max_edge": 2048}
        })
        .to_string(),
    )
    .unwrap();
    let _ = c.pump(Duration::ZERO).unwrap();
    let _ = c.pump(Duration::ZERO).unwrap();
    let full_edge = c.take_pending_inspect().unwrap();
    assert_eq!(full_edge, 2048);
    assert!(c.capture_inspect(full_edge).unwrap());
    assert!(!c.last_inspect_was_roi());
    assert_eq!(*regions.borrow(), vec![None, Some([120, 380, 330, 326]), None]);
}

#[test]
fn gate1_epoch_floor_advances_only_when_live_or_epoch_observed_and_nack_sent() {
    let (tx, _peer) = mem_pair();
    let (b, h) = fakes::backends(None);
    let mut cfg = ClientConfig::new("stardive-windows/0.1");
    cfg.platform = Some("windows".into());
    cfg.mode = Mode::Drive;
    let mut c = Client::new(cfg, tx, b);

    // 1. User stop before any live/qwen run or observed epoch must NOT bump
    // min_accepted_epoch from 0 to 1, so the subsequent first text task (epoch=0) succeeds.
    c.send_user_stop().unwrap();
    assert!(c.final_gate().last_interrupt_ts() > 0.0);
    assert_eq!(c.final_gate().min_accepted_epoch(), 0);

    // Start fresh run, capture a post-stop frame, and submit a hosted Qwen text task.
    c.reset_stopped_for_new_run();
    assert!(c.capture_once().unwrap());
    c.send_text_with_live_provider("sum column L", Some("raixis-realtime:qwen3.8-omni-flash-realtime"))
        .unwrap();
    let fresh_ts = c.final_gate().last_interrupt_ts() + 1.0;
    let mut cmd = serde_json::from_value::<crate::protocol::WireCommand>(json!({
        "cmd_id": "t1",
        "line": "click 10 20",
        "mode": "drive",
        "seq": 1,
        "frame_seq": 1,
        "frame_ts": fresh_ts,
        "epoch": 0
    }))
    .unwrap();
    let ok_res = c.execute(&cmd);
    assert!(ok_res.ok, "first epoch=0 command must succeed: {ok_res:?}");
    assert_eq!(c.final_gate().min_accepted_epoch(), 0);
    assert!(c.final_gate().has_observed_epoch());
    let posted_after_t1 = h.posted.borrow().len();
    assert!(posted_after_t1 > 0);

    // 2. Now that hosted_qwen_text is active and epoch=0 was observed, a user stop
    // emits `input.nack` AND advances `min_accepted_epoch` to 1, vetoing stale epoch=0
    // commands while accepting epoch=1 commands on a fresh frame.
    c.send_user_stop().unwrap();
    assert_eq!(c.final_gate().min_accepted_epoch(), 1);
    c.reset_stopped_for_new_run();
    assert!(c.capture_once().unwrap());
    let post_stop_ts = c.final_gate().last_interrupt_ts() + 1.0;
    cmd.cmd_id = "t2_stale".into();
    cmd.seq = Some(2);
    cmd.frame_seq = Some(2);
    cmd.frame_ts = Some(post_stop_ts);
    cmd.epoch = Some(0);
    let stale_res = c.execute(&cmd);
    assert!(!stale_res.ok);
    assert_eq!(stale_res.error.as_deref(), Some("stale_context"));
    assert_eq!(
        stale_res
            .observed
            .as_ref()
            .and_then(|v| v.get("posted"))
            .and_then(|v| v.as_str()),
        Some("0")
    );
    assert_eq!(h.posted.borrow().len(), posted_after_t1);

    cmd.cmd_id = "t3_ok".into();
    cmd.epoch = Some(1);
    let next_res = c.execute(&cmd);
    assert!(next_res.ok, "epoch=1 command after stop must succeed: {next_res:?}");
    assert!(h.posted.borrow().len() > posted_after_t1);
}

#[test]
fn send_text_live_provider_followed_immediately_by_user_stop_does_not_poison_epoch_zero() {
    let (tx, _peer) = mem_pair();
    let (b, h) = fakes::backends(None);
    let mut cfg = ClientConfig::new("stardive-windows/0.1");
    cfg.platform = Some("windows".into());
    cfg.mode = Mode::Drive;
    let mut c = Client::new(cfg, tx, b);

    // Client sends hosted Qwen text request and user hits Stop BEFORE server creates
    // `_qwen_text_agent` or sends any epoch-bearing command.
    c.send_text_with_live_provider("open calc", Some("raixis-realtime:qwen3.8-omni-flash-realtime"))
        .unwrap();
    c.send_user_stop().unwrap();
    assert_eq!(
        c.final_gate().min_accepted_epoch(),
        0,
        "stopping before any epoch was observed must not raise min_accepted_epoch above 0"
    );

    // Next text task on the same persistent session starts at epoch=0 on a fresh frame.
    c.reset_stopped_for_new_run();
    assert!(c.capture_once().unwrap());
    c.send_text_with_live_provider("open notepad", Some("raixis-realtime:qwen3.8-omni-flash-realtime"))
        .unwrap();
    let fresh_ts = c.final_gate().last_interrupt_ts() + 1.0;
    let cmd = serde_json::from_value::<crate::protocol::WireCommand>(json!({
        "cmd_id": "after_early_stop",
        "line": "click 10 20",
        "mode": "drive",
        "seq": 1,
        "frame_seq": 1,
        "frame_ts": fresh_ts,
        "epoch": 0
    }))
    .unwrap();
    let res = c.execute(&cmd);
    assert!(res.ok, "subsequent epoch=0 command must not be poisoned: {res:?}");
    assert!(!h.posted.borrow().is_empty());
}

struct RecordingRoiCap {
    checked: Rc<RefCell<Vec<(u32, i32, i32)>>>,
    mutate_point: Rc<RefCell<Option<(i32, i32)>>>,
}

impl crate::backend::Capture for RecordingRoiCap {
    fn displays(&self) -> Vec<DisplayInfo> {
        vec![DisplayInfo {
            id: 1,
            width_pt: 1280.0,
            height_pt: 720.0,
            scale: 1.0,
            origin: [0.0, 0.0],
        }]
    }
    fn display_bounds(&self, display: u32) -> Option<[f64; 4]> {
        (display == 1).then_some([0.0, 0.0, 1280.0, 720.0])
    }
    fn windows(&self) -> Vec<crate::privacy::WindowInfo> {
        vec![]
    }
    fn grab(&mut self, _: u32, _: &crate::privacy::CapturePlan) -> Result<crate::backend::Frame, String> {
        Ok(crate::backend::Frame {
            jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9],
            width: 1280,
            height: 720,
            owner: None,
        })
    }
    fn check_roi_mutated(&mut self, source_seq: u32, x: i32, y: i32, _radius: u32) -> bool {
        self.checked.borrow_mut().push((source_seq, x, y));
        *self.mutate_point.borrow() == Some((x, y))
    }
}

#[test]
fn gate3_covers_all_pointer_verbs_and_drag_drop_target_with_zero_delivery_receipt() {
    let checked = Rc::new(RefCell::new(Vec::new()));
    let mutate_point = Rc::new(RefCell::new(None));
    let (tx, _peer) = mem_pair();
    let (mut b, h) = fakes::backends(None);
    b.capture = Box::new(RecordingRoiCap {
        checked: Rc::clone(&checked),
        mutate_point: Rc::clone(&mutate_point),
    });
    let mut cfg = ClientConfig::new("stardive-windows/0.1");
    cfg.platform = Some("windows".into());
    cfg.mode = Mode::Drive;
    let mut c = Client::new(cfg, tx, b);
    assert!(c.capture_once().unwrap());

    // Every pointer verb delegated to Windows Gate 3 (click, double, scroll, move,
    // and drag start + drop target) must invoke check_roi_mutated and emit a
    // zero-delivery receipt `{"via":"none","posted":"0"}` when vetoed.
    let cases = [
        ("c1", "click 100 200", (100, 200), vec![(1, 100, 200)]),
        ("c2", "double 150 250", (150, 250), vec![(1, 150, 250)]),
        ("c3", "scroll 300 400 0 -120", (300, 400), vec![(1, 300, 400)]),
        ("c4", "move 350 450", (350, 450), vec![(1, 350, 450)]),
        // Drag start (50, 60) is unchanged, drop target (500, 600) mutated -> must veto!
        ("c5", "drag 50 60 500 600", (500, 600), vec![(1, 50, 60), (1, 500, 600)]),
    ];

    for (id, line, bad_pt, expected_checks) in cases {
        checked.borrow_mut().clear();
        *mutate_point.borrow_mut() = Some(bad_pt);
        let cmd = serde_json::from_value::<crate::protocol::WireCommand>(json!({
            "cmd_id": id,
            "line": line,
            "mode": "drive",
            "seq": 1,
            "frame_seq": 1,
            "epoch": 0
        }))
        .unwrap();
        let res = c.execute(&cmd);
        assert!(!res.ok, "{line} should be vetoed by Gate 3");
        assert_eq!(res.error.as_deref(), Some("stale_target"), "{line}");
        assert_eq!(
            res.observed,
            Some(json!({"via": "none", "posted": "0"})),
            "{line} must include zero-delivery proof so fastbrain can replan"
        );
        assert_eq!(*checked.borrow(), expected_checks, "{line} ROI check points");
    }
    assert!(
        h.posted.borrow().is_empty(),
        "zero OS events must be posted on Gate 3 veto"
    );
}

#[test]
fn drive_mode_tracks_agent_busy_only_while_queued_or_holding_input() {
    let (tx, mut peer) = mem_pair();
    let (b, _) = fakes::backends(None);
    let mut cfg = ClientConfig::new("stardive-windows/0.1");
    cfg.platform = Some("windows".into());
    cfg.mode = Mode::Drive;
    let mut c = Client::new(cfg, tx, b);
    assert!(c.capture_once().unwrap());
    assert!(
        !c.final_gate().is_agent_busy(),
        "idle Drive session must not mark agent_busy"
    );

    // Queue a long wait so the session stays busy while queued.
    peer.send_text(
        json!({
            "type": "computer.commands",
            "id": "b1",
            "session": "s1",
            "ts": 0.1,
            "data": {"cmds": [{"cmd_id": "w1", "line": "wait 5000", "mode": "drive", "seq": 1, "frame_seq": 1}]}
        })
        .to_string(),
    )
    .unwrap();
    let _ = c.pump(Duration::ZERO).unwrap();
    assert!(
        c.final_gate().is_agent_busy(),
        "queued Drive command must mark agent_busy"
    );

    // Cancelling via Paused clears queue and drops agent_busy back to false.
    peer.send_text(
        json!({
            "type": "computer.label.updated",
            "id": "b2",
            "session": "s1",
            "ts": 0.2,
            "data": {"label": "Paused"}
        })
        .to_string(),
    )
    .unwrap();
    let _ = c.pump(Duration::ZERO).unwrap();
    assert!(
        !c.final_gate().is_agent_busy(),
        "clearing queue must reset agent_busy to false"
    );
}

#[test]
fn capture_once_preserves_stale_and_unavailable_timestamps_while_idle_confirm_advances() {
    struct TimedMonitorCap {
        reported: Rc<RefCell<crate::backend::FrameCaptureTime>>,
        idle_flags: Rc<RefCell<Vec<bool>>>,
    }
    impl crate::backend::Capture for TimedMonitorCap {
        fn displays(&self) -> Vec<DisplayInfo> {
            vec![DisplayInfo {
                id: 1,
                width_pt: 1920.0,
                height_pt: 1080.0,
                scale: 1.0,
                origin: [0.0, 0.0],
            }]
        }
        fn display_bounds(&self, display: u32) -> Option<[f64; 4]> {
            (display == 1).then_some([0.0, 0.0, 1920.0, 1080.0])
        }
        fn windows(&self) -> Vec<privacy::WindowInfo> {
            vec![]
        }
        fn grab(&mut self, _: u32, _: &privacy::CapturePlan) -> Result<Frame, String> {
            Ok(Frame {
                jpeg: fakes::FIXTURE_JPEG.to_vec(),
                width: 1920,
                height: 1080,
                owner: None,
            })
        }
        fn grab_with_options(
            &mut self,
            _: u32,
            _: &privacy::CapturePlan,
            opts: crate::backend::GrabOptions,
        ) -> Result<(Frame, crate::backend::FrameCaptureTime), String> {
            self.idle_flags.borrow_mut().push(opts.idle_confirm);
            let time = if opts.idle_confirm {
                crate::backend::FrameCaptureTime::Unsupported
            } else {
                *self.reported.borrow()
            };
            Ok((
                Frame {
                    jpeg: fakes::FIXTURE_JPEG.to_vec(),
                    width: 1920,
                    height: 1080,
                    owner: None,
                },
                time,
            ))
        }
    }

    fn drain_last_meta(peer: &mut crate::transport::MemTransport) -> Value {
        let mut last = None;
        while let Some(inc) = peer.recv(Duration::ZERO).unwrap() {
            if let Incoming::Text(t) = inc {
                let v: Value = serde_json::from_str(&t).unwrap();
                if v["type"] == ev::FRAME_META {
                    last = Some(v["data"].clone());
                }
            }
        }
        last.expect("expected frame.meta")
    }

    let (tx, mut peer) = mem_pair();
    let (mut b, _) = fakes::backends(None);
    let started = Instant::now() - Duration::from_secs(2);
    let stale = started + Duration::from_millis(250);
    let reported = Rc::new(RefCell::new(crate::backend::FrameCaptureTime::Known(stale)));
    let idle_flags = Rc::new(RefCell::new(Vec::new()));
    b.capture = Box::new(TimedMonitorCap {
        reported: Rc::clone(&reported),
        idle_flags: Rc::clone(&idle_flags),
    });
    let mut cfg = ClientConfig::new("stardive-windows/0.1");
    cfg.mode = Mode::Drive;
    let mut c = Client::new(cfg, tx, b);
    c.started = started;

    // 1) Normal capture returns stale WGC timestamp without forging grab_started.
    assert!(c.capture_once().unwrap());
    assert_eq!(c.last_frame_captured_at(), Some(stale));
    assert!((drain_last_meta(&mut peer)["captured"].as_f64().unwrap() - 0.25).abs() < 1e-6);

    // 2) Unavailable timestamp produces meta.captured == 0.0 and last_frame_captured_at() == None.
    *reported.borrow_mut() = crate::backend::FrameCaptureTime::Unavailable;
    assert!(c.capture_once().unwrap());
    assert_eq!(c.last_frame_captured_at(), None);
    assert_eq!(drain_last_meta(&mut peer)["captured"].as_f64().unwrap(), 0.0);

    // 3) Explicit idle confirmation advances to grab_started (> stale).
    assert!(c.capture_idle_confirm().unwrap());
    assert!(c.last_frame_captured_at().is_some_and(|at| at > stale));
    assert!(drain_last_meta(&mut peer)["captured"].as_f64().unwrap() >= 1.9);
    assert_eq!(*idle_flags.borrow(), vec![false, false, true]);
}
