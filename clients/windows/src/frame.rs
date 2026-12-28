//! Captured pixels to the frame that is sent, pure: D3D11 readback rows to a
//! packed BGRA image, the full-screen crop, the Private-mode composite (only
//! the target's own window captures on black, nothing else), downscaling,
//! and the 24-bit BGR rows the JPEG encoder takes.

use std::time::{Duration, Instant};

use freefall_client_core::backend::FrameCaptureTime;

/// Packed 8-bit BGRA, `width * 4` bytes per row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bgra {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Baseline long-edge cap for standard screens (1920x1080 stays native;
/// high-DPI logical downscaling never shrinks a capture below this floor).
pub const MAX_EDGE: u32 = 1920;

/// Upper bound on the longer edge for adaptive capture on 2K/4K/ultrawide
/// displays, aligned with the brain's high-resolution tier and well below the
/// 16 MP frame limit.
pub const ADAPTIVE_MAX_EDGE: u32 = 2560;

/// Upper bound on total pixels (~3.69 MP, i.e. 2560x1440) for adaptive capture.
pub const ADAPTIVE_MAX_PIXELS: u64 = 2560 * 1440;

/// Choose an adaptive long-edge cap for a captured image of `width x height`
/// physical pixels on a monitor with effective `dpi` (96 = 100% scaling).
///
/// - Never upscales small screens or private windows.
/// - Preserves 1:1 pixels on 1080p (including 125% DPI) and 2K @ 100%-125% DPI.
/// - Uses logical resolution at >=150% DPI (e.g. exact 2x2 half-size 1920x1080
///   on 4K@200%, 2560x1440 on 4K@150%, 2560x1440 on 5K@200%) without shrinking
///   below [`MAX_EDGE`].
/// - Caps huge 100%-DPI 4K/ultrawide monitors at [`ADAPTIVE_MAX_PIXELS`] and
///   [`ADAPTIVE_MAX_EDGE`].
pub fn adaptive_max_edge(width: u32, height: u32, dpi: u32) -> u32 {
    let long_edge = width.max(height);
    if width == 0 || height == 0 {
        return MAX_EDGE;
    }
    let mut target = long_edge.min(ADAPTIVE_MAX_EDGE);
    let pixels = width as u64 * height as u64;
    if pixels > ADAPTIVE_MAX_PIXELS {
        let scale = (ADAPTIVE_MAX_PIXELS as f64 / pixels as f64).sqrt();
        let area_long = (long_edge as f64 * scale).round().max(1.0) as u32;
        target = target.min(area_long);
    }
    if dpi >= 144 {
        let logical_long = ((long_edge as u64 * 96 + (dpi as u64 / 2)) / dpi as u64).max(1) as u32;
        target = target.min(logical_long.max(MAX_EDGE));
    }
    target.max(1)
}

/// Optional explicit cap from `STARDIVE_MAX_EDGE` (clamped to 320..=4096),
/// falling back to [`adaptive_max_edge`].
pub fn resolve_max_edge(width: u32, height: u32, dpi: u32, env_override: Option<&str>) -> u32 {
    if let Some(raw) = env_override
        && let Ok(edge) = raw.trim().parse::<u32>()
        && (320..=4096).contains(&edge)
    {
        return edge;
    }
    adaptive_max_edge(width, height, dpi)
}

/// Resolve the long-edge cap for an on-demand `frame.inspect` capture:
/// never shrinks below the cruise cap, clamps `requested_max_edge` to the
/// protocol range `1280..=4096`, and [`fit`] ensures physical pixels are
/// never upscaled.
pub fn resolve_inspect_max_edge(
    width: u32,
    height: u32,
    dpi: u32,
    env_override: Option<&str>,
    requested_max_edge: u32,
) -> u32 {
    let cruise = resolve_max_edge(width, height, dpi, env_override);
    cruise.max(requested_max_edge.clamp(1280, 4096))
}

/// Scale down until neither edge is over `max_edge` (box filter, aspect kept).
pub fn fit(src: Bgra, max_edge: u32) -> Bgra {
    let edge = max_edge.max(1);
    if src.height <= src.width.max(edge) || src.width == 0 {
        return downscale(src, edge);
    }
    // Fix the height directly. A narrow crop may already be one pixel wide.
    let width = ((src.width as u64 * edge as u64) / src.height as u64).max(1) as u32;
    resize(src, width, edge)
}

/// Whether a captured frame's content size has pixels to read. Windows
/// Graphics Capture sends 0x0 (or negative) sizes while a window is
/// minimized or being resized; such a frame is skipped.
pub fn has_pixels(width: i32, height: i32) -> bool {
    width > 0 && height > 0
}

const QPC_HNS_PER_SEC: i128 = 10_000_000;

/// Convert a WGC frame's `SystemRelativeTime` (100 ns QPC ticks) into a
/// conservative `Instant` lower bound using a `(now, qpc_now, qpc_freq)`
/// snapshot where `now` was sampled at or before `qpc_now`.
///
/// Returns `None` if any clock reading is non-positive, the frame timestamp is
/// in the future relative to `qpc_now`, or the elapsed age underflows `Instant`.
pub fn wgc_capture_instant(now: Instant, qpc_now: i64, qpc_freq: i64, system_relative_100ns: i64) -> Option<Instant> {
    if qpc_now <= 0 || qpc_freq <= 0 || system_relative_100ns <= 0 {
        return None;
    }
    let freq = qpc_freq as i128;
    let scaled_now = qpc_now as i128 * QPC_HNS_PER_SEC;
    let now_100ns_floor = scaled_now / freq;
    let frame_100ns = system_relative_100ns as i128;
    if frame_100ns > now_100ns_floor {
        return None;
    }
    let now_100ns_ceil = (scaled_now + (freq - 1)) / freq;
    let age_100ns = now_100ns_ceil - frame_100ns;
    let secs = u64::try_from(age_100ns / QPC_HNS_PER_SEC).ok()?;
    let nanos = ((age_100ns % QPC_HNS_PER_SEC) * 100) as u32;
    now.checked_sub(Duration::new(secs, nanos))
}

/// Whether `system_relative_100ns` is a valid positive WGC timestamp ahead of
/// `(qpc_now, qpc_freq)` that may be verified once later in the same grab.
pub fn wgc_is_leading(qpc_now: i64, qpc_freq: i64, system_relative_100ns: i64) -> bool {
    qpc_now > 0
        && qpc_freq > 0
        && system_relative_100ns > 0
        && (system_relative_100ns as i128) > (qpc_now as i128 * QPC_HNS_PER_SEC) / qpc_freq as i128
}

/// Verify a leading WGC timestamp once against a later `(now, qpc_now, qpc_freq)`
/// reading in the same grab, bounded by the first-grab `upper_bound`.
pub fn wgc_recheck_capture_instant(
    upper_bound: Instant,
    now: Instant,
    qpc_now: i64,
    qpc_freq: i64,
    system_relative_100ns: i64,
) -> Option<Instant> {
    if now < upper_bound {
        return None;
    }
    wgc_capture_instant(now, qpc_now, qpc_freq, system_relative_100ns).map(|at| at.min(upper_bound))
}

pub const FIRST_FRAME_POLL: Duration = Duration::from_millis(10);

/// Only a fresh clock sample can resolve a lead. Sleeping itself proves nothing.
pub fn wgc_resolve_lead(
    bound: Instant,
    rel: i64,
    (fetched_at, fetch, freq): (Instant, i64, i64),
    now: Instant,
    (counter, rate): (i64, i64),
    wait: impl FnOnce(Duration) -> Option<(Instant, i64, i64)>,
) -> Option<Instant> {
    if fetch <= 0 || fetched_at < bound || now < fetched_at || counter < fetch || rate != freq {
        return None;
    }
    if !wgc_is_leading(counter, freq, rel) {
        return wgc_recheck_capture_instant(bound, now, counter, freq, rel);
    }
    // Keep the fractional QPC tick until the final round up to nanoseconds.
    let gap = rel as i128 * freq as i128 - counter as i128 * QPC_HNS_PER_SEC;
    let nanos = u128::try_from(gap).ok()?.checked_mul(100)?.div_ceil(freq as u128);
    if nanos > FIRST_FRAME_POLL.as_nanos() {
        return None;
    }
    let (later, ticks, rate) = wait(Duration::from_nanos(nanos as u64))?;
    if later < now || rate != freq {
        return None;
    }
    wgc_recheck_capture_instant(bound, later, ticks, freq, rel)
}

/// Action to take on a fresh full-monitor GPU tile evaluation in `try_poll_fresh_gpu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuMonitorCacheAction {
    /// Read back the texture into `self.last` and set `self.dirty = next_dirty`.
    Readback { next_dirty: bool },
    /// Skip the 8.3 MiB readback; advance `cached.captured_at` only when `advance_timestamp` is true.
    ReuseCached { advance_timestamp: bool },
}

/// Decide whether a GPU-evaluated WGC monitor frame must be read back into the
/// CPU cache or can safely reuse `self.last`.
///
/// When `dirty` is true (`self.last` holds an uncommitted changed frame B that
/// differs from the committed GPU baseline A), a subsequent frame matching A
/// (`!changed`) must still be read back to replace stale pixels B and clear
/// `dirty`; otherwise B's pixels would be stamped with A's newer timestamp.
/// On a clean static cache, only bit-exact frames (`max_delta == 0`) may
/// advance `cached.captured_at` without a readback.
pub fn gpu_monitor_cache_action(changed: bool, has_last: bool, dirty: bool, max_delta: u8) -> GpuMonitorCacheAction {
    if changed || !has_last || dirty {
        GpuMonitorCacheAction::Readback { next_dirty: changed }
    } else {
        GpuMonitorCacheAction::ReuseCached {
            advance_timestamp: max_delta == 0,
        }
    }
}

/// Resolve the full-screen monitor capture timestamp.
/// Normally returns the WGC frame's real capture instant (`Known` or `Unavailable`)
/// so a cached pre-action frame never masquerades as captured at `grab_started`.
/// Only an explicit post-action idle confirmation with zero new OS frames
/// (`idle_confirm && !received_fresh`) reports `Unsupported` so the caller may
/// stamp `grab_started` as the verified static-screen instant.
pub fn monitor_capture_time(
    captured_at: Option<Instant>,
    received_fresh: bool,
    idle_confirm: bool,
) -> FrameCaptureTime {
    if idle_confirm && !received_fresh {
        return FrameCaptureTime::Unsupported;
    }
    captured_at.map_or(FrameCaptureTime::Unavailable, FrameCaptureTime::Known)
}

/// Resolve the single-window capture timestamp for a private grab.
/// Non-single-window plans report `Unsupported`; a single-window plan needs
/// exactly one captured window with a known timestamp, otherwise `Unavailable`.
pub fn single_window_capture_time(
    plan_windows: Option<u32>,
    captured: impl IntoIterator<Item = Option<Instant>>,
) -> FrameCaptureTime {
    if plan_windows != Some(1) {
        return FrameCaptureTime::Unsupported;
    }
    let mut iter = captured.into_iter();
    match (iter.next(), iter.next()) {
        (Some(Some(at)), None) => FrameCaptureTime::Known(at),
        _ => FrameCaptureTime::Unavailable,
    }
}

impl Bgra {
    pub fn black(width: u32, height: u32) -> Bgra {
        let mut data = vec![0u8; width as usize * height as usize * 4];
        for px in data.chunks_exact_mut(4) {
            px[3] = 255;
        }
        Bgra { width, height, data }
    }

    /// Rows of a mapped staging texture (`row_pitch` bytes apart, padded).
    pub fn from_rows(width: u32, height: u32, row_pitch: usize, src: &[u8]) -> Result<Bgra, String> {
        let row = width as usize * 4;
        if row_pitch < row || src.len() < row_pitch * (height as usize).saturating_sub(1) + row {
            return Err("capture: short texture readback".into());
        }
        let mut data = Vec::with_capacity(row * height as usize);
        for y in 0..height as usize {
            data.extend_from_slice(&src[y * row_pitch..y * row_pitch + row]);
        }
        Ok(Bgra { width, height, data })
    }

    fn px(&self, x: u32, y: u32) -> &[u8] {
        let i = (y as usize * self.width as usize + x as usize) * 4;
        &self.data[i..i + 4]
    }
}

fn clamp_rect(r: [f64; 4], w: u32, h: u32) -> Option<[u32; 4]> {
    let x0 = r[0].floor().max(0.0) as i64;
    let y0 = r[1].floor().max(0.0) as i64;
    let x1 = ((r[0] + r[2]).ceil() as i64).min(w as i64);
    let y1 = ((r[1] + r[3]).ceil() as i64).min(h as i64);
    (x1 > x0 && y1 > y0).then_some([x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32])
}

/// On-screen top-level window in global desktop pixels (front-to-back Z-order),
/// mirroring macOS `ScreenCapturer.VisibleWindow` for Funnel L1/L2 ROI framing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleWindow {
    pub pid: u32,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

fn bias_roi_axis(lo: &mut f64, hi: &mut f64, win_lo: f64, win_hi: f64, limit: f64) {
    let roi_len = *hi - *lo;
    let win_len = win_hi - win_lo;
    if win_len <= roi_len {
        let pad = ((roi_len - win_len) / 2.0).floor().min(12.0);
        let target_lo = (win_lo - pad).max(0.0);
        let target_hi = (win_hi + pad).min(limit);
        if *lo > target_lo {
            *lo = target_lo;
            *hi = *lo + roi_len;
        } else if *hi < target_hi {
            *hi = target_hi;
            *lo = *hi - roi_len;
        }
    } else if *lo < win_lo {
        *lo = win_lo;
        *hi = *lo + roi_len;
    } else if *hi > win_hi {
        *hi = win_hi;
        *lo = *hi - roi_len;
    }
    if *lo < 0.0 {
        *hi -= *lo;
        *lo = 0.0;
    }
    if *hi > limit {
        *lo -= *hi - limit;
        *hi = limit;
    }
    *lo = lo.floor().max(0.0);
    *hi = hi.ceil().max(*lo + 1.0).min(limit);
}

/// Resolve a `0..1000` normalized `[x, y, w, h]` sub-region inside `surface_region`
/// (`[x, y, w, h]` in global desktop pixels) into pixel-aligned `[x0, y0, cw, ch]`
/// bounds of a `(full_w, full_h)` native capture buffer and the authoritative
/// normalized `crop_region` (`0.0..=1000.0`).
///
/// Aligned 1:1 with macOS `ScreenCapturer.resolveROIPixelBounds`:
/// - For Funnel L0 -> L1 window-discovery requests (`req_w >= 45% && req_h >= 45%`),
///   resolves the topmost visible on-screen window in Z-order containing the focus
///   center (with 48-DIP edge-miss rescue onto a foreground compact window or
///   desktop near-miss). Non-fullscreen windows (`< 72%` area) are framed
///   deterministically around the complete window locked to the shared display's
///   aspect ratio with a 620-tile (`620 * 1024 px`) 1:1 floor, preventing portrait
///   distortion in DashScope realtime video streams and guaranteeing identical
///   coordinate mappings across consecutive steps. Maximized windows keep the
///   ~50% regional crop biased inside window bounds.
/// - For Funnel L1 -> L2 deep sub-region requests (`< 45%` on either axis), never
///   re-expands back out to the full window; preserves requested sub-region size
///   while trimming off-window waste.
pub fn resolve_roi_pixel_bounds(
    full_w: u32,
    full_h: u32,
    surface_region: [f64; 4],
    dpi: u32,
    norm_region: [u32; 4],
    visible_windows: &[VisibleWindow],
    preferred_pid: Option<u32>,
) -> Result<([u32; 4], [f64; 4]), String> {
    if full_w == 0 || full_h == 0 || surface_region[2] <= 0.0 || surface_region[3] <= 0.0 {
        return Err("capture: empty source frame for ROI crop".into());
    }
    let [rx, ry, rw, rh] = norm_region;
    if rx >= 1000 || ry >= 1000 || rw == 0 || rh == 0 || rw > 1000 || rh > 1000 {
        return Err("capture: invalid normalized ROI region".into());
    }
    let sw = full_w as f64;
    let sh = full_h as f64;
    let nx1 = rx as f64;
    let ny1 = ry as f64;
    let nx2 = (rx.saturating_add(rw)).min(1000) as f64;
    let ny2 = (ry.saturating_add(rh)).min(1000) as f64;
    if nx2 <= nx1 || ny2 <= ny1 {
        return Err("capture: empty normalized ROI region".into());
    }

    let mut px1 = ((nx1 / 1000.0) * sw).floor();
    let mut py1 = ((ny1 / 1000.0) * sh).floor();
    let mut px2 = ((nx2 / 1000.0) * sw).ceil();
    let mut py2 = ((ny2 / 1000.0) * sh).ceil();

    let min_w = sw.min(32.0);
    let min_h = sh.min(32.0);
    if px2 - px1 < min_w {
        let cx = (px1 + px2) / 2.0;
        px1 = (cx - min_w / 2.0).floor();
        px2 = px1 + min_w;
    }
    if py2 - py1 < min_h {
        let cy = (py1 + py2) / 2.0;
        py1 = (cy - min_h / 2.0).floor();
        py2 = py1 + min_h;
    }
    if px1 < 0.0 {
        px2 -= px1;
        px1 = 0.0;
    }
    if py1 < 0.0 {
        py2 -= py1;
        py1 = 0.0;
    }
    if px2 > sw {
        px1 -= px2 - sw;
        px2 = sw;
    }
    if py2 > sh {
        py1 -= py2 - sh;
        py2 = sh;
    }
    px1 = px1.max(0.0);
    py1 = py1.max(0.0);
    px2 = px2.max(px1 + 1.0).min(sw);
    py2 = py2.max(py1 + 1.0).min(sh);

    if !visible_windows.is_empty() {
        let center_x = (px1 + px2) / 2.0;
        let center_y = (py1 + py2) / 2.0;
        let req_w = px2 - px1;
        let req_h = py2 - py1;
        let scale_x = sw / surface_region[2];
        let scale_y = sh / surface_region[3];
        let dpi_scale = (dpi.max(96) as f64) / 96.0;
        let total_area = (sw * sh).max(1.0);

        #[derive(Clone, Copy)]
        struct ClippedWin {
            pid: u32,
            x1: f64,
            y1: f64,
            x2: f64,
            y2: f64,
            area_frac: f64,
        }
        impl ClippedWin {
            fn w(self) -> f64 {
                self.x2 - self.x1
            }
            fn h(self) -> f64 {
                self.y2 - self.y1
            }
        }

        let clipped: Vec<ClippedWin> = visible_windows
            .iter()
            .filter_map(|win| {
                if win.w <= 0.0 || win.h <= 0.0 || ![win.x, win.y, win.w, win.h].into_iter().all(f64::is_finite) {
                    return None;
                }
                let wx1 = ((win.x - surface_region[0]) * scale_x).floor().max(0.0);
                let wy1 = ((win.y - surface_region[1]) * scale_y).floor().max(0.0);
                let wx2 = ((win.x + win.w - surface_region[0]) * scale_x).ceil().min(sw);
                let wy2 = ((win.y + win.h - surface_region[1]) * scale_y).ceil().min(sh);
                if wx2 - wx1 < 32.0 || wy2 - wy1 < 32.0 {
                    return None;
                }
                Some(ClippedWin {
                    pid: win.pid,
                    x1: wx1,
                    y1: wy1,
                    x2: wx2,
                    y2: wy2,
                    area_frac: ((wx2 - wx1) * (wy2 - wy1)) / total_area,
                })
            })
            .collect();

        let is_non_fullscreen = |w: ClippedWin| w.area_frac < 0.72 && !(w.w() >= sw * 0.88 && w.h() >= sh * 0.85);
        let distance_dip = |x: f64, y: f64, w: ClippedWin| -> f64 {
            let dx = (w.x1 - x).max(x - w.x2).max(0.0) / (scale_x * dpi_scale).max(1e-6);
            let dy = (w.y1 - y).max(y - w.y2).max(0.0) / (scale_y * dpi_scale).max(1e-6);
            dx.hypot(dy)
        };

        let is_window_snap_request = req_w >= sw * 0.45 && req_h >= sh * 0.45;
        if is_window_snap_request {
            let direct_idx = clipped
                .iter()
                .position(|w| center_x >= w.x1 && center_x <= w.x2 && center_y >= w.y1 && center_y <= w.y2);
            let mut chosen = direct_idx.map(|i| clipped[i]);
            let edge_clamped = px1 <= 0.0 || px2 >= sw || py1 <= 0.0 || py2 >= sh;

            if let Some(idx) = direct_idx {
                if !is_non_fullscreen(clipped[idx])
                    && let Some(pref) = preferred_pid
                    && pref > 0
                {
                    let fg_compact = |w: &&ClippedWin| w.pid == pref && w.area_frac < 0.50;
                    if let Some(&near) = clipped[..idx]
                        .iter()
                        .filter(fg_compact)
                        .find(|w| distance_dip(center_x, center_y, **w) <= 48.0)
                    {
                        chosen = Some(near);
                    } else if edge_clamped
                        && let Some(&inside) = clipped[..idx].iter().filter(fg_compact).find(|w| {
                            let wcx = (w.x1 + w.x2) / 2.0;
                            let wcy = (w.y1 + w.y2) / 2.0;
                            wcx >= px1 && wcx <= px2 && wcy >= py1 && wcy <= py2
                        })
                    {
                        chosen = Some(inside);
                    }
                }
            } else if let Some(&near) = clipped
                .iter()
                .filter(|w| is_non_fullscreen(**w) && distance_dip(center_x, center_y, **w) <= 48.0)
                .min_by(|a, b| distance_dip(center_x, center_y, **a).total_cmp(&distance_dip(center_x, center_y, **b)))
            {
                chosen = Some(near);
            }

            if let Some(win) = chosen {
                if is_non_fullscreen(win) {
                    let pad_px = (8.0 * dpi_scale).round().clamp(12.0, 24.0);
                    let win_pad_x1 = (win.x1 - pad_px).floor().max(0.0);
                    let win_pad_y1 = (win.y1 - pad_px).floor().max(0.0);
                    let win_pad_x2 = (win.x2 + pad_px).ceil().min(sw);
                    let win_pad_y2 = (win.y2 + pad_px).ceil().min(sh);
                    let padded_w = (win_pad_x2 - win_pad_x1).max(32.0);
                    let padded_h = (win_pad_y2 - win_pad_y1).max(32.0);

                    // Preserve the shared display's aspect ratio with a 620-tile 1:1 minimum
                    // floor so Realtime video streams locked to the initial landscape cruise
                    // grid never center-crop, pillarbox, or stretch portrait windows.
                    let screen_ar = sw / sh.max(1.0);
                    let min_native_pixels = 620.0 * 1024.0;
                    let floor_w = sw.min((min_native_pixels * screen_ar).sqrt().ceil());
                    let floor_h = sh.min((min_native_pixels / screen_ar.max(0.1)).sqrt().ceil());
                    let target_w = sw.min(floor_w.max(padded_w.max((padded_h * screen_ar).ceil())));
                    let target_h = sh.min(floor_h.max(padded_h.max((padded_w / screen_ar.max(0.1)).ceil())));
                    let wcx = (win_pad_x1 + win_pad_x2) / 2.0;
                    let wcy = (win_pad_y1 + win_pad_y2) / 2.0;
                    let mut fx1 = (wcx - target_w / 2.0).floor();
                    let mut fx2 = fx1 + target_w;
                    if fx1 < 0.0 {
                        fx2 -= fx1;
                        fx1 = 0.0;
                    }
                    if fx2 > sw {
                        fx1 -= fx2 - sw;
                        fx2 = sw;
                    }
                    let mut fy1 = (wcy - target_h / 2.0).floor();
                    let mut fy2 = fy1 + target_h;
                    if fy1 < 0.0 {
                        fy2 -= fy1;
                        fy1 = 0.0;
                    }
                    if fy2 > sh {
                        fy1 -= fy2 - sh;
                        fy2 = sh;
                    }

                    px1 = fx1.floor().max(0.0);
                    py1 = fy1.floor().max(0.0);
                    px2 = fx2.ceil().max(px1 + 1.0).min(sw);
                    py2 = fy2.ceil().max(py1 + 1.0).min(sh);
                } else {
                    bias_roi_axis(&mut px1, &mut px2, win.x1, win.x2, sw);
                    bias_roi_axis(&mut py1, &mut py2, win.y1, win.y2, sh);
                }
            }
        } else if let Some(&win) = clipped
            .iter()
            .find(|w| center_x >= w.x1 && center_x <= w.x2 && center_y >= w.y1 && center_y <= w.y2)
        {
            // Funnel L1 -> L2 deep sub-region: never re-expand to full window; only trim waste.
            bias_roi_axis(&mut px1, &mut px2, win.x1, win.x2, sw);
            bias_roi_axis(&mut py1, &mut py2, win.y1, win.y2, sh);
        }
    }

    let x0 = px1.max(0.0) as u32;
    let y0 = py1.max(0.0) as u32;
    let x1 = (px2.min(sw) as u32).max(x0.saturating_add(1)).min(full_w);
    let y1 = (py2.min(sh) as u32).max(y0.saturating_add(1)).min(full_h);
    let cw = x1 - x0;
    let ch = y1 - y0;
    let crop_region = [
        (x0 as f64 / sw) * 1000.0,
        (y0 as f64 / sh) * 1000.0,
        (cw as f64 / sw) * 1000.0,
        (ch as f64 / sh) * 1000.0,
    ];
    Ok(([x0, y0, cw, ch], crop_region))
}

/// Crop a `0..1000` normalized `[x, y, w, h]` sub-region directly from a native
/// physical-pixel [`Bgra`] frame with Z-order Funnel L1/L2 window awareness.
pub fn crop_roi_with_windows(
    src: &Bgra,
    surface_region: [f64; 4],
    dpi: u32,
    norm_region: [u32; 4],
    visible_windows: &[VisibleWindow],
    preferred_pid: Option<u32>,
) -> Result<(Bgra, [f64; 4]), String> {
    let ([x0, y0, cw, ch], crop_region) = resolve_roi_pixel_bounds(
        src.width,
        src.height,
        surface_region,
        dpi,
        norm_region,
        visible_windows,
        preferred_pid,
    )?;
    let mut data = Vec::with_capacity(cw as usize * ch as usize * 4);
    for row in y0..y0 + ch {
        let start = (row as usize * src.width as usize + x0 as usize) * 4;
        data.extend_from_slice(&src.data[start..start + cw as usize * 4]);
    }
    Ok((
        Bgra {
            width: cw,
            height: ch,
            data,
        },
        crop_region,
    ))
}

/// Crop a `0..1000` normalized `[x, y, w, h]` sub-region directly from a native
/// physical-pixel [`Bgra`] frame without widening beyond `src`.
///
/// Returns `(cropped_bgra, crop_region_norm)` where `crop_region_norm` is the
/// exact clamped & pixel-aligned `[x, y, w, h]` in `0.0..=1000.0` coordinates.
pub fn crop_roi_norm(src: &Bgra, norm_region: [u32; 4]) -> Result<(Bgra, [f64; 4]), String> {
    crop_roi_with_windows(
        src,
        [0.0, 0.0, src.width as f64, src.height as f64],
        96,
        norm_region,
        &[],
        None,
    )
}

/// The part of `src` (whose top-left pixel is at global `origin`) inside
/// `region` (global pixels).
pub fn crop(src: &Bgra, origin: [f64; 2], region: [f64; 4]) -> Result<Bgra, String> {
    let local = [region[0] - origin[0], region[1] - origin[1], region[2], region[3]];
    let [x, y, w, h] = clamp_rect(local, src.width, src.height).ok_or("capture: region outside the display")?;
    let mut data = Vec::with_capacity(w as usize * h as usize * 4);
    for row in y..y + h {
        let start = (row as usize * src.width as usize + x as usize) * 4;
        data.extend_from_slice(&src.data[start..start + w as usize * 4]);
    }
    Ok(Bgra {
        width: w,
        height: h,
        data,
    })
}

/// One captured window of the target: its pixels and where they sit
/// (global pixels, top-left), and the parts of it the plan keeps.
pub struct Layer<'a> {
    pub image: &'a Bgra,
    pub origin: [f64; 2],
    pub keep: [f64; 4],
}

/// Private mode: a black frame of `region`, with each layer's own pixels
/// painted inside its `keep` rect, bottom layer first. Pixels from anything
/// but these per-window captures never enter it.
pub fn composite(region: [f64; 4], layers: &[Layer]) -> Bgra {
    let w = region[2].round().max(1.0) as u32;
    let h = region[3].round().max(1.0) as u32;
    let mut out = Bgra::black(w, h);
    for l in layers {
        let local = [l.keep[0] - region[0], l.keep[1] - region[1], l.keep[2], l.keep[3]];
        let Some([x, y, kw, kh]) = clamp_rect(local, w, h) else {
            continue;
        };
        // Find contiguous source columns, then reuse each span across rows.
        let src_x = |ox: u32| region[0] + ox as f64 - l.origin[0];
        let mut ox = x;
        while ox < x + kw {
            let gx = src_x(ox);
            if !(0.0..l.image.width as f64).contains(&gx) {
                ox += 1;
                continue;
            }
            let sx = gx as u32;
            // Usually one run. With fractional origins the global-to-window
            // calculation can repeat or skip a column at a rounding boundary.
            let limit = (x + kw - ox).min(l.image.width - sx);
            let len = (1..limit).find(|&i| src_x(ox + i) as u32 != sx + i).unwrap_or(limit);
            let bytes = len as usize * 4;
            for oy in y..y + kh {
                let gy = region[1] + oy as f64 - l.origin[1];
                if !(0.0..l.image.height as f64).contains(&gy) {
                    continue;
                }
                let s = (gy as usize * l.image.width as usize + sx as usize) * 4;
                let d = (oy as usize * w as usize + ox as usize) * 4;
                let src = &l.image.data[s..s + bytes];
                let dst = &mut out.data[d..d + bytes];
                for (to, from) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                    to[..3].copy_from_slice(&from[..3]); // keep the frame opaque
                }
            }
            ox += len;
        }
    }
    out
}

// At 3840x2160 or 2160x3840 the default cap gives exact 2x2 boxes. Add all four
// samples before dividing so the box filter rounds only once.
fn half_size(src: &Bgra, width: u32, height: u32) -> Bgra {
    let mut data = vec![0u8; width as usize * height as usize * 4];
    let stride = src.width as usize * 4;
    for (y, row) in data.chunks_exact_mut(width as usize * 4).enumerate() {
        let start = 2 * y * stride;
        let (top, bottom) = src.data[start..start + 2 * stride].split_at(stride);
        let boxes = top.chunks_exact(8).zip(bottom.chunks_exact(8));
        for ((a, b), pixel) in boxes.zip(row.chunks_exact_mut(4)) {
            for c in 0..4 {
                let sum = a[c] as u16 + a[c + 4] as u16 + b[c] as u16 + b[c + 4] as u16;
                pixel[c] = (sum / 4) as u8;
            }
        }
    }
    Bgra { width, height, data }
}

/// Scale down to at most `max_width` wide (box filter), keeping the aspect.
pub fn downscale(src: Bgra, max_width: u32) -> Bgra {
    if src.width <= max_width {
        return src;
    }
    let w = max_width;
    let h = ((src.height as u64 * w as u64) / src.width as u64).max(1) as u32;
    resize(src, w, h)
}

// Round shared box edges to the nearest pixel boundary, keeping exact
// ties on the lower side. Flooring both edges can exclude the pixel at
// the box centre, where Mapping::to_global puts a click. For example,
// shrinking 4 pixels to 3 should sample [0], [1, 2], [3].
fn box_edge(i: u32, source: u32, target: u32) -> u64 {
    (i as u64 * source as u64 + (target as u64 - 1) / 2) / target as u64
}

fn resize(src: Bgra, w: u32, h: u32) -> Bgra {
    if src.width as u64 == 2 * w as u64 && src.height as u64 == 2 * h as u64 {
        return half_size(&src, w, h);
    }
    let mut data = vec![0u8; w as usize * h as usize * 4];
    for y in 0..h {
        let y0 = box_edge(y, src.height, h);
        let y1 = box_edge(y + 1, src.height, h);
        for x in 0..w {
            let x0 = box_edge(x, src.width, w);
            let x1 = box_edge(x + 1, src.width, w);
            let mut acc = [0u64; 4];
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let p = src.px(sx as u32, sy as u32);
                    for c in 0..4 {
                        acc[c] += p[c] as u64;
                    }
                }
            }
            let n = (y1 - y0) * (x1 - x0);
            let i = (y as usize * w as usize + x as usize) * 4;
            for c in 0..4 {
                data[i + c] = (acc[c] / n) as u8;
            }
        }
    }
    Bgra {
        width: w,
        height: h,
        data,
    }
}

/// 24-bit BGR rows (GUID_WICPixelFormat24bppBGR), each padded to 4 bytes.
/// Returns the stride and the buffer.
pub fn to_bgr24(src: &Bgra) -> (u32, Vec<u8>) {
    let stride = (src.width as usize * 3).div_ceil(4) * 4;
    let mut out = vec![0u8; stride * src.height as usize];
    for y in 0..src.height as usize {
        for x in 0..src.width as usize {
            let s = (y * src.width as usize + x) * 4;
            let d = y * stride + x * 3;
            out[d..d + 3].copy_from_slice(&src.data[s..s + 3]);
        }
    }
    (stride as u32, out)
}

/// Why Windows.Graphics.Capture cannot start, or None when it can (public
/// #1266, from public #1013). `session`: this process's Windows session id;
/// `supported`: what `GraphicsCaptureSession::IsSupported` returned. The
/// check's own error is kept: it used to read as "not supported", which on
/// Windows 11 sent people looking at their Windows version. Session 0 (an
/// SSH or service logon) has no desktop to capture.
pub fn capture_unavailable(session: Option<u32>, supported: Result<bool, String>) -> Option<String> {
    if session == Some(0) {
        return Some(
            "capture: this process runs in Windows session 0 (an SSH or service logon), which has no desktop \
             to capture. Run stardive-windows from a signed-in desktop session, or use --fake"
                .into(),
        );
    }
    match supported {
        Ok(true) => None,
        Ok(false) => Some(
            "capture: Windows says screen capture (Windows.Graphics.Capture) is not available in this session. \
             It needs Windows 10 1903 or later and a desktop with a display driver: a remote, virtual or \
             locked-down session (no GPU or Basic Display Adapter only, capture blocked by policy) can turn it \
             off. Run stardive-windows from the signed-in desktop of this PC, or use --fake to check the rest"
                .into(),
        ),
        Err(e) => Some(format!(
            "capture: the Windows.Graphics.Capture check failed: {e}. Run stardive-windows from the signed-in \
             desktop of this PC, and include this line if you report it"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_in_session_zero_names_the_session_not_the_windows_version() {
        let why = capture_unavailable(Some(0), Err("the specified service is not installed".into())).unwrap();
        assert!(why.contains("session 0"), "{why}");
        assert!(!why.contains("1903"), "{why}");
    }

    #[test]
    fn capture_reports_the_real_error_and_what_to_try() {
        assert_eq!(capture_unavailable(Some(7), Ok(true)), None);
        assert_eq!(capture_unavailable(None, Ok(true)), None);
        let off = capture_unavailable(Some(7), Ok(false)).unwrap();
        assert!(
            off.contains("not available in this session") && off.contains("--fake"),
            "{off}"
        );
        let why = capture_unavailable(Some(7), Err("Class not registered (0x80040154)".into())).unwrap();
        assert!(
            why.contains("0x80040154") && why.contains("check failed") && !why.contains("1903"),
            "{why}"
        );
        // A session id that cannot be read does not count as session 0.
        assert!(capture_unavailable(None, Ok(false)).unwrap().contains("not available"));
    }

    #[test]
    fn empty_capture_frames_have_no_pixels() {
        assert!(!has_pixels(0, 720));
        assert!(!has_pixels(1280, 0));
        assert!(!has_pixels(-1, -1));
        assert!(has_pixels(1280, 720));
    }

    #[test]
    fn fit_caps_the_height_of_portrait_frames() {
        // Capping only the width left the longer edge over the limit.
        for ((w, h), want) in [
            ((2160, 3840), (1080, 1920)), // was 1920x3413
            ((1600, 2560), (1200, 1920)), // was sent as it is
            ((1920, 2880), (1280, 1920)), // was sent as it is
            ((1, 2160), (1, 1920)),       // width cannot shrink any further
            ((2, 4096), (1, 1920)),
            ((1001, 3000), (640, 1920)), // round only the short edge
        ] {
            let out = fit(Bgra::black(w, h), MAX_EDGE);
            assert_eq!((out.width, out.height), want, "{w}x{h}");
        }
        // Landscape frames keep the size the width cap gave them.
        for ((w, h), want) in [
            ((3840, 2160), (1920, 1080)),
            ((3440, 1440), (1920, 803)),
            ((1920, 1080), (1920, 1080)),
            ((1080, 1920), (1080, 1920)),
        ] {
            let out = fit(Bgra::black(w, h), MAX_EDGE);
            assert_eq!((out.width, out.height), want, "{w}x{h}");
        }
    }

    #[test]
    fn fit_averages_rows_even_when_the_width_cannot_shrink() {
        let mut strip = Bgra::black(1, 4);
        for (i, px) in strip.data.chunks_exact_mut(4).enumerate() {
            px[0] = 20 * i as u8;
        }
        let out = fit(strip, 2);
        assert_eq!((out.width, out.height), (1, 2));
        assert_eq!(out.data, [10, 0, 0, 255, 50, 0, 0, 255]);
    }

    #[test]
    fn fit_keeps_both_edges_within_the_cap_and_the_aspect() {
        for w in 1..=40 {
            for h in 1..=40 {
                let src = Bgra::black(w, h);
                let out = fit(src.clone(), 16);
                let got = format!("{w}x{h} -> {}x{}", out.width, out.height);
                if w.max(h) <= 16 {
                    assert_eq!(out, src, "{got}");
                    continue;
                }
                if h <= w {
                    assert_eq!(out, downscale(src, 16), "{got}");
                }
                assert_eq!(out.width.max(out.height), 16, "{got}");
                assert!(out.width.min(out.height) >= 1, "{got}");
                let skew = (out.width * h).abs_diff(out.height * w);
                assert!(skew <= w.max(h), "{got}");
            }
        }
    }

    /// Frame pixel -> global point, the way the session maps a click on
    /// the frame it sent (`Mapping` in the core).
    fn click(region: [f64; 4], out: &Bgra, px: i64, py: i64) -> (f64, f64) {
        freefall_client_core::plan::Mapping {
            region,
            frame: [out.width, out.height],
        }
        .to_global(px, py)
        .unwrap()
    }

    #[test]
    fn fitted_pixels_include_the_desktop_pixel_a_click_reaches() {
        // A one-pixel mark on a QHD display, in both orientations. At 4:3
        // the centre of output pixel 1000 lands exactly on source pixel 1334.
        for (w, h, x, y) in [(2560, 1, 1000, 0), (1, 2560, 0, 1000)] {
            let mut src = Bgra::black(w, h);
            let region = [-2560.0, -1440.0, w as f64, h as f64];
            let (gx, gy) = click(region, &fit(src.clone(), MAX_EDGE), x, y);
            let sx = (gx.floor() - region[0]) as u32;
            let sy = (gy.floor() - region[1]) as u32;
            src.data[((sy * w + sx) * 4) as usize] = 240;
            let out = fit(src, MAX_EDGE);
            assert_eq!(out.px(x as u32, y as u32)[0], 120, "{w}x{h}");
        }
    }

    #[test]
    fn clicks_on_a_fitted_portrait_frame_land_on_both_axes() {
        // A 2160x3840 portrait monitor to the right of a 1920-wide one.
        let region = [1920.0, 0.0, 2160.0, 3840.0];
        let old = downscale(Bgra::black(2160, 3840), MAX_EDGE);
        assert_eq!((old.width, old.height), (1920, 3413));
        let out = fit(Bgra::black(2160, 3840), MAX_EDGE);
        assert_eq!((out.width, out.height), (1080, 1920));
        // Each frame pixel covers 2x2 screen pixels; its centre is +1.
        assert_eq!(click(region, &out, 0, 0), (1921.0, 1.0));
        assert_eq!(click(region, &out, 540, 960), (1920.0 + 1081.0, 1921.0));
        assert_eq!(click(region, &out, 1079, 1919), (1920.0 + 2159.0, 3839.0));
        // The bottom row of the frame reaches the bottom of the monitor,
        // and a point past the frame is refused rather than clamped.
        let map = freefall_client_core::plan::Mapping {
            region,
            frame: [out.width, out.height],
        };
        assert!(map.to_global(0, 1920).is_err());
        assert!(map.to_global(1080, 0).is_err());
        // A narrow crop that does not divide evenly keeps each axis on
        // its own scale: the last pixel still lands inside the region.
        let region = [0.0, 0.0, 1001.0, 3000.0];
        let out = fit(Bgra::black(1001, 3000), MAX_EDGE);
        assert_eq!((out.width, out.height), (640, 1920));
        let (x, y) = click(region, &out, 639, 1919);
        assert!((998.0..1001.0).contains(&x) && (2997.0..3000.0).contains(&y), "{x},{y}");
    }

    #[test]
    fn clicks_on_a_landscape_frame_map_as_before() {
        // Landscape frames are fitted exactly as the width-only cap did.
        let region = [0.0, 0.0, 3840.0, 2160.0];
        let out = fit(Bgra::black(3840, 2160), MAX_EDGE);
        assert_eq!(out, downscale(Bgra::black(3840, 2160), MAX_EDGE));
        assert_eq!((out.width, out.height), (1920, 1080));
        assert_eq!(click(region, &out, 0, 0), (1.0, 1.0));
        assert_eq!(click(region, &out, 960, 540), (1921.0, 1081.0));
        assert_eq!(click(region, &out, 1919, 1079), (3839.0, 2159.0));
        // A 1920x1080 screen is sent as it is: one frame pixel per point.
        let region = [-1920.0, 0.0, 1920.0, 1080.0];
        let out = fit(Bgra::black(1920, 1080), MAX_EDGE);
        assert_eq!((out.width, out.height), (1920, 1080));
        assert_eq!(click(region, &out, 100, 200), (-1820.0 + 0.5, 200.5));
    }

    fn solid(w: u32, h: u32, bgr: [u8; 3]) -> Bgra {
        let mut b = Bgra::black(w, h);
        for px in b.data.chunks_exact_mut(4) {
            px[..3].copy_from_slice(&bgr);
        }
        b
    }

    #[test]
    fn readback_strips_row_padding() {
        let mut rows = vec![0u8; 2 * 16];
        rows[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        rows[16..24].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
        let b = Bgra::from_rows(2, 2, 16, &rows).unwrap();
        assert_eq!(b.data, (1..=16).collect::<Vec<u8>>());
        assert!(Bgra::from_rows(2, 2, 4, &rows).is_err());
        assert!(Bgra::from_rows(2, 3, 16, &rows).is_err());
    }

    #[test]
    fn crop_takes_the_region_from_a_display_with_an_origin() {
        let mut d = solid(4, 2, [0, 0, 0]);
        let (x, y, width) = (3, 1, 4);
        d.data[(y * width + x) * 4] = 77; // pixel (3, 1)
        let c = crop(&d, [-4.0, 0.0], [-1.0, 1.0, 1.0, 1.0]).unwrap();
        assert_eq!((c.width, c.height, c.data[0]), (1, 1, 77));
        assert!(crop(&d, [0.0, 0.0], [10.0, 10.0, 5.0, 5.0]).is_err());
    }

    #[test]
    fn composite_holds_only_the_target_windows_on_black() {
        let red = solid(4, 4, [0, 0, 255]);
        let blue = solid(4, 4, [255, 0, 0]);
        // Region 10x6 at (100, 100). Red window at (101, 101), blue at (104, 102) on top of it.
        let layers = [
            Layer {
                image: &red,
                origin: [101.0, 101.0],
                keep: [101.0, 101.0, 4.0, 4.0],
            },
            Layer {
                image: &blue,
                origin: [104.0, 102.0],
                keep: [104.0, 102.0, 4.0, 4.0],
            },
        ];
        let out = composite([100.0, 100.0, 10.0, 6.0], &layers);
        let at = |x: usize, y: usize| out.data[(y * 10 + x) * 4..(y * 10 + x) * 4 + 3].to_vec();
        assert_eq!((out.width, out.height), (10, 6));
        assert_eq!(at(0, 0), vec![0, 0, 0], "padding is black");
        assert_eq!(at(1, 1), vec![0, 0, 255]);
        assert_eq!(at(4, 2), vec![255, 0, 0], "upper window wins");
        assert_eq!(at(9, 0), vec![0, 0, 0]);
        // A keep rect larger than the capture: the uncaptured part stays black.
        let small = solid(1, 1, [9, 9, 9]);
        let out = composite(
            [0.0, 0.0, 3.0, 1.0],
            &[Layer {
                image: &small,
                origin: [0.0, 0.0],
                keep: [0.0, 0.0, 3.0, 1.0],
            }],
        );
        assert_eq!(&out.data[..3], &[9, 9, 9]);
        assert_eq!(&out.data[4..7], &[0, 0, 0]);
    }

    #[test]
    fn composite_keeps_lower_pixels_outside_the_upper_capture() {
        let region = [-3.0, -1.0, 5.0, 3.0];
        let lower = solid(5, 3, [9, 7, 8]);
        let mut upper = solid(3, 2, [0, 7, 8]);
        for (i, pixel) in upper.data.chunks_exact_mut(4).enumerate() {
            pixel[0] = i as u8 + 1;
            pixel[3] = 0;
        }
        // The upper window's keep rect is larger than its captured pixels.
        let layers = [
            Layer {
                image: &lower,
                origin: [-3.0, -1.0],
                keep: region,
            },
            Layer {
                image: &upper,
                origin: [-2.0, -1.0],
                keep: region,
            },
        ];
        let out = composite(region, &layers);
        let expected = [9, 1, 2, 3, 9, 9, 4, 5, 6, 9, 9, 9, 9, 9, 9];
        let pixels: Vec<_> = expected.into_iter().flat_map(|blue| [blue, 7, 8, 255]).collect();
        assert_eq!(out.data, pixels);
    }

    #[test]
    fn composite_keeps_the_pixel_mapping_at_fractional_origins() {
        let mut image = solid(7, 1, [0, 0, 0]);
        for (i, pixel) in image.data.chunks_exact_mut(4).enumerate() {
            pixel[0] = i as u8 + 1;
        }
        let layer = Layer {
            image: &image,
            origin: [0.1, 0.0],
            keep: [1.1, 0.0, 5.0, 1.0],
        };
        // At x=4, (0.1 + 4) - 0.1 rounds just below 4, repeating column 3.
        let out = composite([0.1, 0.0, 7.0, 1.0], &[layer]);
        let blue: Vec<_> = out.data.chunks_exact(4).map(|p| p[0]).collect();
        assert_eq!(blue, [0, 2, 3, 4, 4, 6, 0]);
    }

    /// The per-pixel compositor `composite` replaced: one window lookup per
    /// pixel. The column runs must give the same bytes.
    fn composite_per_pixel(region: [f64; 4], layers: &[Layer]) -> Bgra {
        let w = region[2].round().max(1.0) as u32;
        let h = region[3].round().max(1.0) as u32;
        let mut out = Bgra::black(w, h);
        for l in layers {
            let local = [l.keep[0] - region[0], l.keep[1] - region[1], l.keep[2], l.keep[3]];
            let Some([x, y, kw, kh]) = clamp_rect(local, w, h) else {
                continue;
            };
            for oy in y..y + kh {
                for ox in x..x + kw {
                    let gx = region[0] + ox as f64 - l.origin[0];
                    let gy = region[1] + oy as f64 - l.origin[1];
                    if gx < 0.0 || gy < 0.0 || gx >= l.image.width as f64 || gy >= l.image.height as f64 {
                        continue;
                    }
                    let src = l.image.px(gx as u32, gy as u32);
                    let i = (oy as usize * w as usize + ox as usize) * 4;
                    out.data[i..i + 3].copy_from_slice(&src[..3]);
                }
            }
        }
        out
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A whole number in [-span, span] plus a fraction. Region and
        /// origins share these fractions, so global-to-window positions land
        /// just below or above whole columns as often as they do on screen.
        fn coord(&mut self, span: u64) -> f64 {
            const FRACTIONS: [f64; 8] = [0.0, 0.0, 0.1, 0.2, 0.25, 0.3, 0.7, 0.9];
            let whole = (self.next() % (2 * span + 1)) as f64 - span as f64;
            whole + FRACTIONS[(self.next() % 8) as usize]
        }
    }

    #[test]
    fn composite_matches_the_per_pixel_mapping_on_random_layouts() {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..2_000 {
            let region = [
                r.coord(50),
                r.coord(50),
                r.coord(30).abs() + 1.0,
                r.coord(20).abs() + 1.0,
            ];
            let images: Vec<Bgra> = (0..1 + r.next() % 3)
                .map(|_| {
                    let (w, h) = (1 + r.next() % 40, 1 + r.next() % 30);
                    let data = (0..w * h * 4).map(|_| r.next() as u8).collect();
                    Bgra {
                        width: w as u32,
                        height: h as u32,
                        data,
                    }
                })
                .collect();
            let layers: Vec<Layer> = images
                .iter()
                .map(|image| Layer {
                    image,
                    origin: [r.coord(60), r.coord(60)],
                    keep: [r.coord(60), r.coord(60), r.coord(45).abs(), r.coord(45).abs()],
                })
                .collect();
            assert_eq!(
                composite(region, &layers).data,
                composite_per_pixel(region, &layers).data,
                "region {region:?}"
            );
        }
    }

    #[test]
    fn downscale_keeps_aspect_and_averages() {
        let mut b = solid(4, 2, [0, 0, 0]);
        b.data[0] = 200; // (0,0) blue 200
        let d = downscale(b.clone(), 2);
        assert_eq!((d.width, d.height), (2, 1));
        assert_eq!(d.data[0], 50, "four pixels averaged");
        assert_eq!(downscale(b.clone(), 1920), b, "small frames untouched");
    }

    #[test]
    fn half_size_averages_all_four_channels_once_per_box() {
        let mut src = Bgra::black(4, 4);
        for (i, pixel) in src.data.chunks_exact_mut(4).enumerate() {
            let v = i as u8;
            pixel.copy_from_slice(&[v, 255 - v, 255, v * 13]);
        }
        // First blue box sums to 1 + 11. Averaging each row first would give 2.
        src.data[5 * 4] = 7;
        let small = downscale(src, 2);
        assert_eq!((small.width, small.height), (2, 2));
        assert_eq!(
            small.data,
            [3, 252, 255, 32, 4, 250, 255, 58, 10, 244, 255, 136, 12, 242, 255, 162]
        );
    }

    #[test]
    fn almost_half_size_includes_the_last_row_and_column() {
        for (w, h, expected) in [(3, 4, 63), (4, 5, 42), (5, 5, 28)] {
            let mut src = Bgra::black(w, h);
            let last = src.data.len() - 4;
            src.data[last] = 255;
            let small = downscale(src, 2);
            assert_eq!((small.width, small.height), (2, 2));
            assert_eq!(small.data[12], expected);
        }
    }

    #[test]
    fn fit_averages_exact_portrait_boxes_but_keeps_an_odd_edge() {
        // Height sets the cap. The odd-width case has a three-pixel
        // last column, even though the height halves exactly.
        for (width, expected) in [(4, [63, 32, 1, 255]), (5, [42, 21, 0, 255])] {
            let mut src = Bgra::black(width, 6);
            let last = src.data.len() - 4;
            src.data[last..].copy_from_slice(&[255, 128, 4, 255]);
            let out = fit(src, 3);
            assert_eq!((out.width, out.height), (2, 3));
            assert_eq!(&out.data[20..], &expected);
        }
    }

    #[test]
    fn bgr24_rows_are_padded_to_four_bytes() {
        let (stride, buf) = to_bgr24(&solid(3, 2, [1, 2, 3]));
        assert_eq!(stride, 12);
        assert_eq!(&buf[..9], &[1, 2, 3, 1, 2, 3, 1, 2, 3]);
        assert_eq!(buf.len(), 24);
    }

    #[test]
    fn wgc_capture_instant_computes_conservative_bound_and_rejects_invalid_times() {
        let now = Instant::now();
        let freq_10m = 10_000_000i64;

        // 68 ms and 49 ms older than `now` (exact 10 MHz QPC).
        let qpc_now = 500 * freq_10m;
        let rel_68ms_ago = qpc_now - 680_000;
        let t68 = wgc_capture_instant(now, qpc_now, freq_10m, rel_68ms_ago).unwrap();
        assert_eq!(now.duration_since(t68), Duration::from_millis(68));

        let rel_49ms_ago = qpc_now - 490_000;
        let t49 = wgc_capture_instant(now, qpc_now, freq_10m, rel_49ms_ago).unwrap();
        assert_eq!(now.duration_since(t49), Duration::from_millis(49));

        // Exact current tick returns `now` without falsely rejecting as future.
        assert_eq!(wgc_capture_instant(now, qpc_now, freq_10m, qpc_now), Some(now));

        // Non-10MHz frequency rounds `now` up by at most 100 ns (conservative lower bound),
        // and large uptime values do not overflow 64-bit arithmetic.
        let freq_3m = 3_000_000i64;
        let big_qpc = 100 * 86_400 * freq_3m + 1; // 100 days + 1/3 us
        let floor_100ns = ((big_qpc as i128 * 10_000_000) / freq_3m as i128) as i64;
        let t_non10 = wgc_capture_instant(now, big_qpc, freq_3m, floor_100ns - 250_000).unwrap();
        assert_eq!(now.duration_since(t_non10), Duration::from_nanos(25_000_100));

        // Future, zero, negative, and invalid frequency readings must be rejected.
        assert_eq!(wgc_capture_instant(now, qpc_now, freq_10m, qpc_now + 1), None);
        assert_eq!(wgc_capture_instant(now, big_qpc, freq_3m, floor_100ns + 1), None);
        assert_eq!(wgc_capture_instant(now, qpc_now, freq_10m, 0), None);
        assert_eq!(wgc_capture_instant(now, qpc_now, freq_10m, -100), None);
        assert_eq!(wgc_capture_instant(now, 0, freq_10m, 100), None);
        assert_eq!(wgc_capture_instant(now, -1, freq_10m, 100), None);
        assert_eq!(wgc_capture_instant(now, qpc_now, 0, 100), None);
        assert_eq!(wgc_capture_instant(now, qpc_now, -1, 100), None);
    }

    #[test]
    fn single_window_capture_time_requires_one_known_window_timestamp() {
        let t = Instant::now();
        assert_eq!(
            single_window_capture_time(Some(1), [Some(t)]),
            FrameCaptureTime::Known(t)
        );
        assert_eq!(
            single_window_capture_time(Some(1), [None]),
            FrameCaptureTime::Unavailable
        );
        assert_eq!(single_window_capture_time(Some(1), []), FrameCaptureTime::Unavailable);
        assert_eq!(
            single_window_capture_time(Some(1), [Some(t), Some(t)]),
            FrameCaptureTime::Unavailable
        );
        assert_eq!(
            single_window_capture_time(Some(2), [Some(t), Some(t)]),
            FrameCaptureTime::Unsupported
        );
        assert_eq!(
            single_window_capture_time(None, [Some(t)]),
            FrameCaptureTime::Unsupported
        );
    }

    #[test]
    fn wgc_waits_only_for_remaining_lead_and_requires_real_progress() {
        let bound = Instant::now();
        let now = bound + Duration::from_millis(2);
        let freq = 10_000_000;
        let rel = 500 * freq;
        let fetch = (bound, rel - 110_000, freq);
        let resolve = |gap, after| {
            wgc_resolve_lead(bound, rel, fetch, now, (rel - gap, freq), |delay| {
                assert_eq!(delay, Duration::from_nanos(gap as u64 * 100));
                after
            })
        };
        for gap in [43_550, 67_300, 100_000] {
            let later = now + Duration::from_millis(10);
            assert_eq!(resolve(gap, Some((later, rel, freq))), Some(bound));
            for bad in [
                None,
                Some((later, rel - 1, freq)),
                Some((bound, rel, freq)),
                Some((later, rel, freq + 1)),
            ] {
                assert_eq!(resolve(gap, bad), None);
            }
        }
        for (gap, expected) in [(0, Some(bound)), (100_001, None)] {
            assert_eq!(
                wgc_resolve_lead(bound, rel, fetch, now, (rel - gap, freq), |_| panic!("unexpected wait")),
                expected
            );
        }
        for invalid in [
            (now, 0, freq),
            (now, rel - 1, freq),
            (now + Duration::from_nanos(1), rel - 3, freq),
        ] {
            assert_eq!(
                wgc_resolve_lead(bound, rel, invalid, now, (rel - 2, freq), |_| panic!("clock rollback")),
                None
            );
        }
        // One tick at 3 MHz takes 333 1/3 ns.
        assert_eq!(
            wgc_resolve_lead(
                bound,
                10_000_000,
                (bound, 2_999_998, 3_000_000),
                now,
                (2_999_999, 3_000_000),
                |delay| {
                    assert_eq!(delay, Duration::from_nanos(334));
                    Some((now + delay, 3_000_000, 3_000_000))
                }
            ),
            Some(bound)
        );
    }

    #[test]
    fn wgc_leading_recheck_bounds_and_rejections() {
        let freq_10m = 10_000_000i64;
        let grab_started = Instant::now();
        let fetch_now = grab_started + Duration::from_micros(300);
        let qpc_fetch = 500 * freq_10m;

        // Real Windows 11 Chrome WGC leads (in 100 ns ticks): unresolved at -1 tick,
        // resolved at exact or later tick without advancing past first-grab upper bound.
        for lead_100ns in [1_576i64, 9_050, 23_120, 37_270, 80_840] {
            let rel = qpc_fetch + lead_100ns;
            assert_eq!(wgc_capture_instant(fetch_now, qpc_fetch, freq_10m, rel), None);
            assert!(wgc_is_leading(qpc_fetch, freq_10m, rel));

            for (recheck_qpc, want) in [
                (rel - 1, FrameCaptureTime::Unavailable),
                (rel, FrameCaptureTime::Known(grab_started)),
                (qpc_fetch + 120_000, FrameCaptureTime::Known(grab_started)),
            ] {
                let got = wgc_recheck_capture_instant(
                    grab_started,
                    grab_started + Duration::from_millis(12),
                    recheck_qpc,
                    freq_10m,
                    rel,
                );
                assert_eq!(single_window_capture_time(Some(1), [got]), want);
            }
        }

        // Non-10MHz +100 ns lead resolves once QPC advances by one tick.
        let freq_3m = 3_000_000i64;
        let qpc_3m = 100 * 86_400 * freq_3m + 1;
        let floor_100ns = ((qpc_3m as i128 * 10_000_000) / freq_3m as i128) as i64;
        assert!(wgc_is_leading(qpc_3m, freq_3m, floor_100ns + 1));
        assert_eq!(
            wgc_recheck_capture_instant(
                grab_started,
                grab_started + Duration::from_millis(2),
                qpc_3m + 1,
                freq_3m,
                floor_100ns + 1,
            ),
            Some(grab_started)
        );

        // Preemption between Instant::now() and QPC stays conservative (< upper_bound).
        let rel = qpc_fetch + 23_120;
        let recheck_now = grab_started + Duration::from_millis(5);
        let preempt_qpc = qpc_fetch + 250_000;
        if let Some(earlier) = wgc_capture_instant(recheck_now, preempt_qpc, freq_10m, rel) {
            assert!(earlier < grab_started);
            assert_eq!(
                wgc_recheck_capture_instant(grab_started, recheck_now, preempt_qpc, freq_10m, rel),
                Some(earlier)
            );
        }

        // Non-leading or invalid readings never qualify as leading or valid rechecks.
        for (qpc, freq, ts) in [
            (qpc_fetch, freq_10m, qpc_fetch),
            (qpc_fetch, freq_10m, qpc_fetch - 1),
            (qpc_fetch, freq_10m, 0),
            (qpc_fetch, freq_10m, -100),
            (0, freq_10m, 100),
            (-1, freq_10m, 100),
            (qpc_fetch, 0, 100),
            (qpc_fetch, -1, 100),
        ] {
            assert!(!wgc_is_leading(qpc, freq, ts));
        }
        for (now, qpc, freq) in [
            (grab_started, qpc_fetch, freq_10m),
            (grab_started, 0, freq_10m),
            (grab_started, qpc_fetch + 50_000, 0),
        ] {
            assert_eq!(wgc_recheck_capture_instant(grab_started, now, qpc, freq, rel), None);
        }
        if let Some(earlier) = grab_started.checked_sub(Duration::from_millis(1)) {
            assert_eq!(
                wgc_recheck_capture_instant(grab_started, earlier, qpc_fetch + 50_000, freq_10m, rel),
                None
            );
        }
    }

    #[test]
    fn adaptive_resolution_scales_by_dpi_and_pixel_budget() {
        // Small and 1080p screens stay 1:1 native (including 125% DPI).
        assert_eq!(adaptive_max_edge(1366, 768, 96), 1366);
        assert_eq!(adaptive_max_edge(1920, 1080, 96), 1920);
        assert_eq!(adaptive_max_edge(1920, 1080, 120), 1920);
        assert_eq!(adaptive_max_edge(1080, 1920, 96), 1920);

        // 2K @ 100%-125% keeps full 2560x1440; @ 150% drops cleanly to 1920.
        assert_eq!(adaptive_max_edge(2560, 1440, 96), 2560);
        assert_eq!(adaptive_max_edge(2560, 1440, 120), 2560);
        assert_eq!(adaptive_max_edge(2560, 1440, 144), 1920);

        // 4K: @200% hits exact 2x2 half-size 1920; @150% and @100% cap at 2560.
        assert_eq!(adaptive_max_edge(3840, 2160, 192), 1920);
        assert_eq!(adaptive_max_edge(3840, 2160, 144), 2560);
        assert_eq!(adaptive_max_edge(3840, 2160, 96), 2560);

        // Ultrawide & 5K cap cleanly within 2560 long edge / 3.69 MP.
        assert_eq!(adaptive_max_edge(3440, 1440, 96), 2560);
        assert_eq!(adaptive_max_edge(5120, 2880, 192), 2560);

        // Small private window on 4K@200% stays untouched native size.
        assert_eq!(adaptive_max_edge(418, 675, 192), 675);

        // On-demand `frame.inspect` cap lifts 4K@200% cruise (1920) to 2048+,
        // never shrinks below cruise (2560 stays 2560 on 2048 request), and
        // clamps protocol bounds 1280..=4096.
        assert_eq!(resolve_inspect_max_edge(3840, 2160, 192, None, 2048), 2048);
        assert_eq!(resolve_inspect_max_edge(3840, 2160, 144, None, 2048), 2560);
        assert_eq!(resolve_inspect_max_edge(3840, 2160, 144, None, 3072), 3072);
        assert_eq!(resolve_inspect_max_edge(1920, 1080, 96, None, 2048), 2048);
        assert_eq!(resolve_inspect_max_edge(3840, 2160, 192, Some("1280"), 2048), 2048);
        assert_eq!(resolve_inspect_max_edge(3840, 2160, 192, Some("1280"), 640), 1280);
        assert_eq!(resolve_inspect_max_edge(3840, 2160, 192, Some("1280"), 9999), 4096);

        // Env override takes precedence when valid, ignored when out of range.
        assert_eq!(resolve_max_edge(3840, 2160, 192, Some("1280")), 1280);
        assert_eq!(resolve_max_edge(3840, 2160, 192, Some("99999")), 1920);
        assert_eq!(resolve_max_edge(3840, 2160, 192, None), 1920);
    }

    #[test]
    fn monitor_capture_time_preserves_wgc_timestamp_unless_idle_confirmed() {
        let t = Instant::now();
        // Normal capture (cached or fresh) always reports real WGC timestamp.
        assert_eq!(monitor_capture_time(Some(t), false, false), FrameCaptureTime::Known(t));
        assert_eq!(monitor_capture_time(Some(t), true, false), FrameCaptureTime::Known(t));
        assert_eq!(monitor_capture_time(None, false, false), FrameCaptureTime::Unavailable);
        assert_eq!(monitor_capture_time(None, true, false), FrameCaptureTime::Unavailable);

        // Idle confirmation with zero new frames permits stamping grab_started.
        assert_eq!(
            monitor_capture_time(Some(t), false, true),
            FrameCaptureTime::Unsupported
        );
        assert_eq!(monitor_capture_time(None, false, true), FrameCaptureTime::Unsupported);

        // If a fresh WGC frame arrived during idle confirm, keep its real timestamp
        // (it may still have been captured before the action).
        assert_eq!(monitor_capture_time(Some(t), true, true), FrameCaptureTime::Known(t));
        assert_eq!(monitor_capture_time(None, true, true), FrameCaptureTime::Unavailable);
    }

    #[test]
    fn gpu_monitor_cache_action_guards_dirty_revert_and_subthreshold_drift() {
        // A -> B during cooldown: read back B and mark cache dirty.
        assert_eq!(
            gpu_monitor_cache_action(true, true, false, 64),
            GpuMonitorCacheAction::Readback { next_dirty: true }
        );
        // B -> A2 revert while dirty: must read back A2 to replace stale B and clear dirty.
        assert_eq!(
            gpu_monitor_cache_action(false, true, true, 0),
            GpuMonitorCacheAction::Readback { next_dirty: false }
        );
        // Clean static frame with exact zero pixel diff: reuse cache and advance timestamp.
        assert_eq!(
            gpu_monitor_cache_action(false, true, false, 0),
            GpuMonitorCacheAction::ReuseCached {
                advance_timestamp: true
            }
        );
        // Clean frame with sub-threshold drift (max_delta > 0): reuse cache without advancing timestamp.
        assert_eq!(
            gpu_monitor_cache_action(false, true, false, 5),
            GpuMonitorCacheAction::ReuseCached {
                advance_timestamp: false
            }
        );
        // Empty cache always reads back.
        assert_eq!(
            gpu_monitor_cache_action(false, false, false, 0),
            GpuMonitorCacheAction::Readback { next_dirty: false }
        );
    }

    #[test]
    fn crop_roi_norm_extracts_exact_native_pixels_and_clamps_bounds() {
        let mut src = Bgra::black(3840, 2160);
        // Paint a distinct marker pixel at (1000, 600).
        let idx = (600usize * 3840 + 1000) * 4;
        src.data[idx..idx + 4].copy_from_slice(&[11, 22, 33, 255]);

        let (cropped, meta) = crop_roi_norm(&src, [200, 200, 260, 280]).unwrap();
        assert!(cropped.width >= 995 && cropped.width <= 1005);
        assert!(cropped.height >= 600 && cropped.height <= 610);
        let ox = ((meta[0] / 1000.0) * 3840.0).round() as u32;
        let oy = ((meta[1] / 1000.0) * 2160.0).round() as u32;
        let local_idx = ((600 - oy) as usize * cropped.width as usize + (1000 - ox) as usize) * 4;
        assert_eq!(&cropped.data[local_idx..local_idx + 4], &[11, 22, 33, 255]);
        assert!(meta[0] + meta[2] <= 1000.001);
        assert!(meta[1] + meta[3] <= 1000.001);

        // Edge overshoot clamps inside src and preserves minimum 32x32 window.
        let (edge, edge_meta) = crop_roi_norm(&src, [998, 998, 50, 50]).unwrap();
        assert!(edge.width >= 32 && edge.height >= 32);
        assert!(edge_meta[0] + edge_meta[2] <= 1000.001);
        assert!(edge_meta[1] + edge_meta[3] <= 1000.001);

        // Invalid shapes fail cleanly.
        assert!(crop_roi_norm(&src, [100, 100, 0, 100]).is_err());
        assert!(crop_roi_norm(&src, [1000, 100, 50, 50]).is_err());
    }

    #[test]
    fn resolve_roi_funnel_l1_frames_compact_portrait_window_with_landscape_ar_and_determinism() {
        // 2880x1800 @ 150% DPI (144) laptop display with a compact portrait window (e.g. 520x820 px).
        let surface = [0.0, 0.0, 2880.0, 1800.0];
        let compact = VisibleWindow {
            pid: 200,
            x: 1080.0,
            y: 360.0,
            w: 520.0,
            h: 820.0,
        };
        let background = VisibleWindow {
            pid: 100,
            x: 0.0,
            y: 0.0,
            w: 2880.0,
            h: 1800.0,
        };
        let wins = [compact, background];

        // Clicking two different controls inside the same compact window (both L1 >=45% requests)
        // must produce IDENTICAL crop bounds enclosing 100% of the window with landscape AR.
        let ([x1, y1, w1, h1], crop1) =
            resolve_roi_pixel_bounds(2880, 1800, surface, 144, [150, 100, 500, 500], &wins, Some(200)).unwrap();
        let ([x2, y2, w2, h2], crop2) =
            resolve_roi_pixel_bounds(2880, 1800, surface, 144, [240, 280, 500, 500], &wins, Some(200)).unwrap();

        assert_eq!([x1, y1, w1, h1], [x2, y2, w2, h2]);
        assert_eq!(crop1, crop2);
        // Encloses 100% of the compact window + padding:
        assert!(x1 as f64 <= compact.x - 12.0);
        assert!(y1 as f64 <= compact.y - 12.0);
        assert!((x1 + w1) as f64 >= compact.x + compact.w + 12.0);
        assert!((y1 + h1) as f64 >= compact.y + compact.h + 12.0);
        // Preserves shared display landscape aspect ratio (~1.60) and >= 620-tile 1:1 floor:
        let ar = w1 as f64 / h1 as f64;
        assert!((ar - (2880.0 / 1800.0)).abs() <= 0.03, "unexpected AR {ar}");
        assert!((w1 as u64) * (h1 as u64) >= 620 * 1024);
    }

    #[test]
    fn resolve_roi_funnel_l1_z_order_edge_miss_and_desktop_rescue_align_with_mac() {
        let surface = [0.0, 0.0, 1920.0, 1080.0];
        let fg_compact = VisibleWindow {
            pid: 77,
            x: 700.0,
            y: 220.0,
            w: 360.0,
            h: 540.0,
        };
        let bg_full = VisibleWindow {
            pid: 55,
            x: 0.0,
            y: 0.0,
            w: 1920.0,
            h: 1080.0,
        };

        // 1) Rough click lands 30px outside foreground compact window onto maximized background window:
        //    edge-miss rescue snaps to `preferred_pid` compact window!
        let center_x_norm = ((670.0_f64 / 1920.0) * 1000.0).round() as u32;
        let center_y_norm = ((490.0_f64 / 1080.0) * 1000.0).round() as u32;
        let req = [
            center_x_norm.saturating_sub(250),
            center_y_norm.saturating_sub(250),
            500,
            500,
        ];
        let ([rx, ry, rw, rh], _) =
            resolve_roi_pixel_bounds(1920, 1080, surface, 96, req, &[fg_compact, bg_full], Some(77)).unwrap();
        assert!(rx as f64 <= fg_compact.x);
        assert!(ry as f64 <= fg_compact.y);
        assert!((rx + rw) as f64 >= fg_compact.x + fg_compact.w);
        assert!((ry + rh) as f64 >= fg_compact.y + fg_compact.h);

        // 2) Rough click lands on empty desktop within 48 DIPs of a compact window: rescues onto window.
        let ([dx, dy, dw, dh], _) =
            resolve_roi_pixel_bounds(1920, 1080, surface, 96, req, &[fg_compact], None).unwrap();
        assert_eq!([dx, dy, dw, dh], [rx, ry, rw, rh]);

        // 3) Maximized window with no foreground compact window keeps ~50% regional crop (never expands to 100%).
        let ([_, _, mw, mh], _) =
            resolve_roi_pixel_bounds(1920, 1080, surface, 96, [200, 200, 500, 500], &[bg_full], Some(55)).unwrap();
        assert!((mw as i32 - 960).abs() <= 4);
        assert!((mh as i32 - 540).abs() <= 4);
    }

    #[test]
    fn resolve_roi_funnel_l2_narrow_subregion_never_reexpands_to_full_window() {
        let surface = [0.0, 0.0, 2560.0, 1440.0];
        let win = VisibleWindow {
            pid: 99,
            x: 400.0,
            y: 120.0,
            w: 900.0,
            h: 960.0,
        };
        // L2 drill request (<45% width and height): must preserve requested ~25% box, never expand back to 900x960.
        let ([lx, ly, lw, lh], crop) =
            resolve_roi_pixel_bounds(2560, 1440, surface, 120, [250, 250, 240, 240], &[win], Some(99)).unwrap();
        let req_w = (0.24_f64 * 2560.0).round() as i32;
        let req_h = (0.24_f64 * 1440.0).round() as i32;
        assert!((lw as i32 - req_w).abs() <= 4, "L2 width re-expanded: {lw} vs {req_w}");
        assert!((lh as i32 - req_h).abs() <= 4, "L2 height re-expanded: {lh} vs {req_h}");
        assert!(lx as f64 >= win.x - 1.0 && (lx + lw) as f64 <= win.x + win.w + 1.0);
        assert!(ly as f64 >= win.y - 1.0 && (ly + lh) as f64 <= win.y + win.h + 1.0);
        assert!(crop[2] < 300.0 && crop[3] < 300.0);
    }
}
