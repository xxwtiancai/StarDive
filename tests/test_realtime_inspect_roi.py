"""Offline regression tests for unified 256 KiB realtime image cap, smooth codec ladder,
server-aligned inspect budget, focused local ROI crop + single-point coordinate remap,
and per-step observability.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import random
from io import BytesIO
from typing import AsyncIterator
from unittest.mock import AsyncMock

import pytest
from PIL import Image, ImageDraw

from freefall.agent_trace import format_agent_trace, sanitize_agent_trace_line
from freefall.config import Config
from freefall.live.qwen import QwenOmniBackend
from freefall.live.qwen_direct import QwenDirectLiveAgent
from freefall.live.qwen_duplex import QwenDuplex
from freefall.server.session import HEADER, Session
from freefall.stardive.adapters import qwen_realtime
from freefall.stardive.adapters.base import ModelSessionAdapter, TurnTelemetry
from freefall.stardive.adapters.qwen_realtime import QwenRealtimeAdapter
from freefall.stardive.context import ContextManager
from freefall.stardive.dsl import ActionCommand, StreamActionEvent, parse_dsl_line
from freefall.stardive.vision import (
    CRUISE_TOKEN_BUDGET,
    INSPECT_TOKEN_BUDGET,
    REALTIME_MAX_IMAGE_BYTES,
    ROI_CROP_TOKEN_BUDGET,
    ScaledFrame,
    compute_roi_crop_box,
    ensure_realtime_image_cap,
    logical_to_norm,
    map_crop_norm_to_global_norm,
    norm_to_logical,
    remap_dsl_command_from_crop,
    scale_frame,
)
from freefall.types import Frame


def _noisy_rgb(width: int, height: int, *, seed: int = 7, scale: int = 1) -> Image.Image:
    rng = random.Random(seed)
    sw, sh = max(1, width // scale), max(1, height // scale)
    raw = bytes(rng.getrandbits(8) for _ in range(sw * sh * 3))
    im = Image.frombytes("RGB", (sw, sh), raw)
    return im.resize((width, height), Image.Resampling.BILINEAR) if scale > 1 else im


def _jpeg_bytes(im: Image.Image, *, quality: int = 90, subsampling: int = 0) -> bytes:
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    return buf.getvalue()


class _NoopAdapter(ModelSessionAdapter):
    arch = "realtime_ws"
    model = "qwen3.8-omni-flash-realtime"
    name = "stub:noop"

    async def stream_turn(
        self, *, context, frame, user_text, audio_pcm=None, audio_wav=None, cancel_event=None
    ) -> AsyncIterator[str]:
        self.last_telemetry = TurnTelemetry(
            model=self.model, arch=self.arch, audio_mode="text_only", ttft_ms=1.0, raw_text="done ok\n"
        )
        yield "done ok\n"


def test_scale_frame_hard_cap_and_pillow_optimize_fallback_on_extreme_noise():
    """Extreme random-noise 2K frame must stay strictly <= cap and < 256 KiB WS frame."""
    im = _noisy_rgb(1920, 1080, seed=11)
    scaled = scale_frame(
        im,
        frame_ts=1.0,
        seq=1,
        tier="inspect",
        budget_tokens=INSPECT_TOKEN_BUDGET,
        max_bytes=REALTIME_MAX_IMAGE_BYTES,
    )
    assert len(scaled.jpeg) <= REALTIME_MAX_IMAGE_BYTES
    assert scaled.wire_json_bytes < 262_144
    assert scaled.downgraded is True
    assert scaled.jpeg_quality > 0
    assert scaled.subsampling in (0, 2)


def test_scale_frame_smooth_ladder_avoids_cliff_collapse_to_cruise():
    """High-entropy desktop must step down smoothly to intermediate tiles instead of collapsing to 768t."""
    bg = _noisy_rgb(2560, 1440, seed=777, scale=2)
    dr = ImageDraw.Draw(bg)
    dr.rectangle([200, 120, 2100, 1300], fill=(22, 26, 34))
    for y in range(140, 1280, 22):
        dr.text((220, y), f"ROW-{y:04d} CHK-739W 418,625.37 status=READY", fill=(230, 235, 245))
    raw_q90 = _jpeg_bytes(bg, quality=90, subsampling=0)
    assert len(raw_q90) > REALTIME_MAX_IMAGE_BYTES

    scaled = scale_frame(
        raw_q90,
        frame_ts=1.0,
        seq=1,
        tier="inspect",
        budget_tokens=INSPECT_TOKEN_BUDGET,
        max_bytes=REALTIME_MAX_IMAGE_BYTES,
    )
    assert len(scaled.jpeg) <= REALTIME_MAX_IMAGE_BYTES
    assert scaled.wire_json_bytes < 262_144
    assert scaled.tiles > CRUISE_TOKEN_BUDGET
    assert scaled.downgraded is True
    assert scaled.requested_tier == "inspect"


def test_dsl_inspect_supports_bare_and_optional_focus_coordinates():
    bare = parse_dsl_line("inspect")
    assert bare is not None and bare.verb == "inspect" and bare.args == {}

    focused = parse_dsl_line("inspect 670 631")
    assert focused is not None and focused.verb == "inspect" and focused.args == {"x": 670, "y": 631}

    comma = parse_dsl_line("inspect 670, 631")
    assert comma is not None and comma.verb == "inspect" and comma.args == {"x": 670, "y": 631}

    assert parse_dsl_line("inspect the red button") is None
    box = parse_dsl_line("inspect 100 200 300 400")
    assert box is not None and box.verb == "inspect" and box.args == {"x": 100, "y": 200, "w": 300, "h": 400}
    box_comma = parse_dsl_line("inspect 100, 200, 300, 400")
    assert (
        box_comma is not None
        and box_comma.verb == "inspect"
        and box_comma.args == {"x": 100, "y": 200, "w": 300, "h": 400}
    )
    # Corner-style (x1, y1, x2, y2) normalizes to (x, y, w, h) just like copy/draw_box.
    box_corners = parse_dsl_line("inspect 600 400 900 550")
    assert (
        box_corners is not None
        and box_corners.verb == "inspect"
        and box_corners.args == {"x": 600, "y": 400, "w": 300, "h": 150}
    )
    # Edge clamping when x + w > 1000 and w <= x.
    box_edge = parse_dsl_line("inspect 950 950 200 200")
    assert box_edge is not None and box_edge.args == {"x": 950, "y": 950, "w": 50, "h": 50}
    assert parse_dsl_line("inspect 100 200 0 50") is None
    assert parse_dsl_line("inspect 100 200 50 0") is None
    assert parse_dsl_line("inspect 1000 500 10 10") is None
    assert parse_dsl_line("inspect 100 200 300") is None
    assert parse_dsl_line("inspect 1500 500") is None


def test_roi_crop_coordinate_invariance_and_all_verb_remaps():
    """Verify crop box clamping, single-transform accuracy across 5 geometries, and all DSL verbs."""
    geometries = [
        (3024, 1964, 1512.0, 982.0, 0.0, 0.0),
        (2560, 1440, 2560.0, 1440.0, 0.0, 0.0),
        (3840, 2160, 1920.0, 1080.0, -1920.0, 0.0),
        (3440, 1440, 3440.0, 1440.0, 0.0, 0.0),
        (1040, 720, 520.0, 360.0, 120.0, 88.0),
    ]
    focuses = [(0, 0), (15, 20), (500, 500), (985, 990), (1000, 1000), (990, 15), (12, 980)]
    for sw, sh, lw, lh, ox, oy in geometries:
        for fp in focuses:
            box = compute_roi_crop_box(sw, sh, fp, crop_frac=0.45)
            x1, y1, x2, y2 = box
            assert 0 <= x1 < x2 <= sw and 0 <= y1 < y2 <= sh
            for cx_n, cy_n in ((500, 500), (100, 100), (900, 900)):
                gx_n, gy_n = map_crop_norm_to_global_norm(cx_n, cy_n, box, sw, sh)
                exact_lx = ox + ((x1 + (cx_n / 1000.0) * (x2 - x1)) / sw) * lw
                exact_ly = oy + ((y1 + (cy_n / 1000.0) * (y2 - y1)) / sh) * lh
                via_lx, via_ly = norm_to_logical(gx_n, gy_n, lw, lh, ox, oy)
                assert math.hypot(via_lx - exact_lx, via_ly - exact_ly) <= max(lw, lh) / 1000.0
                rt_x, rt_y = logical_to_norm(exact_lx, exact_ly, lw, lh, ox, oy)
                assert abs(rt_x - gx_n) <= 1 and abs(rt_y - gy_n) <= 1

    # Concrete ERP case: 2560x1440, focus=(670, 631), local click (503, 496) -> global (671, 629)
    erp_box = compute_roi_crop_box(2560, 1440, (670, 631), crop_frac=0.45)
    assert erp_box == (1139, 585, 2291, 1233)
    remapped_click = remap_dsl_command_from_crop(
        ActionCommand("click", {"x": 503, "y": 496}, raw="click 503 496"), erp_box, 2560, 1440
    )
    assert remapped_click.args == {"x": 671, "y": 629}
    assert remapped_click.raw == "click 671 629"

    # All other coordinate-bearing verbs + non-coordinate pass-through
    remapped_drag = remap_dsl_command_from_crop(
        ActionCommand("drag", {"x1": 0, "y1": 0, "x2": 1000, "y2": 1000}, raw="drag 0 0 1000 1000"),
        erp_box,
        2560,
        1440,
    )
    assert remapped_drag.args == {"x1": 445, "y1": 406, "x2": 895, "y2": 856}

    remapped_box = remap_dsl_command_from_crop(
        ActionCommand("draw_box", {"x": 500, "y": 500, "w": 200, "h": 100, "label": "按键"}, raw="draw_box"),
        erp_box,
        2560,
        1440,
    )
    assert remapped_box.args["w"] == 90 and remapped_box.args["h"] == 45 and remapped_box.args["label"] == "按键"

    remapped_circle = remap_dsl_command_from_crop(
        ActionCommand("draw_circle", {"x": 500, "y": 500, "r": 100, "label": "这"}, raw="draw_circle"),
        erp_box,
        2560,
        1440,
    )
    assert remapped_circle.args["r"] == 45

    # Non-proportional edge-clamped crop: circle radius scales by min(crop_w, crop_h) / min(sw, sh).
    clamped_box = compute_roi_crop_box(1000, 400, (500, 500), crop_frac=0.45)  # 450x200 (min_h clamped to 200)
    clamped_circle = remap_dsl_command_from_crop(
        ActionCommand("draw_circle", {"x": 500, "y": 500, "r": 100, "label": "圆"}, raw="draw_circle"),
        clamped_box,
        1000,
        400,
    )
    assert clamped_circle.args["r"] == 50

    remapped_ink = remap_dsl_command_from_crop(
        ActionCommand("draw_ink", {"points": [(0, 0), (1000, 1000)]}, raw="draw_ink 0 0 1000 1000"),
        erp_box,
        2560,
        1440,
    )
    assert remapped_ink.args["points"] == [(445, 406), (895, 856)]

    remapped_inspect = remap_dsl_command_from_crop(
        ActionCommand("inspect", {"x": 503, "y": 496}, raw="inspect 503 496"), erp_box, 2560, 1440
    )
    assert remapped_inspect.args == {"x": 671, "y": 629} and remapped_inspect.raw == "inspect 671 629"

    bare_inspect = ActionCommand("inspect", {}, raw="inspect")
    assert remap_dsl_command_from_crop(bare_inspect, erp_box, 2560, 1440) is bare_inspect
    typed = ActionCommand("type", {"text": "hello"}, raw="type hello")
    assert remap_dsl_command_from_crop(typed, erp_box, 2560, 1440) is typed


def test_qwen_realtime_adapter_wire_gate_caps_oversize_current_and_recalled_frames(monkeypatch):
    """Transport boundary inside QwenRealtimeAdapter must cap any oversize JPEG before WS send."""
    from test_ws_reconnect_memory import _Peer, _Turn

    peer = _Peer([_Turn(reply="done ok")])
    monkeypatch.setattr(qwen_realtime, "ws_connect", AsyncMock(return_value=peer))

    oversize_jpg = _jpeg_bytes(_noisy_rgb(1600, 960, seed=42, scale=2), quality=95, subsampling=0)
    assert len(oversize_jpg) > REALTIME_MAX_IMAGE_BYTES

    big_cur = ScaledFrame(
        jpeg=oversize_jpg,
        width=1600,
        height=960,
        src_width=1600,
        src_height=960,
        frame_ts=2.0,
        seq=2,
        tiles=1500,
        tier="inspect",
    )
    big_recalled = ScaledFrame(
        jpeg=oversize_jpg,
        width=1600,
        height=960,
        src_width=1600,
        src_height=960,
        frame_ts=1.0,
        seq=1,
        tiles=1500,
        tier="inspect",
    )

    async def run():
        adapter = QwenRealtimeAdapter("offline", max_hot_ws_turns=4)
        ctx = ContextManager("sys")
        try:
            ctx.start_turn(user_text="check", frame=big_cur, recalled_frame=big_recalled)
            async for _ in adapter.stream_turn(
                context=ctx, frame=big_cur, user_text="check", recalled_frame=big_recalled
            ):
                pass
            img_events = [ev for ev in peer.sent if ev.get("type") == "input_image_buffer.append"]
            assert len(img_events) == 2
            for ev in img_events:
                wire_len = len(json.dumps(ev))
                assert wire_len < 262_144
                assert len(base64.b64decode(ev["image"])) <= REALTIME_MAX_IMAGE_BYTES
        finally:
            await adapter.close()
            ctx.store.close()

    asyncio.run(run())


def test_ensure_realtime_image_cap_preserves_small_frames_zero_copy():
    small = scale_frame(Image.new("RGB", (640, 400), (20, 40, 60)), frame_ts=1.0, seq=1)
    assert ensure_realtime_image_cap(small) is small


def test_ensure_realtime_image_cap_handles_zero_tiles_without_squashing_to_32px():
    oversize_jpg = _jpeg_bytes(_noisy_rgb(1600, 960, seed=43, scale=2), quality=95, subsampling=0)
    assert len(oversize_jpg) > REALTIME_MAX_IMAGE_BYTES
    zero_tiles = ScaledFrame(
        jpeg=oversize_jpg,
        width=1600,
        height=960,
        src_width=1600,
        src_height=960,
        frame_ts=1.0,
        seq=1,
        tiles=0,
        tier="inspect",
    )
    capped = ensure_realtime_image_cap(zero_tiles)
    assert len(capped.jpeg) <= REALTIME_MAX_IMAGE_BYTES
    assert capped.wire_json_bytes < 262_144
    assert capped.width >= 640 and capped.tiles >= 300


class _RecordingRealtimeAdapter(QwenRealtimeAdapter):
    def __init__(self, monkeypatch, replies, *, reconnect=False):
        from test_stardive_ws_window import _Peer, _Turn

        turns = [_Turn(reply=reply) for reply in replies]
        peers = [_Peer(turns[:1]), _Peer(turns[1:])] if reconnect else [_Peer(turns)]
        monkeypatch.setattr(qwen_realtime, "ws_connect", AsyncMock(side_effect=peers))
        super().__init__("offline", max_hot_ws_turns=4)
        self.frames: list[ScaledFrame] = []
        self.texts: list[str] = []

    async def stream_turn(self, **kwargs):
        self.frames.append(kwargs["frame"])
        self.texts.append(kwargs["user_text"])
        async for delta in super().stream_turn(**kwargs):
            yield delta


def test_qwen_direct_direct_mode_enforces_cap_and_focused_roi_remaps_to_fullscreen_click(capsys, monkeypatch):
    """End-to-end offline verification:
    1) Direct mode (hosted=False) enforces <= REALTIME_MAX_IMAGE_BYTES and 1280t inspect ceiling.
    2) `inspect 670 631` crops 45% around (670, 631) at <= 640t, injects local crop hint, hides global cursor.
    3) Model `click 503 496` on the crop is remapped at single entry point to global (671, 629) before `_dispatch_dsl`,
       so downstream `LiveStep`/client receive full-screen pixel coords and action history records `click 671 629`.
    4) Next step clears `crop_box` cleanly back to full-screen.
    """

    class _FakeWS:
        def __init__(self, holder: list[Session | None]) -> None:
            self.messages: list[dict] = []
            self.executed_lines: list[str] = []
            self._holder = holder

        async def send(self, raw) -> None:
            msg = json.loads(raw) if isinstance(raw, str) else {"binary": len(raw)}
            self.messages.append(msg)
            s = self._holder[0]
            assert s is not None
            if msg.get("type") == "frame.request":
                edge = msg["data"]["max_edge"]
                w, h = edge, int(edge * 1440 / 2560)
                seq = s.ring.seq + 1
                img = _jpeg_bytes(_noisy_rgb(w, h, seed=99, scale=2), quality=90, subsampling=0)
                ts = s.clock.now() + 0.01
                loop = asyncio.get_running_loop()
                loop.call_soon(s.media, HEADER.pack(1, ts, seq) + img)
                meta = json.dumps(
                    {
                        "type": "media.frame.meta",
                        "id": f"m_{seq}",
                        "session": s.id,
                        "ts": ts,
                        "data": {"seq": seq, "width": w, "height": h, "display": 1, "scale": 2},
                    }
                )
                loop.call_soon(lambda: asyncio.create_task(s.receive(meta)))
            elif msg.get("type") == "computer.commands":
                loop = asyncio.get_running_loop()
                for item in msg["data"]["cmds"]:
                    self.executed_lines.append(item["line"])
                    if item["line"].startswith("open "):
                        s.state.update(frontmost_app="Notes", frontmost_bundle="com.apple.Notes")
                        res_item = {
                            "cmd_id": item["cmd_id"],
                            "ok": True,
                            "observed": {
                                "via": "workspace",
                                "open": "app",
                                "opened_app": "Notes",
                                "opened_bundle": "com.apple.Notes",
                            },
                        }
                    else:
                        res_item = {"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}
                    res = json.dumps({"type": "computer.command.results", "data": {"results": [res_item]}})
                    await s.receive(res)
                # Push a visibly changed post-click frame strictly after command acknowledgement.
                seq = s.ring.seq + 1
                changed = _jpeg_bytes(Image.new("RGB", (2048, 1152), (10, 220, 30)), quality=80, subsampling=2)

                async def _push_changed(next_seq: int = seq, payload: bytes = changed) -> None:
                    await asyncio.sleep(0.01)
                    ts2 = s.clock.now()
                    s.media(HEADER.pack(1, ts2, next_seq) + payload)
                    meta = json.dumps(
                        {
                            "type": "media.frame.meta",
                            "id": f"m_{next_seq}",
                            "session": s.id,
                            "ts": ts2,
                            "data": {
                                "seq": next_seq,
                                "width": 2048,
                                "height": 1152,
                                "display": 1,
                                "scale": 2,
                                "changed": [[0, 0, 2048, 1152]],
                            },
                        }
                    )
                    await s.receive(meta)

                loop.create_task(_push_changed())

    async def run():
        holder: list[Session | None] = [None]
        ws = _FakeWS(holder)
        cfg = Config(stt="none", live_silence_ms=650)
        s = Session(cfg, ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.add("frame.inspect")
        adapter = _RecordingRealtimeAdapter(monkeypatch, ["inspect 670 631\n", "click 503 496\n", "done 已点击驳回\n"])
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=4,
            enable_roi_guard=False,
        )
        assert agent._hosted is False
        s.live = agent
        await agent.start()
        init_jpg = _jpeg_bytes(_noisy_rgb(1280, 720, seed=3, scale=2), quality=90, subsampling=0)
        s.media(HEADER.pack(1, 0.1, 1) + init_jpg)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1280, "height": 720, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "点击 ORD-88426 的驳回按钮", text_input=True)
        await agent.close()
        return ws, adapter, agent

    ws, adapter, agent = asyncio.run(run())
    assert len(adapter.frames) == 3

    # Every frame sent in Direct mode stays strictly under the 256 KiB WS ceiling.
    for fr in adapter.frames:
        assert len(fr.jpeg) <= REALTIME_MAX_IMAGE_BYTES
        assert fr.wire_json_bytes < 262_144

    # Step 2 is the focused ROI crop centered on (670, 631) of the 2048x1152 hires capture.
    roi_frame = adapter.frames[1]
    assert roi_frame.tier == "inspect"
    assert roi_frame.crop_box is not None
    assert roi_frame.tiles <= ROI_CROP_TOKEN_BUDGET
    assert "局部高清聚焦视图" in adapter.texts[1]
    assert "cursor=(" not in adapter.texts[1]

    # Downstream client received full-screen pixel coords for global (671, 629) on 2048x1152!
    expected_px_x = round(671 * 2048 / 1000.0)
    expected_px_y = round(629 * 1152 / 1000.0)
    assert ws.executed_lines == [f"click {expected_px_x} {expected_px_y}"]
    # Action history and archived turn reply both record canonical global coords, never crop-local `503 496`.
    assert any("click 671 629" in act for act in agent.context._live_actions)
    assert not any("503 496" in act for act in agent.context._live_actions)
    assert any("click 671 629" in t.assistant_text for t in agent.context._window_turns)
    assert not any("503 496" in t.assistant_text for t in agent.context._window_turns)

    # Step 3 cleanly reset crop_box back to full-screen.
    assert adapter.frames[2].crop_box is None

    # Diagnostic trace emitted sanitized wire_b and roi=1 observability fields.
    err_lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("agent.trace ")]
    assert any("wire_b=" in ln and "roi=1" in ln for ln in err_lines)
    for ln in err_lines:
        assert sanitize_agent_trace_line(ln) is not None


def test_qwen_direct_streaming_overlay_preview_remaps_crop_coords():
    """Streaming `draw_ink` preview during a cropped ROI turn remaps coords to full-screen before emitting."""
    emitted: list[dict] = []

    class _CapWS:
        async def send(self, raw) -> None:
            emitted.append(json.loads(raw))

    async def run():
        cfg = Config(stt="none", live_silence_ms=650)
        s = Session(cfg, _CapWS())
        s.mode = "drive"
        agent = QwenDirectLiveAgent(s, adapter=_NoopAdapter(), stream_dsl_deltas=True)
        raw_frame = Frame(seq=1, t=1.0, jpeg=b"\xff\xd8\xff\xd9", width=2560, height=1440)
        crop_box = compute_roi_crop_box(2560, 1440, (670, 631), crop_frac=0.45)

        await agent._handle_stream_event(StreamActionEvent("begin", 1, "draw_ink"), raw_frame, crop_box=crop_box)
        await agent._handle_stream_event(
            StreamActionEvent("delta", 1, "draw_ink", delta="0 0 1000 1000 "),
            raw_frame,
            frame_ts=1.0,
            crop_box=crop_box,
        )

    asyncio.run(run())
    draws = [m for m in emitted if m.get("type") == "ink.draw"]
    assert draws, "expected remapped streaming ink.draw preview"
    p = draws[-1]["data"]["params"]
    # Local (0,0)->(1000,1000) maps to crop box corners (~1139,585)->(~2291,1233) on 2560x1440.
    assert abs(p["x1"] - 1139) <= 4 and abs(p["y1"] - 585) <= 4
    assert abs(p["x2"] - 2291) <= 4 and abs(p["y2"] - 1233) <= 4


@pytest.mark.parametrize(
    "case", ["continue", "new_goal", "new_screen", "both", "late_switch", "disconnect", "empty_ws", "revoke"]
)
def test_checkpoint_click_inspect_keeps_full_screen_even_after_reconnect(case, monkeypatch, capsys):
    from test_qwen_live_control import Client

    async def run():
        client = Client("frozen")
        s = client.session
        reconnect = case in ("disconnect", "empty_ws")
        replies = ["click 250 750", "done ok"]
        if case == "continue":
            replies.insert(1, "inspect 670 631")
        adapter = _RecordingRealtimeAdapter(monkeypatch, replies, reconnect=reconnect)
        agent = s.live = QwenDirectLiveAgent(
            s,
            adapter=adapter,
            heartbeat_s=0.05,
            max_steps=1,
            max_observe_steps=2,
            enable_roi_guard=False,
            db_path=":memory:",
        )

        async def show(seq, color, width=1280, height=720):
            jpg = _jpeg_bytes(Image.new("RGB", (width, height), color), quality=85)
            s.media(HEADER.pack(1, float(seq), seq) + jpg)
            await s.receive(
                json.dumps(
                    {
                        "type": "media.frame.meta",
                        "id": f"m_{seq}",
                        "session": s.id,
                        "ts": float(seq),
                        "data": {"seq": seq, "width": width, "height": height, "display": 1, "scale": 2},
                    }
                )
            )

        await agent.start()
        try:
            await show(1, (30, 40, 50))
            await agent._run_utterance(None, "点击左下角按钮", text_input=True)
            assert client.commands == ["click 320 540"]
            assert agent.stats["checkpoint_pauses"] == 1
            if case == "revoke":
                agent.revoke_memory()
                assert agent._inspect_next_turn is None
                return adapter.frames, adapter.texts
            if reconnect:
                await adapter.disconnect_idle()
                if case == "empty_ws":
                    await adapter.open(agent.context.system_prompt)
            if case in ("new_screen", "both"):
                await show(2, (220, 220, 220))
            if case == "late_switch":
                s.capabilities.add("frame.inspect")
                emit = s.emit

                async def switch_on_inspect(kind, **data):
                    await emit(kind, **data)
                    if kind == "frame.request":
                        await show(2, (220, 220, 220), 2048, 1152)

                s.emit = switch_on_inspect
            prompt = "算了，帮我点右上角设置" if case in ("new_goal", "both") else "继续"
            await agent._run_utterance(None, prompt, text_input=True)
            return adapter.frames, adapter.texts
        finally:
            await agent.close()

    frames, texts = asyncio.run(run())
    assert frames[0].tier == "cruise" and frames[0].crop_box is None
    if case == "revoke":
        return
    if case in ("continue", "disconnect", "empty_ws"):
        assert frames[1].tier == "inspect" and frames[1].crop_box is None
        assert any(
            "inspect_src=click_loop" in line and "roi=1" not in line for line in capsys.readouterr().err.splitlines()
        )
        if case == "continue":
            assert frames[2].tier == "inspect" and frames[2].crop_box == compute_roi_crop_box(1280, 720, (670, 631))
            assert frames[2].tiles <= ROI_CROP_TOKEN_BUDGET
    else:
        if case == "late_switch":
            assert frames[1].seq == 2
        assert frames[1].crop_box is None
        assert frames[1].tier == "cruise"
        assert "上一轮整屏画面仍在会话上下文中" not in texts[1]


def test_oscillation_keeps_full_screen_for_another_route(monkeypatch):
    import brain_host
    from test_progress_driven_autonomy import _distinct_jpeg, _new_session, _SteppingWS

    brain_host.as_brain_host(monkeypatch, "macos")

    async def run():
        ws = _SteppingWS(lambda step, _line: _distinct_jpeg(step % 2))
        s = _new_session(ws)
        adapter = _RecordingRealtimeAdapter(monkeypatch, ["click 200 200", "click 400 200", "done ok"])
        agent = s.live = QwenDirectLiveAgent(s, adapter=adapter, db_path=":memory:")
        await agent.start()
        try:
            await agent._run_utterance(None, "找到导出报表页面", text_input=True)
            assert "震荡" in adapter.texts[2] and "请切高清" not in adapter.texts[2]
            assert adapter.frames[2].tier == "inspect" and adapter.frames[2].crop_box is None
        finally:
            await agent.close()

    asyncio.run(run())


def test_qwen_duplex_preview_and_legacy_qwen_backend_cap_oversize_frames():
    oversize_jpg = _jpeg_bytes(_noisy_rgb(1600, 960, seed=19, scale=2), quality=95, subsampling=0)
    assert len(oversize_jpg) > REALTIME_MAX_IMAGE_BYTES

    # 1. Legacy QwenOmniBackend.send_frame caps oversize JPEG
    sent: list[dict] = []

    class _FakeQwen(QwenOmniBackend):
        def __init__(self):
            self.frames_sent = 0

        async def _send(self, event: dict) -> None:
            sent.append(event)

    async def run_legacy():
        backend = _FakeQwen()
        big = Frame(seq=1, t=1.0, jpeg=oversize_jpg, width=1600, height=960)
        await backend.send_frame(big)
        assert len(sent) == 1
        assert len(base64.b64decode(sent[0]["image"])) <= REALTIME_MAX_IMAGE_BYTES
        assert len(json.dumps(sent[0])) < 262_144

    asyncio.run(run_legacy())

    # 2. QwenDuplex.preview passes max_bytes=REALTIME_MAX_IMAGE_BYTES to scale_frame
    captured: list[ScaledFrame] = []

    class _FakeTransport:
        async def commit(self, epoch, uid, *, audio_pcm, frame, on_delta):
            captured.append(frame)

    async def run_duplex():
        from test_qwen_live_control import speech_gate

        cfg = Config(stt="none", live_silence_ms=650)
        s = Session(cfg, AsyncMock())
        agent = QwenDirectLiveAgent(s, adapter=_NoopAdapter())
        s.media(HEADER.pack(1, 1.0, 1) + oversize_jpg)
        duplex = QwenDuplex(agent, _FakeTransport(), speech_gate(), None)
        duplex.transport = _FakeTransport()
        speech = type(
            "S",
            (),
            {
                "key": (1, "1"),
                "frame": None,
                "preview": None,
                "eou": type("E", (), {"pcm_buf": bytearray(b"\x00" * 640), "hold_mutating_action": lambda *_: False})(),
            },
        )()
        duplex.preview(speech)
        assert speech.preview is not None
        await speech.preview
        assert len(captured) == 1
        assert len(captured[0].jpeg) <= REALTIME_MAX_IMAGE_BYTES
        assert captured[0].wire_json_bytes < 262_144

    asyncio.run(run_duplex())


def test_agent_trace_sanitizes_new_image_observability_keys():
    # Realistic full ev=step trace with every observability, token, and error field must not truncate.
    line = format_agent_trace(
        agent="stardive",
        sid="a1b2c3d4",
        turn=1,
        step=2,
        idx=1,
        ev="step",
        **{"in": "voice"},
        mode="drive",
        tier="inspect",
        inspect_src="model",
        hires="ok",
        src="2048x1280",
        sent="1024x640",
        tiles=640,
        roi=1,
        downgraded=1,
        wire_b=196210,
        verbs=["click"],
        ctrl="failed",
        rcpt=["effect_unknown"],
        err="realtime_timeout",
        ttft_ms=526,
        dur_ms=1380,
        in_tok=1216,
        out_tok=12,
        img_tok=640,
        cache_tok=600,
        jpeg_q=89,
        jpeg_sub=0,
    )
    for token in (
        "roi=1",
        "downgraded=1",
        "wire_b=196210",
        "err=realtime_timeout",
        "in_tok=1216",
        "out_tok=12",
        "img_tok=640",
        "cache_tok=600",
        "jpeg_q=89",
        "jpeg_sub=0",
    ):
        assert token in line, f"missing {token} in {line}"
    assert sanitize_agent_trace_line(line) == line
    # Bools must still be rejected for integer keys.
    bad = format_agent_trace(agent="stardive", sid="a1b2c3d4", ev="step", downgraded=True, roi=True)
    assert "downgraded=" not in bad and "roi=" not in bad


def test_adaptive_1to1_and_wide_strip_padded_bbox_region_norm():
    from freefall.stardive.vision import (
        compute_adaptive_1to1_region_norm,
        compute_padded_bbox_region_norm,
    )

    # 1) Adaptive 1:1 single-point regions scale across 4K / 3K / 1080p and clamp corners.
    r4k = compute_adaptive_1to1_region_norm(3840, 2160, (500, 500))
    r3k = compute_adaptive_1to1_region_norm(3024, 1964, (500, 500))
    r1080 = compute_adaptive_1to1_region_norm(1920, 1080, (500, 500))
    assert r4k[2] < r3k[2] < r1080[2]
    assert 250 <= r4k[2] <= 320 and 250 <= r4k[3] <= 320
    assert 300 <= r3k[2] <= 360 and 300 <= r3k[3] <= 360
    assert 500 <= r1080[2] <= 580 and 500 <= r1080[3] <= 580

    # Corner clamping preserves full region span without collapsing to a sliver.
    tl = compute_adaptive_1to1_region_norm(3024, 1964, (0, 0))
    br = compute_adaptive_1to1_region_norm(3024, 1964, (1000, 1000))
    assert tl[0] == 0 and tl[1] == 0 and tl[2] == r3k[2] and tl[3] == r3k[3]
    assert br[0] + br[2] == 1000 and br[1] + br[3] == 1000 and br[2] == r3k[2] and br[3] == r3k[3]

    # Small window respects physical min floor (~448x288).
    r_small = compute_adaptive_1to1_region_norm(600, 400, (500, 500))
    assert r_small[2] * 600 / 1000.0 >= 445 and r_small[3] * 400 / 1000.0 >= 285

    # 2) Padded bbox enforces physical minimum on tiny icons.
    icon = compute_padded_bbox_region_norm(3840, 2160, (850, 60, 30, 30))
    assert icon[0] <= 850 and icon[0] + icon[2] >= 880
    assert icon[1] <= 60 and icon[1] + icon[3] >= 90
    assert icon[2] * 3840 / 1000.0 >= 445 and icon[3] * 2160 / 1000.0 >= 285

    # 3) Wide 4K table strip guardrail: keeps full horizontal span (row ID + action button)
    # without capping width at 55% or inflating height into a bloated square.
    strip = compute_padded_bbox_region_norm(3840, 2160, (120, 420, 580, 50))
    assert strip[0] <= 120 and strip[0] + strip[2] >= 700
    assert strip[1] <= 420 and strip[1] + strip[3] >= 470
    assert strip[2] >= 600, f"expected wide horizontal strip preserved, got {strip}"
    strip_px_w = strip[2] * 3840 / 1000.0
    strip_px_h = strip[3] * 2160 / 1000.0
    assert 2.0 <= strip_px_w / strip_px_h <= 4.6


def test_remap_dsl_command_from_crop_region_covers_all_verbs_and_4arg_inspect():
    from freefall.stardive.vision import (
        map_crop_region_norm_to_global_norm,
        remap_dsl_command_from_crop_region,
    )

    crop_region = (333.33, 250.0, 333.34, 326.0)
    gx, gy = map_crop_region_norm_to_global_norm(500, 500, crop_region)
    assert gx == 500 and gy == 413

    click_cmd = remap_dsl_command_from_crop_region(
        ActionCommand("click", {"x": 500, "y": 500}, raw="click 500 500"),
        crop_region,
        3024,
        1964,
    )
    assert click_cmd.args == {"x": 500, "y": 413} and click_cmd.raw == "click 500 413"

    # Nested 4-arg inspect inside an ROI remaps cleanly to global box and updates raw!
    nested_box = remap_dsl_command_from_crop_region(
        ActionCommand("inspect", {"x": 200, "y": 250, "w": 600, "h": 500}, raw="inspect 200 250 600 500"),
        crop_region,
        3024,
        1964,
    )
    assert nested_box.args == {"x": 400, "y": 332, "w": 200, "h": 163}
    assert nested_box.raw == "inspect 400 332 200 163"

    nested_pt = remap_dsl_command_from_crop_region(
        ActionCommand("inspect", {"x": 500, "y": 500}, raw="inspect 500 500"),
        crop_region,
        3024,
        1964,
    )
    assert nested_pt.args == {"x": 500, "y": 413} and nested_pt.raw == "inspect 500 413"

    bare = ActionCommand("inspect", {}, raw="inspect")
    assert remap_dsl_command_from_crop_region(bare, crop_region, 3024, 1964) is bare

    drag = remap_dsl_command_from_crop_region(
        ActionCommand("drag", {"x1": 0, "y1": 0, "x2": 1000, "y2": 1000}, raw="drag 0 0 1000 1000"),
        crop_region,
        3024,
        1964,
    )
    assert drag.args == {"x1": 333, "y1": 250, "x2": 667, "y2": 576}

    copy_cmd = remap_dsl_command_from_crop_region(
        ActionCommand("copy", {"x": 100, "y": 200, "w": 300, "h": 400}, raw="copy 100 200 300 400"),
        crop_region,
        3024,
        1964,
    )
    assert copy_cmd.args == {"x": 367, "y": 315, "w": 100, "h": 130}


def test_session_media_frame_meta_routes_crop_region_to_roi_ring_without_polluting_fullscreen_ring():
    async def run():
        s = Session(Config(stt="none"), AsyncMock())
        s.desktop = object()
        s.mapping_floor = 1

        full_jpg = _jpeg_bytes(Image.new("RGB", (1280, 720), (30, 40, 50)), quality=85)
        s.media(HEADER.pack(1, 1.0, 1) + full_jpg)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 1.0,
                    "data": {"seq": 1, "width": 1280, "height": 720, "display": 1, "scale": 2, "mapping_floor": 1},
                }
            )
        )
        assert s.ring.newest() is not None and s.ring.newest().seq == 1
        changes_before = s.ring.changes

        # Native ROI frame arrives as binary JPEG seq=2 followed by media.frame.meta with crop_region.
        roi_jpg = _jpeg_bytes(Image.new("RGB", (1004, 652), (200, 180, 160)), quality=90)
        s.media(HEADER.pack(1, 1.1, 2) + roi_jpg)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_2",
                    "session": s.id,
                    "ts": 1.1,
                    "data": {
                        "seq": 2,
                        "width": 1004,
                        "height": 652,
                        "display": 1,
                        "scale": 2,
                        "captured": 1.08,
                        "crop_region": [333.0, 250.0, 332.0, 332.0],
                    },
                }
            )
        )

        # Full-screen ring is completely unpolluted; monotonic seq high-water mark stays 2.
        assert s.ring.newest() is not None and s.ring.newest().seq == 1
        assert s.ring.seq == 2
        assert s.ring.changes == changes_before
        assert s.mapping_floor == 1
        assert s._validated_jpeg == (full_jpg, 1280, 720)

        # Dedicated roi_ring received the validated ROI frame with float crop_region.
        roi = s.roi_ring.newest()
        assert roi is not None and roi.seq == 2
        assert roi.meta["crop_region"] == [333.0, 250.0, 332.0, 332.0]
        assert roi.meta["meta_received"] is True
        assert roi.meta["captured"] == 1.08

        # Subsequent full-screen frame seq=3 enters self.ring cleanly.
        full2_jpg = _jpeg_bytes(Image.new("RGB", (1280, 720), (40, 50, 60)), quality=85)
        s.media(HEADER.pack(1, 1.2, 3) + full2_jpg)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_3",
                    "session": s.id,
                    "ts": 1.2,
                    "data": {"seq": 3, "width": 1280, "height": 720, "display": 1, "scale": 2, "mapping_floor": 3},
                }
            )
        )
        assert s.ring.newest() is not None and s.ring.newest().seq == 3

        # Malformed crop_region is rejected AND dropped from self.ring so it cannot pose as full screen.
        bad_jpg = _jpeg_bytes(Image.new("RGB", (640, 400), (250, 0, 0)), quality=85)
        s.media(HEADER.pack(1, 1.3, 4) + bad_jpg)
        with pytest.raises(ValueError, match="invalid frame metadata"):
            await s.receive(
                json.dumps(
                    {
                        "type": "media.frame.meta",
                        "id": "m_4",
                        "session": s.id,
                        "ts": 1.3,
                        "data": {
                            "seq": 4,
                            "width": 640,
                            "height": 400,
                            "display": 1,
                            "crop_region": [900, 0, 200, 100],
                        },
                    }
                )
            )
        assert s.ring.newest() is not None and s.ring.newest().seq == 3
        assert s.roi_ring.newest() is not None and s.roi_ring.newest().seq == 2

    asyncio.run(run())


def test_qwen_direct_native_roi_closed_loop_4arg_box_auto_focus_and_fallback(capsys, monkeypatch):
    """End-to-end offline verification of PR 4 native ROI closed loop:
    1) Client advertising `frame.inspect.region` receives `frame.request` with padded wide-strip `region`.
    2) Client replies with native ROI JPEG + authoritative `crop_region` (slightly adjusted by client alignment);
       `s.ring` stays full-screen while `s.roi_ring` delivers the ROI frame.
    3) Model click on ROI is remapped using client's authoritative `crop_region` to full-screen coords.
    4) Bare `inspect` clears ROI and requests full-screen `frame.request` without `region`.
    5) Click with `dispatched_no_visual_change` on a `frame.inspect.region` client auto-triggers adaptive 1:1 ROI focus.
    6) Fallback client without `frame.inspect.region` still supports 4-arg `inspect X Y W H` via server-side crop.
    """

    class _NativeROIWS:
        def __init__(self, holder: list[Session | None], *, native_roi: bool = True, change_on_click: bool = True):
            self._holder = holder
            self.native_roi = native_roi
            self.change_on_click = change_on_click
            self.requests: list[dict] = []
            self.executed_lines: list[str] = []
            self.authoritative_crop_region = [90.0, 340.0, 620.0, 210.0]

        async def send(self, raw) -> None:
            msg = json.loads(raw) if isinstance(raw, str) else {"binary": len(raw)}
            s = self._holder[0]
            assert s is not None
            if msg.get("type") == "frame.request":
                self.requests.append(msg["data"])
                loop = asyncio.get_running_loop()
                seq = max(s.ring.seq, s.roi_ring.seq) + 1
                ts = s.clock.now() + 0.01
                if self.native_roi and "region" in msg["data"]:
                    # Native physical-pixel ROI capture (distinct dims from full-screen cruise).
                    w, h = 1568, 416
                    img = _jpeg_bytes(_noisy_rgb(w, h, seed=55, scale=2), quality=90, subsampling=0)
                    meta_data = {
                        "seq": seq,
                        "width": w,
                        "height": h,
                        "display": 1,
                        "scale": 2,
                        "captured": ts,
                        "crop_region": list(self.authoritative_crop_region),
                    }
                else:
                    edge = msg["data"]["max_edge"]
                    w, h = edge, int(round(edge * 1964 / 3024))
                    img = _jpeg_bytes(_noisy_rgb(w, h, seed=77, scale=2), quality=90, subsampling=0)
                    meta_data = {"seq": seq, "width": w, "height": h, "display": 1, "scale": 2, "captured": ts}
                loop.call_soon(s.media, HEADER.pack(1, ts, seq) + img)
                meta = json.dumps(
                    {"type": "media.frame.meta", "id": f"m_{seq}", "session": s.id, "ts": ts, "data": meta_data}
                )
                loop.call_soon(lambda: asyncio.create_task(s.receive(meta)))
            elif msg.get("type") == "computer.commands":
                loop = asyncio.get_running_loop()
                for item in msg["data"]["cmds"]:
                    self.executed_lines.append(item["line"])
                    if item["line"].startswith("open "):
                        s.state.update(frontmost_app="Notes", frontmost_bundle="com.apple.Notes")
                        res_item = {
                            "cmd_id": item["cmd_id"],
                            "ok": True,
                            "observed": {
                                "via": "workspace",
                                "open": "app",
                                "opened_app": "Notes",
                                "opened_bundle": "com.apple.Notes",
                            },
                        }
                    else:
                        res_item = {"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}
                    res = json.dumps({"type": "computer.command.results", "data": {"results": [res_item]}})
                    await s.receive(res)
                if self.change_on_click:
                    seq = max(s.ring.seq, s.roi_ring.seq) + 1
                    changed = _jpeg_bytes(Image.new("RGB", (1024, 640), (15, 210, 45)), quality=80, subsampling=2)

                    async def _push_changed(next_seq: int = seq, payload: bytes = changed) -> None:
                        await asyncio.sleep(0.01)
                        ts2 = s.clock.now()
                        s.media(HEADER.pack(1, ts2, next_seq) + payload)
                        meta = json.dumps(
                            {
                                "type": "media.frame.meta",
                                "id": f"m_{next_seq}",
                                "session": s.id,
                                "ts": ts2,
                                "data": {
                                    "seq": next_seq,
                                    "width": 1024,
                                    "height": 640,
                                    "display": 1,
                                    "scale": 2,
                                    "changed": [[0, 0, 1024, 640]],
                                },
                            }
                        )
                        await s.receive(meta)

                    loop.create_task(_push_changed())

    async def run_native():
        holder: list[Session | None] = [None]
        ws = _NativeROIWS(holder, native_roi=True, change_on_click=True)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region", "vision.tile_grid"})
        s.displays = {1: {"id": 1, "width_pt": 1512, "height_pt": 982, "scale": 2, "origin": [0, 0]}}
        adapter = _RecordingRealtimeAdapter(
            monkeypatch,
            ["inspect 150 400 500 80\n", "click 500 500\n", "inspect\n", "done 已完成\n"],
        )
        agent = QwenDirectLiveAgent(
            s, "qwen-direct:qwen3.8-omni-flash-realtime", adapter=adapter, max_steps=5, enable_roi_guard=False
        )
        s.live = agent
        await agent.start()
        init_jpg = _jpeg_bytes(_noisy_rgb(1024, 640, seed=5, scale=2), quality=85)
        s.media(HEADER.pack(1, 0.1, 1) + init_jpg)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "点击第 3 行驳回", text_input=True)
        await agent.close()
        return s, ws, adapter

    s_nat, ws_nat, ad_nat = asyncio.run(run_native())
    # First frame.request carried padded wide-strip `region`; second (bare inspect) omitted `region`.
    assert len(ws_nat.requests) == 2
    req_region = ws_nat.requests[0]["region"]
    assert len(req_region) == 4 and req_region[0] <= 150 and req_region[0] + req_region[2] >= 650
    assert "region" not in ws_nat.requests[1]
    # Authoritative client crop_region [90, 340, 620, 210] mapped local (500, 500) -> global (400, 445).
    assert ad_nat.frames[1].crop_region == (90.0, 340.0, 620.0, 210.0)
    assert ad_nat.frames[1].tiles <= ROI_CROP_TOKEN_BUDGET
    assert len(ad_nat.frames[1].jpeg) <= REALTIME_MAX_IMAGE_BYTES
    expected_px_x = round(400 * 1024 / 1000.0)
    expected_px_y = round(445 * 640 / 1000.0)
    assert ws_nat.executed_lines == [f"click {expected_px_x} {expected_px_y}"]
    # Step 3 returned cleanly to full screen (no crop_region / crop_box).
    assert ad_nat.frames[2].crop_region is None and ad_nat.frames[2].crop_box is None
    # Verify ROI frame seq=2 never polluted full-screen ring.
    assert all(f.seq != 2 for f in s_nat.ring.latest(8))

    # Case 2: Auto-focus on click `dispatched_no_visual_change` when `frame.inspect.region` is supported
    # (on a 1:1 non-downscaled cruise frame where click executes directly without pre-click confirm).
    async def run_autofocus():
        holder: list[Session | None] = [None]
        ws = _NativeROIWS(holder, native_roi=True, change_on_click=False)
        ws.authoritative_crop_region = [500.0, 400.0, 332.0, 332.0]
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 512, "height_pt": 320, "scale": 2, "origin": [0, 0]}}
        adapter = _RecordingRealtimeAdapter(monkeypatch, ["click 666 566\n", "done 已核对\n"])
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=4,
            heartbeat_s=0.1,
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        init_jpg = _jpeg_bytes(_noisy_rgb(1024, 640, seed=6, scale=2), quality=85)
        s.media(HEADER.pack(1, 0.1, 1) + init_jpg)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "点击保存按钮", text_input=True)
        await agent.close()
        return ws, adapter

    capsys.readouterr()
    ws_auto, ad_auto = asyncio.run(run_autofocus())
    assert len(ws_auto.requests) == 1 and "region" in ws_auto.requests[0]
    rx, ry, rw, rh = ws_auto.requests[0]["region"]
    assert rx <= 666 <= rx + rw and ry <= 566 <= ry + rh
    assert ad_auto.frames[1].crop_region == (500.0, 400.0, 332.0, 332.0)
    err_out = capsys.readouterr().err
    assert any("inspect_src=click_loop" in ln and "roi=1" in ln for ln in err_out.splitlines())

    # Case 3: Graceful fallback without `frame.inspect.region` still supports 4-arg `inspect X Y W H`.
    async def run_fallback():
        holder: list[Session | None] = [None]
        ws = _NativeROIWS(holder, native_roi=False, change_on_click=True)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.add("frame.inspect")
        adapter = _RecordingRealtimeAdapter(monkeypatch, ["inspect 200 300 400 200\n", "click 500 500\n", "done ok\n"])
        agent = QwenDirectLiveAgent(
            s, "qwen-direct:qwen3.8-omni-flash-realtime", adapter=adapter, max_steps=4, enable_roi_guard=False
        )
        s.live = agent
        await agent.start()
        init_jpg = _jpeg_bytes(_noisy_rgb(1280, 720, seed=9, scale=2), quality=85)
        s.media(HEADER.pack(1, 0.1, 1) + init_jpg)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1280, "height": 720, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "点击目标", text_input=True)
        await agent.close()
        return ws, adapter

    ws_fb, ad_fb = asyncio.run(run_fallback())
    assert len(ws_fb.requests) == 1 and "region" not in ws_fb.requests[0]
    assert ad_fb.frames[1].crop_box is not None and ad_fb.frames[1].crop_region is not None
    # Local (500, 500) on box centered at (400, 400) remaps right back to global ~(400, 400).
    assert len(ws_fb.executed_lines) == 1
    _, px_x, px_y = ws_fb.executed_lines[0].split()
    assert abs(int(px_x) - round(400 * 2048 / 1000.0)) <= 6
    assert abs(int(px_y) - round(400 * round(2048 * 1964 / 3024) / 1000.0)) <= 6


def test_roi_step_suppresses_conflicting_fullscreen_hints_and_global_review(monkeypatch):
    """ROI steps must never inject conflicting '切换到全屏高清大图' or global-coord review hints."""

    class _NoChangeNativeWS:
        def __init__(self, holder: list[Session | None]):
            self._holder = holder
            self.requests: list[dict] = []

        async def send(self, raw) -> None:
            msg = json.loads(raw) if isinstance(raw, str) else {"binary": len(raw)}
            s = self._holder[0]
            assert s is not None
            if msg.get("type") == "frame.request":
                self.requests.append(msg["data"])
                loop = asyncio.get_running_loop()
                seq = max(s.ring.seq, s.roi_ring.seq) + 1
                ts = s.clock.now() + 0.01
                w, h = 992, 640
                img = _jpeg_bytes(_noisy_rgb(w, h, seed=61, scale=2), quality=90, subsampling=0)
                meta_data = {
                    "seq": seq,
                    "width": w,
                    "height": h,
                    "display": 1,
                    "scale": 2,
                    "captured": ts,
                    "crop_region": [500.0, 400.0, 332.0, 332.0],
                }
                loop.call_soon(s.media, HEADER.pack(1, ts, seq) + img)
                meta = json.dumps(
                    {"type": "media.frame.meta", "id": f"m_{seq}", "session": s.id, "ts": ts, "data": meta_data}
                )
                loop.call_soon(lambda: asyncio.create_task(s.receive(meta)))
            elif msg.get("type") == "computer.commands":
                for item in msg["data"]["cmds"]:
                    res = json.dumps(
                        {
                            "type": "computer.command.results",
                            "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}]},
                        }
                    )
                    await s.receive(res)

    async def run():
        holder: list[Session | None] = [None]
        ws = _NoChangeNativeWS(holder)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 512, "height_pt": 320, "scale": 2, "origin": [0, 0]}}
        # Step 1: click -> no change (hits=1) -> auto-triggers native ROI on step 2.
        # Step 2 (roi=1): click same spot -> remaps to (666,566) (hits=2) -> step 3 exits ROI to full screen.
        # Step 3 (full screen): click (666,566) again -> hits=3 (sets zone.prompted=False!) AND auto-triggers ROI on step 4!
        # Step 4 (roi=1): progress.next_hint() fires global-coord prompt -> must be stripped on the ROI step!
        adapter = _RecordingRealtimeAdapter(
            monkeypatch,
            ["click 666 566\n", "click 500 500\n", "click 666 566\n", "done 已核对\n"],
        )
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=6,
            heartbeat_s=0.05,
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        init_jpg = _jpeg_bytes(_noisy_rgb(1024, 640, seed=13, scale=2), quality=85)
        s.media(HEADER.pack(1, 0.1, 1) + init_jpg)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "点击按钮", text_input=True)
        await agent.close()
        return adapter

    ad = asyncio.run(run())
    # Step 2 (auto-focus ROI after no-visual-change click) MUST NOT tell model to switch to full-screen!
    assert ad.frames[1].crop_region is not None
    assert "切换到全屏高清大图" not in ad.texts[1]
    assert "在整屏坐标" not in ad.texts[1]
    assert "全屏高清图" not in ad.texts[1]
    assert "局部高清聚焦" in ad.texts[1]
    # Step 4 (auto-focus ROI while click_zones has hits==3 & zone.prompted==False) must strip global-coord review lines.
    assert ad.frames[3].crop_region is not None
    assert "在整屏坐标" not in ad.texts[3]
    assert "全屏高清图" not in ad.texts[3]
    assert "切换到全屏高清大图" not in ad.texts[3]


@pytest.mark.parametrize(
    "case",
    [
        "l1_stays_across_clicks",
        "bare_inspect_exit",
        "no_change_streak_exit",
        "large_change_exit",
        "open_app_exit",
    ],
)
def test_roi_returns_to_global_overview_after_dispatched_action_and_reconfirms_next_click(case, monkeypatch):
    """Model-controlled L1 stay (`roi-model-controlled-stay-and-gates`):
    - Normal clicks inside L1 stay in L1 across consecutive actions without forced L0 bounce.
    - Bare `inspect` explicitly exits L1 back to full screen.
    - Repeated zero-visual-change streak (>2), massive full-screen change (>=35%), or `open`
      app switch safely exit L1 back to L0 full-screen overview.
    """

    class _GlobalFirstPanelWS:
        def __init__(self, holder: list[Session | None], behavior: str):
            self._holder = holder
            self.behavior = behavior
            self.requests: list[dict] = []
            self.executed_lines: list[str] = []
            self.click_count = 0
            self.base_img = Image.new("RGB", (1024, 640), (32, 36, 44))

        async def send(self, raw) -> None:
            msg = json.loads(raw) if isinstance(raw, str) else {"binary": len(raw)}
            s = self._holder[0]
            assert s is not None
            if msg.get("type") == "frame.request":
                self.requests.append(msg["data"])
                loop = asyncio.get_running_loop()
                seq = max(s.ring.seq, s.roi_ring.seq) + 1
                ts = s.clock.now() + 0.01
                if "region" in msg["data"]:
                    reg = [float(v) for v in msg["data"]["region"]]
                    img = _jpeg_bytes(_noisy_rgb(992, 640, seed=40 + seq, scale=2), quality=90, subsampling=0)
                    meta_data = {
                        "seq": seq,
                        "width": 992,
                        "height": 640,
                        "display": 1,
                        "scale": 2,
                        "captured": ts,
                        "crop_region": reg,
                    }
                else:
                    edge = msg["data"]["max_edge"]
                    w, h = edge, int(round(edge * 640 / 1024))
                    img = _jpeg_bytes(_noisy_rgb(w, h, seed=70 + seq, scale=2), quality=90, subsampling=0)
                    meta_data = {"seq": seq, "width": w, "height": h, "display": 1, "scale": 2, "captured": ts}
                loop.call_soon(s.media, HEADER.pack(1, ts, seq) + img)
                meta = json.dumps(
                    {"type": "media.frame.meta", "id": f"m_{seq}", "session": s.id, "ts": ts, "data": meta_data}
                )
                loop.call_soon(lambda: asyncio.create_task(s.receive(meta)))
            elif msg.get("type") == "computer.commands":
                loop = asyncio.get_running_loop()
                for item in msg["data"]["cmds"]:
                    self.executed_lines.append(item["line"])
                    if item["line"].startswith("open "):
                        s.state.update(frontmost_app="Notes", frontmost_bundle="com.apple.Notes")
                        res_item = {
                            "cmd_id": item["cmd_id"],
                            "ok": True,
                            "observed": {
                                "via": "workspace",
                                "open": "app",
                                "opened_app": "Notes",
                                "opened_bundle": "com.apple.Notes",
                            },
                        }
                    else:
                        res_item = {"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}
                    res = json.dumps({"type": "computer.command.results", "data": {"results": [res_item]}})
                    await s.receive(res)
                self.click_count += 1
                if self.behavior == "no_change":
                    return
                seq = max(s.ring.seq, s.roi_ring.seq) + 1
                if self.behavior == "large_change":
                    next_img = Image.new("RGB", (1024, 640), (220, 40, 200))
                    changed_rect = [[0, 0, 1024, 640]]
                else:
                    # Small local panel update (~9 tiles / ~1.5% of screen << 35%).
                    next_img = self.base_img.copy()
                    dr = ImageDraw.Draw(next_img)
                    x0 = 120 + (self.click_count - 1) * 72
                    dr.rectangle([x0, 220, x0 + 68, 320], fill=(235, 240, 245))
                    self.base_img = next_img
                    changed_rect = [[x0, 220, 68, 100]]
                payload = _jpeg_bytes(next_img, quality=85, subsampling=2)

                async def _push_after(next_seq: int = seq, data: bytes = payload, rect=changed_rect) -> None:
                    await asyncio.sleep(0.01)
                    ts2 = s.clock.now()
                    s.media(HEADER.pack(1, ts2, next_seq) + data)
                    meta = json.dumps(
                        {
                            "type": "media.frame.meta",
                            "id": f"m_{next_seq}",
                            "session": s.id,
                            "ts": ts2,
                            "data": {
                                "seq": next_seq,
                                "width": 1024,
                                "height": 640,
                                "display": 1,
                                "scale": 2,
                                "changed": rect,
                            },
                        }
                    )
                    await s.receive(meta)

                loop.create_task(_push_after())

    if case == "l1_stays_across_clicks":
        behavior = "small_change"
        replies = [
            "inspect 150 400 300 200\n",
            "click 200 300\n",
            "click 420 500\n",
            "click 500 500\n",
            "done 结果是 7\n",
        ]
        max_steps = 8
    elif case == "bare_inspect_exit":
        behavior = "small_change"
        replies = ["inspect 150 400 300 200\n", "inspect\n", "done ok\n"]
        max_steps = 5
    elif case == "no_change_streak_exit":
        behavior = "no_change"
        # 1st & 2nd zero-change clicks stay in L1 (streak 1, 2 <= 2); 3rd exits back to L0.
        replies = [
            "inspect 150 400 300 200\n",
            "click 200 300\n",
            "click 420 500\n",
            "click 650 700\n",
            "done ok\n",
            "done verified\n",
        ]
        max_steps = 8
    elif case == "large_change_exit":
        behavior = "large_change"
        replies = ["inspect 150 400 300 200\n", "click 200 300\n", "done ok\n", "done verified\n"]
        max_steps = 6
    else:  # open_app_exit
        behavior = "small_change"
        replies = ["inspect 150 400 300 200\n", "open Notes\n", "done ok\n"]
        max_steps = 5

    async def run():
        holder: list[Session | None] = [None]
        ws = _GlobalFirstPanelWS(holder, behavior)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        if case == "open_app_exit":
            import brain_host

            brain_host.as_brain_host(monkeypatch, "macos")
            s.local = False
            s.platform = "macos"
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 1512, "height_pt": 982, "scale": 2, "origin": [0, 0]}}
        adapter = _RecordingRealtimeAdapter(monkeypatch, replies)
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=max_steps,
            heartbeat_s=0.05,
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        init_jpg = _jpeg_bytes(ws.base_img, quality=85)
        s.media(HEADER.pack(1, 0.1, 1) + init_jpg)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "在小面板连续点击按钮", text_input=True)
        await agent.close()
        return ws, adapter

    ws, ad = asyncio.run(run())
    if case == "l1_stays_across_clicks":
        # All 3 clicks execute directly inside L1 without popping back to blurry L0!
        assert len(ws.executed_lines) == 3
        assert len(ws.requests) == 4 and all("region" in req for req in ws.requests)
        assert [f.crop_region is not None for f in ad.frames] == [False, True, True, True, True]
        assert "继续驻留" in ad.texts[2]
        assert all("已恢复整屏视图" not in t for t in ad.texts)
    elif case == "bare_inspect_exit":
        assert len(ws.requests) == 2
        assert "region" in ws.requests[0]
        assert "region" not in ws.requests[1]
        assert ad.frames[1].crop_region is not None
        assert ad.frames[2].crop_region is None
        assert "已恢复整屏视图" in ad.texts[2]
    elif case == "no_change_streak_exit":
        # Stays in L1 for clicks 1 & 2, exits to full-screen overview on 3rd consecutive no-change click!
        assert [f.crop_region is not None for f in ad.frames[:5]] == [False, True, True, True, False]
        assert "已恢复整屏视图" in ad.texts[4]
    elif case == "large_change_exit":
        # Large full-screen change hard-resets to L0 (no sticky ROI request) and clears stale ROI
        # so the 1-shot done verification pulls full-screen high-res (no region)!
        assert "region" in ws.requests[0]
        assert len(ws.requests) == 2 and "region" not in ws.requests[1]
        assert ad.frames[1].crop_region is not None
        assert ad.frames[2].crop_region is None
        assert "已恢复整屏视图" in ad.texts[2]
        assert "高清核验" in ad.texts[3]
    else:  # open_app_exit
        assert len(ws.requests) == 1 and "region" in ws.requests[0]
        assert ad.frames[1].crop_region is not None
        assert ad.frames[2].crop_region is None
        assert "已恢复整屏视图" in ad.texts[2]


def test_small_roi_mutated_click_resets_stall_score_and_prevents_false_stuck(monkeypatch):
    """A genuine first-hit tiny local click update (< 5 full-screen tiles, detected via roi.mutated)
    must signal local progress so progress.evaluate_step resets stall_score=0
    instead of falsely tripping err=stuck on the very next no-visual-change click.
    """

    class _TinyMutateWS:
        def __init__(self, holder: list[Session | None]):
            self._holder = holder
            self.click_idx = 0
            self.base_img = Image.new("RGB", (1024, 640), (32, 36, 44))

        async def send(self, raw) -> None:
            msg = json.loads(raw) if isinstance(raw, str) else {"binary": len(raw)}
            s = self._holder[0]
            assert s is not None
            if msg.get("type") == "frame.request":
                loop = asyncio.get_running_loop()
                seq = max(s.ring.seq, s.roi_ring.seq) + 1
                ts = s.clock.now() + 0.01
                reg = [float(v) for v in msg["data"]["region"]] if "region" in msg["data"] else None
                w, h = (992, 640) if reg else (1024, 640)
                img = _jpeg_bytes(_noisy_rgb(w, h, seed=88 + seq, scale=2), quality=90, subsampling=0)
                meta_data = {"seq": seq, "width": w, "height": h, "display": 1, "scale": 2, "captured": ts}
                if reg:
                    meta_data["crop_region"] = reg
                loop.call_soon(s.media, HEADER.pack(1, ts, seq) + img)
                meta = json.dumps(
                    {"type": "media.frame.meta", "id": f"m_{seq}", "session": s.id, "ts": ts, "data": meta_data}
                )
                loop.call_soon(lambda: asyncio.create_task(s.receive(meta)))
            elif msg.get("type") == "computer.commands":
                loop = asyncio.get_running_loop()
                for item in msg["data"]["cmds"]:
                    res = json.dumps(
                        {
                            "type": "computer.command.results",
                            "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}]},
                        }
                    )
                    await s.receive(res)
                self.click_idx += 1
                # Clicks 1-3: no change (accumulates stall_score=3.0).
                # Click 4: tiny 24x24 mutation RIGHT AT the actual clicked pixel (px, py) -> <5 full-screen tiles,
                #          detected via roi.mutated -> MUST set verified_local_pixel_diff=True and reset stall_score=0!
                # Click 5: no change (e.g. operator key) -> stall_score should be 1.0, NOT 5.0 (err=stuck)!
                if self.click_idx == 4:
                    parts = msg["data"]["cmds"][-1]["line"].split()
                    px, py = int(parts[1]), int(parts[2])
                    seq = max(s.ring.seq, s.roi_ring.seq) + 1
                    next_img = self.base_img.copy()
                    dr = ImageDraw.Draw(next_img)
                    x0, y0 = max(0, px - 8), max(0, py - 6)
                    x1, y1 = min(1023, px + 8), min(639, py + 6)
                    dr.rectangle([x0, y0, x1, y1], fill=(240, 240, 240))
                    self.base_img = next_img
                    payload = _jpeg_bytes(next_img, quality=85, subsampling=2)

                    async def _push_tiny(
                        next_seq: int = seq, data: bytes = payload, rect=(x0, y0, x1 - x0, y1 - y0)
                    ) -> None:
                        await asyncio.sleep(0.01)
                        ts2 = s.clock.now()
                        s.media(HEADER.pack(1, ts2, next_seq) + data)
                        meta = json.dumps(
                            {
                                "type": "media.frame.meta",
                                "id": f"m_{next_seq}",
                                "session": s.id,
                                "ts": ts2,
                                "data": {
                                    "seq": next_seq,
                                    "width": 1024,
                                    "height": 640,
                                    "display": 1,
                                    "scale": 2,
                                    "changed": [list(rect)],
                                },
                            }
                        )
                        await s.receive(meta)

                    loop.create_task(_push_tiny())

    async def run():
        holder: list[Session | None] = [None]
        ws = _TinyMutateWS(holder)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 512, "height_pt": 320, "scale": 2, "origin": [0, 0]}}
        # Clicks 1-3 miss at distinct coords (stall=3.0); click 4 hits at (500,500) with tiny 24x24 mutation;
        # click 5 has no visual change -> must NOT halt as stuck, allowing click 6 / done to complete!
        adapter = _RecordingRealtimeAdapter(
            monkeypatch,
            [
                "click 100 100\n",
                "click 900 100\n",
                "click 100 900\n",
                "click 500 500\n",
                "click 700 700\n",
                "done 计算完成\n",
            ],
        )
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=10,
            stall_limit=4.5,
            heartbeat_s=0.05,
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        init_jpg = _jpeg_bytes(ws.base_img, quality=85)
        s.media(HEADER.pack(1, 0.1, 1) + init_jpg)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "连续点击小面板", text_input=True)
        await agent.close()
        return agent, adapter

    agent, ad = asyncio.run(run())
    assert agent.stats["stall_halts"] == 0, "tiny roi.mutated click must reset stall_score instead of tripping stuck"
    assert len(ad.frames) == 6


def test_request_roi_frame_refreshes_anchor_and_sticky_roi_survives_transient_stale_target(monkeypatch):
    """_request_roi_frame must upgrade anchor to any newer same-geometry full-surface frame
    that landed during the ROI snapshot RTT, and a single transient stale_target inside
    sticky ROI must retry once in the same ROI instead of kicking back to blurry cruise.
    """
    from freefall.server.session import Session

    class _AnchorAndStaleWS:
        def __init__(self, holder: list[Session | None]) -> None:
            self._holder = holder
            self.requests: list[dict] = []
            self.cmd_frame_seqs: list[int | None] = []
            self.click_count = 0

        async def send(self, raw) -> None:
            msg = json.loads(raw) if isinstance(raw, str) else {"binary": len(raw)}
            s = self._holder[0]
            assert s is not None
            if msg.get("type") == "frame.request":
                self.requests.append(msg["data"])
                loop = asyncio.get_running_loop()
                # On request #1, simulate a newer full-surface frame (seq+1) arriving right
                # before the ROI snapshot (seq+2) completes (e.g. button highlight fading out).
                if len(self.requests) == 1:
                    full_seq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts_full = s.clock.now() + 0.005
                    full_img = _jpeg_bytes(_noisy_rgb(1024, 640, seed=41, scale=2), quality=85)
                    loop.call_soon(s.media, HEADER.pack(1, ts_full, full_seq) + full_img)
                    full_meta = json.dumps(
                        {
                            "type": "media.frame.meta",
                            "id": f"m_{full_seq}",
                            "session": s.id,
                            "ts": ts_full,
                            "data": {"seq": full_seq, "width": 1024, "height": 640, "display": 1, "scale": 2},
                        }
                    )
                    loop.call_soon(lambda m=full_meta: asyncio.create_task(s.receive(m)))

                    async def _push_roi() -> None:
                        await asyncio.sleep(0.015)
                        roi_seq = max(s.ring.seq, s.roi_ring.seq) + 1
                        ts_roi = s.clock.now() + 0.01
                        roi_img = _jpeg_bytes(_noisy_rgb(992, 640, seed=42, scale=2), quality=90, subsampling=0)
                        s.media(HEADER.pack(1, ts_roi, roi_seq) + roi_img)
                        reg = [float(v) for v in msg["data"]["region"]]
                        await s.receive(
                            json.dumps(
                                {
                                    "type": "media.frame.meta",
                                    "id": f"m_{roi_seq}",
                                    "session": s.id,
                                    "ts": ts_roi,
                                    "data": {
                                        "seq": roi_seq,
                                        "width": 992,
                                        "height": 640,
                                        "display": 1,
                                        "scale": 2,
                                        "crop_region": reg,
                                    },
                                }
                            )
                        )

                    loop.create_task(_push_roi())
                else:
                    roi_seq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts_roi = s.clock.now() + 0.01
                    roi_img = _jpeg_bytes(_noisy_rgb(992, 640, seed=50 + roi_seq, scale=2), quality=90, subsampling=0)
                    reg = [float(v) for v in msg["data"]["region"]]
                    loop.call_soon(s.media, HEADER.pack(1, ts_roi, roi_seq) + roi_img)
                    roi_meta = json.dumps(
                        {
                            "type": "media.frame.meta",
                            "id": f"m_{roi_seq}",
                            "session": s.id,
                            "ts": ts_roi,
                            "data": {
                                "seq": roi_seq,
                                "width": 992,
                                "height": 640,
                                "display": 1,
                                "scale": 2,
                                "crop_region": reg,
                            },
                        }
                    )
                    loop.call_soon(lambda m=roi_meta: asyncio.create_task(s.receive(m)))
            elif msg.get("type") == "computer.commands":
                loop = asyncio.get_running_loop()
                for item in msg["data"]["cmds"]:
                    self.click_count += 1
                    self.cmd_frame_seqs.append(item.get("frame_seq"))
                    if self.click_count == 1:
                        # Transient stale_target refusal on first click inside ROI.
                        await s.receive(
                            json.dumps(
                                {
                                    "type": "computer.command.results",
                                    "data": {
                                        "results": [
                                            {
                                                "cmd_id": item["cmd_id"],
                                                "ok": False,
                                                "error": "stale_target",
                                                "observed": {"via": "none", "posted": "0"},
                                            }
                                        ]
                                    },
                                }
                            )
                        )
                    else:
                        await s.receive(
                            json.dumps(
                                {
                                    "type": "computer.command.results",
                                    "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}]},
                                }
                            )
                        )

                    # Push a fresh full-surface frame after command result.
                    async def _push_post(c=self.click_count) -> None:
                        await asyncio.sleep(0.01)
                        nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                        ts2 = s.clock.now() + 0.01
                        img = _noisy_rgb(1024, 640, seed=41, scale=2)
                        dr = ImageDraw.Draw(img)
                        dr.rectangle([480, 300, 520, 330], fill=(240 - c * 40, 200, 180))
                        s.media(HEADER.pack(1, ts2, nseq) + _jpeg_bytes(img, quality=85))
                        await s.receive(
                            json.dumps(
                                {
                                    "type": "media.frame.meta",
                                    "id": f"m_{nseq}",
                                    "session": s.id,
                                    "ts": ts2,
                                    "data": {"seq": nseq, "width": 1024, "height": 640, "display": 1, "scale": 2},
                                }
                            )
                        )

                    loop.create_task(_push_post())

    async def run():
        holder: list[Session | None] = [None]
        ws = _AnchorAndStaleWS(holder)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 1512, "height_pt": 982, "scale": 2, "origin": [0, 0]}}
        adapter = _RecordingRealtimeAdapter(
            monkeypatch,
            ["inspect 200 200 340 340\n", "click 500 500\n", "click 500 500\n", "done 已完成\n"],
        )
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=6,
            heartbeat_s=0.15,
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        init_jpg = _jpeg_bytes(_noisy_rgb(1024, 640, seed=40, scale=2), quality=85)
        s.media(HEADER.pack(1, 0.1, 1) + init_jpg)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "点击按钮", text_input=True)
        await agent.close()
        return ws, adapter

    ws, ad = asyncio.run(run())
    # Click 1 was anchored to upgraded full-surface seq=2 (NOT stale seq=1)!
    assert ws.cmd_frame_seqs[0] == 2
    # After 1 transient zero-delivery stale_target on step 2, step 3 retries in the same ROI;
    # once click 2 dispatches on step 3, step 4 stays in L1 so `done` verifies in high-res!
    assert ad.frames[2].crop_region is not None
    assert ad.frames[3].crop_region is not None
    assert "继续驻留" in ad.texts[3]


def test_same_zone_clicks_return_to_global_overview_and_reconfirm_cleanly(monkeypatch):
    """Two legitimate clicks on the same button zone (e.g. pressing backspace twice) follow
    the global-first cycle (cruise pre-click ROI -> click #1 -> global overview -> pre-click ROI
    -> click #2 -> global overview -> done) cleanly without false stalls.
    """
    from freefall.server.session import Session

    class _SameZoneMutateWS:
        def __init__(self, holder: list[Session | None]) -> None:
            self._holder = holder
            self.requests: list[dict] = []
            self.executed_lines: list[str] = []
            self.base_img = _noisy_rgb(1024, 640, seed=91, scale=2)
            self.clicks = 0

        async def send(self, raw) -> None:
            msg = json.loads(raw) if isinstance(raw, str) else {"binary": len(raw)}
            s = self._holder[0]
            assert s is not None
            if msg.get("type") == "frame.request":
                self.requests.append(msg["data"])
                loop = asyncio.get_running_loop()
                seq = max(s.ring.seq, s.roi_ring.seq) + 1
                ts = s.clock.now() + 0.01
                reg = [float(v) for v in msg["data"]["region"]] if "region" in msg["data"] else None
                w, h = (992, 640) if reg else (1024, 640)
                img = _jpeg_bytes(_noisy_rgb(w, h, seed=95 + seq, scale=2), quality=90, subsampling=0)
                meta_data = {"seq": seq, "width": w, "height": h, "display": 1, "scale": 2, "captured": ts}
                if reg:
                    meta_data["crop_region"] = reg
                loop.call_soon(s.media, HEADER.pack(1, ts, seq) + img)
                meta = json.dumps(
                    {"type": "media.frame.meta", "id": f"m_{seq}", "session": s.id, "ts": ts, "data": meta_data}
                )
                loop.call_soon(lambda m=meta: asyncio.create_task(s.receive(m)))
            elif msg.get("type") == "computer.commands":
                loop = asyncio.get_running_loop()
                for item in msg["data"]["cmds"]:
                    self.executed_lines.append(item["line"])
                    await s.receive(
                        json.dumps(
                            {
                                "type": "computer.command.results",
                                "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}]},
                            }
                        )
                    )
                self.clicks += 1
                parts = msg["data"]["cmds"][-1]["line"].split()
                px, py = int(parts[1]), int(parts[2])
                next_img = self.base_img.copy()
                dr = ImageDraw.Draw(next_img)
                dr.rectangle(
                    [max(0, px - 8), max(0, py - 6), min(1023, px + 8), min(639, py + 6)],
                    fill=(250 - self.clicks * 60, 230, 210),
                )
                self.base_img = next_img
                payload = _jpeg_bytes(next_img, quality=85)

                async def _push_post(data=payload) -> None:
                    await asyncio.sleep(0.01)
                    nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts2 = s.clock.now() + 0.01
                    s.media(HEADER.pack(1, ts2, nseq) + data)
                    await s.receive(
                        json.dumps(
                            {
                                "type": "media.frame.meta",
                                "id": f"m_{nseq}",
                                "session": s.id,
                                "ts": ts2,
                                "data": {
                                    "seq": nseq,
                                    "width": 1024,
                                    "height": 640,
                                    "display": 1,
                                    "scale": 2,
                                    "diff_tiles": [[360, 64, 180, 12, 10]],
                                    "diff_tile_overflow": False,
                                },
                            }
                        )
                    )

                loop.create_task(_push_post())

    async def run():
        holder: list[Session | None] = [None]
        ws = _SameZoneMutateWS(holder)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 1512, "height_pt": 982, "scale": 2, "origin": [0, 0]}}
        adapter = _RecordingRealtimeAdapter(
            monkeypatch,
            ["click 370 370\n", "click 500 500\n", "click 500 500\n", "done 已删完\n"],
        )
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=8,
            heartbeat_s=0.1,
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        s.media(HEADER.pack(1, 0.1, 1) + _jpeg_bytes(ws.base_img, quality=85))
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "连续点两次退格", text_input=True)
        await agent.close()
        return ws, adapter

    ws, ad = asyncio.run(run())
    # Step 0 enters L1, Steps 1 & 2 click twice inside L1 with zero L0 bounce, Step 3 finishes in L1!
    assert len(ws.executed_lines) == 2
    assert len(ws.requests) == 3 and all("region" in req for req in ws.requests)
    assert [f.crop_region is not None for f in ad.frames] == [False, True, True, True]


def test_ws_pruning_snapshot_omits_global_coordinates_on_cropped_roi_frame():
    """When WS pruning injects a MEMORY SNAPSHOT on a cropped ROI turn, full-screen click
    coordinates must be scrubbed so they never pollute local 0-1000 ROI coordinate targeting.
    """
    from freefall.stardive.adapters.qwen_realtime import _sanitize_snapshot_for_roi

    raw_snap = (
        "[MEMORY SNAPSHOT]\n"
        "Primary goal (step 1): 打开计算器算 16-9\n"
        "Prior actions and receipts (reference only):\n"
        '[step 1] open "计算器" -> dispatched\n'
        "[step 2] click 412 538 -> dispatched_check_new_frame\n"
        "[step 3] double_click 440 520 -> dispatched\n"
        "[step 4] type 16 -> field_value_verified\n"
        "Failed actions & avoid zones (do not repeat same failed area):\n"
        "- click 412 538 at (412, 538) (failed 2x: no_visual_change)\n"
        "Compacted summary:\n"
        "- step 2: act=click 412 538 ; drag 100 200 300 400 | receipt=dispatched\n"
    )
    sanitized = _sanitize_snapshot_for_roi(raw_snap)
    assert 'open "计算器"' in sanitized
    assert "type 16" in sanitized
    assert "16-9" in sanitized
    assert "412" not in sanitized
    assert "538" not in sanitized
    assert "440" not in sanitized
    assert "520" not in sanitized
    assert "100 200 300 400" not in sanitized
    assert "局部" in sanitized


def test_downscaled_cruise_click_triggers_pre_click_native_roi_confirm_before_dispatching(monkeypatch):
    """Clicking directly on a downscaled cruise preview must automatically capture a 1:1
    native ROI confirmation view BEFORE firing any OS click, then execute clicks directly
    inside sticky ROI with zero extra confirm turns.
    """
    from freefall.server.session import Session

    class _SmallChangeROIConfirmWS:
        def __init__(self, holder: list[Session | None], *, fail_roi: bool = False) -> None:
            self._holder = holder
            self.fail_roi = fail_roi
            self.requests: list[dict] = []
            self.executed_lines: list[str] = []
            self.base_img = _noisy_rgb(1024, 640, seed=71, scale=2)
            self.authoritative_crop_region = [500.0, 400.0, 332.0, 332.0]
            self.clicks = 0

        async def send(self, raw) -> None:
            msg = json.loads(raw) if isinstance(raw, str) else {"binary": len(raw)}
            s = self._holder[0]
            assert s is not None
            if msg.get("type") == "frame.request":
                self.requests.append(msg["data"])
                if self.fail_roi:
                    return
                loop = asyncio.get_running_loop()
                seq = max(s.ring.seq, s.roi_ring.seq) + 1
                ts = s.clock.now() + 0.01
                img = _jpeg_bytes(_noisy_rgb(992, 640, seed=75 + seq, scale=2), quality=90, subsampling=0)
                meta_data = {
                    "seq": seq,
                    "width": 992,
                    "height": 640,
                    "display": 1,
                    "scale": 2,
                    "captured": ts,
                    "crop_region": list(self.authoritative_crop_region),
                }
                loop.call_soon(s.media, HEADER.pack(1, ts, seq) + img)
                meta = json.dumps(
                    {"type": "media.frame.meta", "id": f"m_{seq}", "session": s.id, "ts": ts, "data": meta_data}
                )
                loop.call_soon(lambda m=meta: asyncio.create_task(s.receive(m)))
            elif msg.get("type") == "computer.commands":
                loop = asyncio.get_running_loop()
                for item in msg["data"]["cmds"]:
                    self.executed_lines.append(item["line"])
                    await s.receive(
                        json.dumps(
                            {
                                "type": "computer.command.results",
                                "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}]},
                            }
                        )
                    )
                self.clicks += 1
                parts = msg["data"]["cmds"][-1]["line"].split()
                px, py = int(parts[1]), int(parts[2])
                next_img = self.base_img.copy()
                dr = ImageDraw.Draw(next_img)
                dr.rectangle(
                    [max(0, px - 8), max(0, py - 6), min(1023, px + 8), min(639, py + 6)],
                    fill=(240 - self.clicks * 50, 220, 190),
                )
                self.base_img = next_img
                payload = _jpeg_bytes(next_img, quality=85)

                async def _push_post(data=payload) -> None:
                    await asyncio.sleep(0.01)
                    nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts2 = s.clock.now() + 0.01
                    s.media(HEADER.pack(1, ts2, nseq) + data)
                    await s.receive(
                        json.dumps(
                            {
                                "type": "media.frame.meta",
                                "id": f"m_{nseq}",
                                "session": s.id,
                                "ts": ts2,
                                "data": {
                                    "seq": nseq,
                                    "width": 1024,
                                    "height": 640,
                                    "display": 1,
                                    "scale": 2,
                                    "diff_tiles": [[360, 64, 180, 12, 10]],
                                    "diff_tile_overflow": False,
                                },
                            }
                        )
                    )

                loop.create_task(_push_post())

    # Case A: Retina 3024x1964 downscaled to 1024x640 cruise (even with a random resting mouse cursor
    # `speech_cursor`!) -> Step 0 click intercepted -> Step 1 ROI executes -> Step 2 STAYS in L1 ->
    # Step 2 executes directly -> Step 3 STAYS in L1 -> done directly in high-res!
    async def run_downscaled():
        holder: list[Session | None] = [None]
        ws = _SmallChangeROIConfirmWS(holder)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 1512, "height_pt": 982, "scale": 2, "origin": [0, 0]}}
        adapter = _RecordingRealtimeAdapter(
            monkeypatch,
            ["click 666 566\n", "click 500 500\n", "click 550 520\n", "done 已完成\n"],
        )
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=8,
            heartbeat_s=0.1,
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        s.media(HEADER.pack(1, 0.1, 1) + _jpeg_bytes(ws.base_img, quality=85))
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        # Random resting mouse cursor at (180, 220) must NOT bypass pre-click 1:1 ROI confirm!
        await agent._run_utterance(None, "点一下按钮", speech_cursor=(1, None, (180, 220)), text_input=True)
        await agent.close()
        return ws, adapter

    ws_down, ad_down = asyncio.run(run_downscaled())
    # Step 0 click on blurry cruise did NOT dispatch blind OS click; Steps 1 & 2 executed directly inside L1!
    assert len(ws_down.executed_lines) == 2
    assert len(ws_down.requests) == 3 and all("region" in r for r in ws_down.requests)
    assert [f.crop_region is not None for f in ad_down.frames] == [False, True, True, True]
    assert ad_down.frames[1].crop_region == (500.0, 400.0, 332.0, 332.0)
    assert "尚未执行" in ad_down.texts[1] and "局部" in ad_down.texts[1]
    assert "继续驻留" in ad_down.texts[2]
    assert "继续驻留" in ad_down.texts[3]

    # Case B: Already 1:1 native cruise (512x320pt @2x == 1024x640px) -> click executes immediately (no extra turn).
    async def run_native_1to1():
        holder: list[Session | None] = [None]
        ws = _SmallChangeROIConfirmWS(holder)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 512, "height_pt": 320, "scale": 2, "origin": [0, 0]}}
        adapter = _RecordingRealtimeAdapter(monkeypatch, ["click 500 500\n", "done 已完成\n"])
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=4,
            heartbeat_s=0.1,
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        s.media(HEADER.pack(1, 0.1, 1) + _jpeg_bytes(ws.base_img, quality=85))
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "点一下按钮", text_input=True)
        await agent.close()
        return ws, adapter

    ws_1to1, _ad_1to1 = asyncio.run(run_native_1to1())
    assert len(ws_1to1.executed_lines) == 1
    assert ws_1to1.requests == []

    # Case C: ROI capture timeout fallback -> never loops; Step 1 falls back to executing click on cruise.
    async def run_timeout_fallback():
        monkeypatch.setattr("freefall.live.qwen_direct.INSPECT_FRAME_WAIT_S", 0.03)
        holder: list[Session | None] = [None]
        ws = _SmallChangeROIConfirmWS(holder, fail_roi=True)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 1512, "height_pt": 982, "scale": 2, "origin": [0, 0]}}
        adapter = _RecordingRealtimeAdapter(monkeypatch, ["click 500 500\n", "click 500 500\n", "done 已完成\n"])
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=4,
            heartbeat_s=0.05,
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        s.media(HEADER.pack(1, 0.1, 1) + _jpeg_bytes(ws.base_img, quality=85))
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "点一下按钮", text_input=True)
        await agent.close()
        return ws, adapter

    ws_to, _ad_to = asyncio.run(run_timeout_fallback())
    assert len(ws_to.requests) == 1
    assert len(ws_to.executed_lines) == 1


def test_funnel_geometry_helpers_l1_window_discovery_and_l2_strict_narrowing():
    from freefall.stardive.vision import (
        clamp_funnel_subbbox_region_norm,
        compute_funnel_drill_region_norm,
        compute_funnel_l1_region_norm,
    )

    # L0 -> L1: requests generous 50%x50% window-discovery region (>= 450x450) centered on focus.
    l1 = compute_funnel_l1_region_norm(2940, 1912, (450, 350))
    assert l1 == (200, 100, 500, 500)
    # Clamped cleanly at screen edges.
    l1_tl = compute_funnel_l1_region_norm(2940, 1912, (50, 40))
    assert l1_tl == (0, 0, 500, 500)
    l1_br = compute_funnel_l1_region_norm(2940, 1912, (980, 960))
    assert l1_br == (500, 500, 500, 500)

    # L1 -> L2 point drill inside Settings window (250, 150, 492, 654):
    # strictly narrower than parent, strictly < 450, AND preserves exact display aspect ratio (w_norm == h_norm).
    parent = (250.0, 150.0, 492.0, 654.0)
    l2_pt = compute_funnel_drill_region_norm(2940, 1912, (500, 450), parent)
    assert l2_pt[2] < 450 and l2_pt[3] < 450
    assert l2_pt[2] == l2_pt[3]
    assert l2_pt[2] < parent[2] and l2_pt[3] < parent[3]
    assert l2_pt[0] >= 250 and l2_pt[0] + l2_pt[2] <= 742
    assert l2_pt[1] >= 150 and l2_pt[1] + l2_pt[3] <= 804

    # L1 -> L2 box drill inside Settings window: padded & clamped inside parent, never >= 450x450,
    # and never flips into portrait on a landscape display!
    l2_box = clamp_funnel_subbbox_region_norm(2940, 1912, (520, 500, 80, 220), parent)
    assert not (l2_box[2] >= 450 and l2_box[3] >= 450)
    assert l2_box[0] >= 250 and l2_box[0] + l2_box[2] <= 742
    assert l2_box[1] >= 150 and l2_box[1] + l2_box[3] <= 804
    assert (l2_box[2] * 2940) > (l2_box[3] * 1912)


def test_funnel_viewport_stack_l0_l1_l2_pop_one_level_and_bare_inspect_pop(monkeypatch):
    """Verify full funnel stack:
    L0 click -> intercepted -> L1 (complete window) -> model `inspect X Y W H` -> L2 (sub-region)
    -> click in L2 -> auto-pops 1 level back to L1 (NOT L0!) -> click in L1 -> auto-pops to L0!
    Also verify bare `inspect` in L2 pops 1 level back to L1, and hints forbid guessing.
    """
    from freefall.live.qwen_direct import _ROI_PRE_CLICK_CONFIRM_HINT

    assert "严禁猜测" in _ROI_PRE_CLICK_CONFIRM_HINT
    assert "inspect X Y W H" in _ROI_PRE_CLICK_CONFIRM_HINT
    assert "不带坐标的 inspect" in _ROI_PRE_CLICK_CONFIRM_HINT

    class _FunnelWS:
        def __init__(self, holder: list[Session | None], *, large_change_on_click: bool = False) -> None:
            self.holder = holder
            self.large_change_on_click = large_change_on_click
            self.requests: list[dict] = []
            self.executed_lines: list[str] = []
            self.base_img = Image.new("RGB", (1024, 640), (36, 42, 54))
            self.clicks = 0

        async def send(self, text: str) -> None:
            msg = json.loads(text)
            mtype = msg.get("type")
            s = self.holder[0]
            assert s is not None
            loop = asyncio.get_running_loop()
            if mtype == "frame.request":
                data = dict(msg.get("data") or {})
                self.requests.append(data)
                req_region = data.get("region")
                # Simulate macOS Capture.swift funnel behavior:
                # L0 -> L1 (>= 450x450) snaps deterministically to Settings window [250, 150, 500, 650];
                # L1 -> L2 or exact_region return preserves requested region strictly.
                if isinstance(req_region, list) and len(req_region) == 4:
                    if req_region[2] >= 450 and req_region[3] >= 450:
                        crop = [250.0, 150.0, 500.0, 650.0]
                    else:
                        crop = [float(v) for v in req_region]
                else:
                    crop = None
                img = Image.new("RGB", (640, 640), (60 + len(self.requests) * 15, 70, 90))
                payload = _jpeg_bytes(img, quality=90)

                async def _push_roi(c=crop, data_bytes=payload) -> None:
                    await asyncio.sleep(0.01)
                    nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts = s.clock.now() + 0.01
                    s.media(HEADER.pack(1, ts, nseq) + data_bytes)
                    meta = {"seq": nseq, "width": 640, "height": 640, "display": 1, "scale": 2}
                    if c is not None:
                        meta["crop_region"] = c
                    await s.receive(
                        json.dumps(
                            {"type": "media.frame.meta", "id": f"m_{nseq}", "session": s.id, "ts": ts, "data": meta}
                        )
                    )

                loop.create_task(_push_roi())
            elif mtype == "computer.commands":
                for item in msg["data"]["cmds"]:
                    self.executed_lines.append(item["line"])
                    await s.receive(
                        json.dumps(
                            {
                                "type": "computer.command.results",
                                "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}]},
                            }
                        )
                    )
                self.clicks += 1
                if self.large_change_on_click:
                    next_img = Image.new("RGB", (1024, 640), (235, 240, 248))
                else:
                    next_img = self.base_img.copy()
                    ImageDraw.Draw(next_img).rectangle(
                        [100 + self.clicks * 20, 100, 120 + self.clicks * 20, 120], fill=(220, 180, 120)
                    )
                self.base_img = next_img
                payload = _jpeg_bytes(next_img, quality=85)

                async def _push_post(data_bytes=payload) -> None:
                    await asyncio.sleep(0.01)
                    nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts2 = s.clock.now() + 0.01
                    s.media(HEADER.pack(1, ts2, nseq) + data_bytes)
                    await s.receive(
                        json.dumps(
                            {
                                "type": "media.frame.meta",
                                "id": f"m_{nseq}",
                                "session": s.id,
                                "ts": ts2,
                                "data": {
                                    "seq": nseq,
                                    "width": 1024,
                                    "height": 640,
                                    "display": 1,
                                    "scale": 2,
                                    "diff_tiles": [[360, 64, 180, 12, 10]],
                                    "diff_tile_overflow": False,
                                },
                            }
                        )
                    )

                loop.create_task(_push_post())

    async def run_funnel(replies: list[str], *, large_change_on_click: bool = False):
        holder: list[Session | None] = [None]
        ws = _FunnelWS(holder, large_change_on_click=large_change_on_click)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 1470, "height_pt": 956, "scale": 2, "origin": [0, 0]}}
        adapter = _RecordingRealtimeAdapter(monkeypatch, replies)
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=10,
            heartbeat_s=0.1,
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        s.media(HEADER.pack(1, 0.1, 1) + _jpeg_bytes(ws.base_img, quality=85))
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "点一下开关并保存", text_input=True)
        await agent.close()
        return ws, adapter

    # Sequence 1: L0 click -> L1 window -> L1 `inspect 600 600 200 200` -> L2 -> click in L2 -> pops to L1
    #             -> click in L1 -> STAYS in L1 (model decides!) -> bare `inspect` exits L1 -> full screen -> done!
    ws1, ad1 = asyncio.run(
        run_funnel(
            [
                "click 450 400\n",
                "inspect 600 600 200 200\n",
                "click 500 500\n",
                "click 800 900\n",
                "inspect\n",
                "done 已完成\n",
            ]
        )
    )
    # 5 frame.request calls:
    # 0: L1 (500x500 window-discovery)
    # 1: L2 (sub-region < 450x450)
    # 2: pop-back from L2 to L1 exact [250, 150, 500, 650]
    # 3: L1 sticky refresh after L1 click (stays in L1 [250, 150, 500, 650]!)
    # 4: bare `inspect` full-screen inspect (no region)
    assert len(ws1.requests) == 5
    assert ws1.requests[0]["region"][2:] == [500, 500]
    l2_req = ws1.requests[1]["region"]
    assert not (l2_req[2] >= 450 and l2_req[3] >= 450)
    assert l2_req[0] >= 250 and l2_req[0] + l2_req[2] <= 750
    assert ws1.requests[2]["region"] == [250, 150, 500, 650]
    assert ws1.requests[3]["region"] == [250, 150, 500, 650]
    assert "region" not in ws1.requests[4]
    # Frame sequence: L0(None) -> L1 -> L2 -> L1(pop) -> L1(stay) -> L0(bare inspect)
    assert [f.crop_region is not None for f in ad1.frames] == [False, True, True, True, True, False]
    assert ad1.frames[1].crop_region == (250.0, 150.0, 500.0, 650.0)
    assert ad1.frames[3].crop_region == (250.0, 150.0, 500.0, 650.0)
    assert ad1.frames[4].crop_region == (250.0, 150.0, 500.0, 650.0)
    assert "已返回上一层" in ad1.texts[3]
    assert "继续驻留" in ad1.texts[4]
    assert "已恢复整屏视图" in ad1.texts[5]
    # Exactly 2 real OS clicks dispatched (L2 click + L1 click; L0 blind click intercepted).
    assert len(ws1.executed_lines) == 2

    # Sequence 2: Bare `inspect` in L2 pops 1 level back to L1 (NOT straight to L0), and click in L1 stays in L1 for direct `done`!
    ws2, ad2 = asyncio.run(
        run_funnel(
            [
                "click 450 400\n",
                "inspect 600 600\n",
                "inspect\n",
                "click 500 500\n",
                "done 已完成\n",
            ]
        )
    )
    assert len(ws2.requests) == 4
    assert ws2.requests[2]["region"] == [250, 150, 500, 650]
    assert ws2.requests[3]["region"] == [250, 150, 500, 650]
    assert [f.crop_region is not None for f in ad2.frames] == [False, True, True, True, True]
    assert ad2.frames[3].crop_region == (250.0, 150.0, 500.0, 650.0)
    assert ad2.frames[4].crop_region == (250.0, 150.0, 500.0, 650.0)
    assert len(ws2.executed_lines) == 1

    # Sequence 3: Massive full-screen change during L2 click resets stack all the way back to L0
    # and clears stale ROI refs so low-res `done` triggers full-screen high-res verification (no stale region)!
    ws3, ad3 = asyncio.run(
        run_funnel(
            [
                "click 450 400\n",
                "inspect 600 600 200 200\n",
                "click 500 500\n",
                "done 已完成\n",
                "done 核对整屏高清后已完成\n",
            ],
            large_change_on_click=True,
        )
    )
    assert len(ws3.requests) == 3  # L1, L2, and full-screen high-res verify (no region!) after L0 reset
    assert "region" not in ws3.requests[2]
    assert [f.crop_region is not None for f in ad3.frames] == [False, True, True, False, False]
    assert "已恢复整屏视图" in ad3.texts[3]
    assert "高清核验" in ad3.texts[4]


def test_sanitize_snapshot_for_roi_scrubs_codex_current_task_header():
    """#6: _sanitize_snapshot_for_roi must scrub full-screen coords under 'Current task (reference only):'."""
    from freefall.stardive.adapters.qwen_realtime import _sanitize_snapshot_for_roi, _snapshot_memory_key

    raw_snap = (
        "[MEMORY SNAPSHOT]\n"
        "Current task (reference only):\n"
        "[step 932] click 401 363 -> dispatched_check_new_frame\n"
        "[step 934] click 434 363 -> dispatched_check_new_frame\n"
        "[step 936] open Calculator -> already_open_foreground\n"
    )
    sanitized = _sanitize_snapshot_for_roi(raw_snap)
    assert "401 363" not in sanitized
    assert "434 363" not in sanitized
    assert "click [整屏坐标已省略]" in sanitized
    assert "open Calculator" in sanitized
    assert "历史记录中的整屏坐标已省略" in sanitized
    assert _snapshot_memory_key(raw_snap).startswith("actions:")


def test_roi_context_hygiene_no_duplicate_hints_no_after_click_compact_cursor_and_echo_guard(monkeypatch):
    """#1/#2/#3:
    - ROI pre-click entry emits ONE concise hint (no 539-char duplicate _ROI_CROP_HINT + _ROI_PRE_CLICK_CONFIRM_HINT).
    - Ordinary click does not inject '工号是 A12' boilerplate.
    - Voice/text cursor emits compact cursor=(x,y) without 90-char repeated explanation boilerplate.
    - Echoing exact full-screen click coords (396 363) inside an offset ROI [231.3, 134.9, 443.5, 443.5]
      is intercepted before OS dispatch and retried inside the same ROI.
    """
    from freefall.live.qwen_direct import _is_roi_fullscreen_coord_echo
    from freefall.stardive.dsl import ActionCommand

    # Unit check for pure echo detector:
    crop = (231.3, 134.9, 443.5, 443.5)
    assert _is_roi_fullscreen_coord_echo(ActionCommand("click", {"x": 396, "y": 363}), (396, 363), crop) is True
    assert _is_roi_fullscreen_coord_echo(ActionCommand("click", {"x": 435, "y": 363}), (435, 363), crop) is True
    assert _is_roi_fullscreen_coord_echo(ActionCommand("click", {"x": 376, "y": 517}), (396, 363), crop) is False
    # Fixed point where global == projected local must NOT be flagged:
    assert _is_roi_fullscreen_coord_echo(ActionCommand("click", {"x": 416, "y": 243}), (416, 243), crop) is False

    class _HygieneWS:
        def __init__(self, holder: list[Session | None]) -> None:
            self.holder = holder
            self.requests: list[dict] = []
            self.executed_lines: list[str] = []
            self.base_img = Image.new("RGB", (1024, 640), (32, 38, 48))

        async def send(self, text: str) -> None:
            msg = json.loads(text)
            mtype = msg.get("type")
            s = self.holder[0]
            assert s is not None
            loop = asyncio.get_running_loop()
            if mtype == "frame.request":
                self.requests.append(dict(msg.get("data") or {}))
                img = Image.new("RGB", (992, 640), (70, 80, 95))
                payload = _jpeg_bytes(img, quality=90)

                async def _push_roi() -> None:
                    await asyncio.sleep(0.01)
                    nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts = s.clock.now() + 0.01
                    s.media(HEADER.pack(1, ts, nseq) + payload)
                    meta = {
                        "seq": nseq,
                        "width": 992,
                        "height": 640,
                        "display": 1,
                        "scale": 2,
                        "crop_region": [231.3, 134.9, 443.5, 443.5],
                    }
                    await s.receive(
                        json.dumps(
                            {"type": "media.frame.meta", "id": f"m_{nseq}", "session": s.id, "ts": ts, "data": meta}
                        )
                    )

                loop.create_task(_push_roi())
            elif mtype == "computer.commands":
                for item in msg["data"]["cmds"]:
                    self.executed_lines.append(item["line"])
                    await s.receive(
                        json.dumps(
                            {
                                "type": "computer.command.results",
                                "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}]},
                            }
                        )
                    )
                next_img = self.base_img.copy()
                ImageDraw.Draw(next_img).rectangle([120, 120, 160, 160], fill=(220, 180, 100))
                self.base_img = next_img
                payload = _jpeg_bytes(next_img, quality=85)

                async def _push_global() -> None:
                    await asyncio.sleep(0.01)
                    nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts = s.clock.now() + 0.01
                    s.media(HEADER.pack(1, ts, nseq) + payload)
                    await s.receive(
                        json.dumps(
                            {
                                "type": "media.frame.meta",
                                "id": f"m_{nseq}",
                                "session": s.id,
                                "ts": ts,
                                "data": {
                                    "seq": nseq,
                                    "width": 1024,
                                    "height": 640,
                                    "display": 1,
                                    "scale": 2,
                                    "diff_tiles": [[120, 120, 40, 40, 10]],
                                    "diff_tile_overflow": False,
                                },
                            }
                        )
                    )

                loop.create_task(_push_global())

    async def run():
        holder: list[Session | None] = [None]
        ws = _HygieneWS(holder)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        s.mode = "drive"
        s.modes.add("drive")
        s.capture_mode = "screen"
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 1512, "height_pt": 982, "scale": 2, "origin": [0, 0]}}
        holder[0] = s
        adapter = _RecordingRealtimeAdapter(
            monkeypatch,
            [
                "click 396 363\n",  # step 0 (cruise): intercepted -> L1 ROI
                "click 396 363\n",  # step 1 (ROI): model echoes full-screen coords -> blocked by echo guard!
                "click 376 517\n",  # step 2 (ROI retry): proper local coords -> remapped & dispatched!
                "done 已完成\n",  # step 3 (cruise after click): must have NO _AFTER_CLICK A12 boilerplate!
            ],
        )
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=8,
            heartbeat_s=0.1,
            db_path=":memory:",
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        s.media(HEADER.pack(1, 0.1, 1) + _jpeg_bytes(ws.base_img, quality=85))
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, "点击 7", speech_cursor=(1, None, (250, 500)), text_input=True)
        await agent.close()
        return ws, adapter

    ws, adapter = asyncio.run(run())
    assert "cursor=(250,500)" in adapter.texts[0]
    # #2 dedup: ROI prompt has only ONE [局部高清聚焦视图...] header and stays compact (< 260 chars total):
    assert adapter.texts[1].count("局部高清聚焦视图") == 1
    assert len(adapter.texts[1]) < 280
    # #2 echo guard: step 1 echoed full-screen coords and did NOT dispatch wrong click; step 2 stayed in ROI & succeeded:
    assert adapter.frames[1].crop_region is not None
    assert adapter.frames[2].crop_region is not None
    assert "切勿照抄整屏坐标" in adapter.texts[2]
    assert len(ws.executed_lines) == 1
    # Remapped click from local (376, 517) inside [231.3, 134.9, 443.5, 443.5] -> global ~(398, 364) -> px ~(408, 233):
    assert ws.executed_lines[0].startswith("click ")
    px_x, px_y = [int(v) for v in ws.executed_lines[0].split()[1:3]]
    assert abs(px_x - round(0.398 * 1024)) <= 8
    assert abs(px_y - round(0.364 * 640)) <= 8


def test_l1_stays_across_consecutive_clicks_and_low_res_cruise_done_triggers_hires_verify(monkeypatch):
    """Bug #2 & #3:
    1) After entering L1, consecutive clicks stay in L1 (never auto-popping to blurry L0);
       finishing with `done` directly inside L1 incurs 0 extra verification round-trips.
    2) After mutating keyboard/click input on a downscaled low-res `cruise` frame, emitting `done`
       is intercepted ONCE (`done_needs_hires_verify`) to fetch a high-res verification frame;
       after verification, `done` passes cleanly without looping.
    """

    class _VerifyWS:
        def __init__(self, holder: list[Session | None]) -> None:
            self.holder = holder
            self.requests: list[dict] = []
            self.executed: list[str] = []
            self.says: list[str] = []
            self.base_img = Image.new("RGB", (1024, 640), (24, 28, 36))

        async def send(self, text: str) -> None:
            msg = json.loads(text)
            mtype = msg.get("type")
            s = self.holder[0]
            assert s is not None
            loop = asyncio.get_running_loop()
            if mtype == "say":
                self.says.append(str(msg.get("data", {}).get("text", "")))
            elif mtype == "frame.request":
                req = dict(msg.get("data") or {})
                self.requests.append(req)
                is_roi = "region" in req
                img = Image.new("RGB", (992, 640) if is_roi else (1600, 1000), (65, 78, 92))
                payload = _jpeg_bytes(img, quality=90)

                async def _push_hires() -> None:
                    await asyncio.sleep(0.01)
                    nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts = s.clock.now() + 0.01
                    s.media(HEADER.pack(1, ts, nseq) + payload)
                    meta: dict = {
                        "seq": nseq,
                        "width": img.width,
                        "height": img.height,
                        "display": 1,
                        "scale": 2,
                    }
                    if is_roi:
                        meta["crop_region"] = [231.0, 135.0, 444.0, 444.0]
                    await s.receive(
                        json.dumps(
                            {"type": "media.frame.meta", "id": f"m_{nseq}", "session": s.id, "ts": ts, "data": meta}
                        )
                    )

                loop.create_task(_push_hires())
            elif mtype == "computer.commands":
                for item in msg["data"]["cmds"]:
                    self.executed.append(item["line"])
                    await s.receive(
                        json.dumps(
                            {
                                "type": "computer.command.results",
                                "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}]},
                            }
                        )
                    )
                next_img = self.base_img.copy()
                c = 40 + (len(self.executed) * 35) % 200
                ImageDraw.Draw(next_img).rectangle([100, 100, 180, 180], fill=(c, 160, 120))
                self.base_img = next_img
                payload = _jpeg_bytes(next_img, quality=85)

                async def _push_global() -> None:
                    await asyncio.sleep(0.01)
                    nseq = max(s.ring.seq, s.roi_ring.seq) + 1
                    ts = s.clock.now() + 0.01
                    s.media(HEADER.pack(1, ts, nseq) + payload)
                    await s.receive(
                        json.dumps(
                            {
                                "type": "media.frame.meta",
                                "id": f"m_{nseq}",
                                "session": s.id,
                                "ts": ts,
                                "data": {"seq": nseq, "width": 1024, "height": 640, "display": 1, "scale": 2},
                            }
                        )
                    )

                loop.create_task(_push_global())

    async def run_case(replies: list[str], prompt: str):
        holder: list[Session | None] = [None]
        ws = _VerifyWS(holder)
        s = Session(Config(stt="none", live_silence_ms=650), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "width_pt": 1470, "height_pt": 956, "scale": 2, "origin": [0, 0]}}
        adapter = _RecordingRealtimeAdapter(monkeypatch, replies)
        agent = QwenDirectLiveAgent(
            s,
            "qwen-direct:qwen3.8-omni-flash-realtime",
            adapter=adapter,
            max_steps=12,
            heartbeat_s=0.1,
            enable_roi_guard=False,
        )
        s.live = agent
        await agent.start()
        s.media(HEADER.pack(1, 0.1, 1) + _jpeg_bytes(ws.base_img, quality=85))
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 2},
                }
            )
        )
        await agent._run_utterance(None, prompt, text_input=True)
        await agent.close()
        return ws, adapter

    # Case 1: Consecutive clicks in L1 stay in L1 (4 real clicks + done in 6 total frames, ZERO return to L0!)
    ws1, ad1 = asyncio.run(
        run_case(
            [
                "click 450 400\n",
                "click 380 510\n",
                "click 460 510\n",
                "click 620 760\n",
                "click 620 890\n",
                "done 结果为 122\n",
            ],
            "连续点击并确认结果",
        )
    )
    assert len(ws1.executed) == 4
    assert [f.crop_region is not None for f in ad1.frames] == [False, True, True, True, True, True]
    assert "继续驻留" in ad1.texts[2]
    assert all("已恢复整屏视图" not in t for t in ad1.texts)
    assert any("122" in t for t in ws1.says)

    # Case 2: Mutating key inputs on low-res cruise followed by `done` triggers ONE high-res verification step!
    ws2, ad2 = asyncio.run(
        run_case(
            [
                "key 7\n",
                "key -\n",
                "key =\n",
                "done 初步猜测结果\n",
                "done 核对高清画面后实际结果为 113\n",
            ],
            "用键盘输入表达式并查看结果",
        )
    )
    assert ws2.executed == ["press 7", "press -", "press ="]
    assert len(ws2.requests) == 1  # One high-res verification request before allowing `done`
    assert len(ad2.frames) == 5
    assert "高清核验" in ad2.texts[4]
    assert not any("初步猜测结果" in t for t in ws2.says)
    assert any("113" in t for t in ws2.says)

    # Case 3: Pure scroll (non-mutating content action) followed by `done` passes immediately with 0 extra requests!
    ws3, ad3 = asyncio.run(
        run_case(
            [
                "scroll 500 500 0 360\n",
                "done 已下滑查看\n",
            ],
            "往下滑一下",
        )
    )
    assert len(ws3.requests) == 0
    assert len(ad3.frames) == 2
    assert any("已下滑查看" in t for t in ws3.says)


def test_small_window_6tile_progress_does_not_false_trigger_watchdog_oscillation_and_ws_policy_widened(monkeypatch):
    """Round 3 regressions:
    1) On a large static desktop, clicking progressive targets inside a small window where one step
       happens to alter 6 tiles (>=5 coarse threshold, <8% full-screen ratio) while differing by <5 tiles
       from an earlier step 2-3 turns back must NOT falsely fire Watchdog `oscillation` when `fine_hash`
       and click trajectory show monotonic forward progress (yet full-screen A<->B oscillation still triggers!).
    2) Default QwenDirectLiveAgent realtime WS policy keeps 4 hot turns and prunes at 16 turns so 10-15 step
       in-window sequences are not bisected mid-task by premature 10-step compaction.
    """
    from freefall.stardive.progress import TaskProgress
    from freefall.stardive.vision import TILE_GRID_LUMA_BYTES, TILE_GRID_RGB_BYTES

    def _grid_with_tiles(tile_values: dict[int, int]) -> tuple[bytes, bytes]:
        luma = bytearray([40] * TILE_GRID_LUMA_BYTES)
        rgb = bytearray([40] * TILE_GRID_RGB_BYTES)
        for idx, val in tile_values.items():
            luma[idx] = val
            rgb[idx * 3 : idx * 3 + 3] = bytes((val, val, val))
        return bytes(luma), bytes(rgb)

    prog = TaskProgress()
    l0, r0 = _grid_with_tiles({})
    j0 = b"frame_step_0_initial_empty"
    prog.seed_initial_state(j0, frame_luma=l0, frame_rgb=r0)

    # Step 1: click button 1 -> 2 tiles changed (<5 -> small local change)
    l1, r1 = _grid_with_tiles({100: 180, 101: 180})
    j1 = b"frame_step_1_digit_7"
    v1 = prog.evaluate_step(
        verbs=["click"],
        receipts=["click->dispatched_check_new_frame"],
        before_jpeg=j0,
        after_jpeg=j1,
        before_luma=l0,
        after_luma=l1,
        before_rgb=r0,
        after_rgb=r1,
        verified_pixel_change=True,
        click_points=[(396, 366)],
        click_frame_size=(1088, 704),
    )
    assert v1.progressed and not v1.is_cycle

    # Step 2: click button 2 -> 4 more tiles changed (6 tiles total vs step 1 -> coarse_changed=True, <8%!)
    l2, r2 = _grid_with_tiles({200: 210, 201: 210, 202: 210, 203: 210})
    j2 = b"frame_step_2_digit_78"
    v2 = prog.evaluate_step(
        verbs=["click"],
        receipts=["click->dispatched_check_new_frame"],
        before_jpeg=j1,
        after_jpeg=j2,
        before_luma=l1,
        after_luma=l2,
        before_rgb=r1,
        after_rgb=r2,
        verified_pixel_change=True,
        click_points=[(434, 366)],
        click_frame_size=(1088, 704),
    )
    assert v2.progressed and not v2.is_cycle

    # Step 3: click button 3 -> 6 tiles differ vs step 2 (coarse_changed=True, <8%),
    #         ONLY 3 tiles differ vs step 0/1 (<5 coarse threshold!) -> MUST NOT falsely trigger oscillation!
    l3, r3 = _grid_with_tiles({100: 195, 101: 195, 102: 200})
    j3 = b"frame_step_3_digit_78_plus"
    v3 = prog.evaluate_step(
        verbs=["click"],
        receipts=["click->dispatched_check_new_frame"],
        before_jpeg=j2,
        after_jpeg=j3,
        before_luma=l2,
        after_luma=l3,
        before_rgb=r2,
        after_rgb=r3,
        verified_pixel_change=True,
        click_points=[(512, 473)],
        click_frame_size=(1088, 704),
    )
    assert v3.progressed and not v3.is_cycle and not v3.watchdog_hint, (
        f"False watchdog oscillation on progressive small-window click: {v3}"
    )

    # Verify default realtime WS compaction policy widened to 4 hot / 16 high-water:
    monkeypatch.setenv("QWEN_API_KEY", "offline")
    s = Session(Config(stt="none"), AsyncMock())
    agent = QwenDirectLiveAgent(s, db_path=":memory:")
    assert agent.context.policy.max_hot_images == 4
    assert agent.context.policy.max_turns_before_compact == 16
    assert getattr(agent.adapter, "max_hot_ws_turns", None) == 4
    assert getattr(agent.adapter, "prune_high_water", None) == 16
    asyncio.run(agent.close())


def test_p1_1_staged_roi_frames_never_pollute_ring_or_live_and_frame_guard_disables_roi():
    """PR #758 review P1-1:
    - When `frame.inspect.region` is negotiated, binary JPEGs are staged until `media.frame.meta` arrives,
      so late/in-flight ROI frames NEVER touch `s.ring`, `s._validated_jpeg`, `pixel_diff`, or `record_frame`.
    - `_can_native_roi()` returns False when `s.frame_guard` is active.
    """

    class _NoopAdapter(QwenRealtimeAdapter):
        def __init__(self) -> None:
            super().__init__(api_key="test")
            self._ws = object()

    async def run():
        s = Session(Config(stt="none"), AsyncMock())
        s.capabilities.add("frame.inspect.region")
        agent = QwenDirectLiveAgent(s, adapter=_NoopAdapter(), db_path=":memory:")
        s.live = agent
        assert agent._can_native_roi() is True

        full_jpg = _jpeg_bytes(Image.new("RGB", (1280, 720), (30, 40, 50)), quality=85)
        s.media(HEADER.pack(1, 1.0, 1) + full_jpg)
        # Staged before media.frame.meta arrives:
        assert s.ring.newest() is None
        assert agent._latest_frame is None
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 1.0,
                    "data": {"seq": 1, "width": 1280, "height": 720, "display": 1, "scale": 2},
                }
            )
        )
        assert s.ring.newest() is not None and s.ring.newest().seq == 1
        assert agent._latest_frame is not None and agent._latest_frame.seq == 1
        assert agent._pending_roi_requests == 0

        # Simulate a late ROI arrival after hires_miss timeout (_pending_roi_requests == 0):
        roi_jpg = _jpeg_bytes(Image.new("RGB", (992, 640), (200, 180, 160)), quality=90)
        s.media(HEADER.pack(1, 1.1, 2) + roi_jpg)
        # During the JPEG->meta async gap, full-screen ring and agent state are completely untouched:
        assert s.ring.newest() is not None and s.ring.newest().seq == 1
        assert agent._latest_frame is not None and agent._latest_frame.seq == 1
        assert s._validated_jpeg == (full_jpg, 1280, 720)

        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_2",
                    "session": s.id,
                    "ts": 1.1,
                    "data": {
                        "seq": 2,
                        "width": 992,
                        "height": 640,
                        "display": 1,
                        "scale": 2,
                        "captured": 1.09,
                        "crop_region": [200.0, 200.0, 400.0, 400.0],
                    },
                }
            )
        )
        assert s.ring.newest() is not None and s.ring.newest().seq == 1
        assert agent._latest_frame is not None and agent._latest_frame.seq == 1
        assert s.roi_ring.newest() is not None and s.roi_ring.newest().seq == 2
        assert s._validated_jpeg == (full_jpg, 1280, 720)

        # FrameGuard disables native ROI so cropped sizes never trip guard:
        s.frame_guard = object()
        assert agent._can_native_roi() is False
        await agent.close()

    asyncio.run(run())


def test_p1_2_non_click_small_local_oscillation_still_caught_and_bg_anim_preserves_trail():
    """PR #758 review P1-2:
    - Non-click `<8%` localized oscillation (e.g. toggling a small dialog via `key`) is still caught as a cycle.
    - Background animation (`coarse_changed=True, no_visual_change=True`) does not clear `_small_click_trail`.
    """
    from freefall.stardive.progress import TaskProgress

    def _grid(tiles: dict[int, int]) -> tuple[bytes, bytes]:
        luma = bytearray([40] * 1024)
        rgb = bytearray([40] * (1024 * 3))
        for idx, val in tiles.items():
            luma[idx] = val
            rgb[idx * 3 : idx * 3 + 3] = bytes((val, val, val))
        return bytes(luma), bytes(rgb)

    prog = TaskProgress()
    l_a, r_a = _grid({10: 40})
    l_b, r_b = _grid({10: 220, 11: 220, 12: 220, 13: 220, 14: 220, 15: 220})  # 6 tiles (<8% of 1024)
    prog.seed_initial_state(b"frame_a_0", frame_luma=l_a, frame_rgb=r_a)

    # Step 1: key toggles A -> B (6 tiles changed, coarse_changed=True, <8%)
    v1 = prog.evaluate_step(
        verbs=["key"],
        receipts=["key->dispatched_check_new_frame"],
        before_jpeg=b"frame_a_0",
        after_jpeg=b"frame_b_1",
        before_luma=l_a,
        after_luma=l_b,
        before_rgb=r_a,
        after_rgb=r_b,
        verified_pixel_change=True,
    )
    assert v1.progressed and not v1.is_cycle

    # Step 2: key toggles B -> A' (same tiles as A, different JPEG jitter bytes) -> MUST detect oscillation!
    v2 = prog.evaluate_step(
        verbs=["key"],
        receipts=["key->dispatched_check_new_frame"],
        before_jpeg=b"frame_b_1",
        after_jpeg=b"frame_a_2_jitter",
        before_luma=l_b,
        after_luma=l_a,
        before_rgb=r_b,
        after_rgb=r_a,
        verified_pixel_change=True,
    )
    assert v2.is_cycle, f"Expected non-click <8% oscillation to be detected as cycle, got {v2}"

    # Background animation must NOT clear `_small_click_trail`:
    prog2 = TaskProgress()
    prog2.seed_initial_state(b"bg_0", frame_luma=l_a, frame_rgb=r_a)
    prog2.evaluate_step(
        verbs=["click"],
        receipts=["click->dispatched_no_visual_change"],
        before_jpeg=b"bg_0",
        after_jpeg=b"bg_1",
        before_luma=l_a,
        after_luma=l_b,
        before_rgb=r_a,
        after_rgb=r_b,
        verified_pixel_change=False,
        click_points=[(300, 300)],
        click_frame_size=(1024, 640),
    )
    assert len(prog2._small_click_trail) == 1


def test_p1_3_p1_4_p1_5_p2_3_and_nit1_review_regressions():
    """PR #758 review regressions:
    - P1-5: `scheduled_inspect` / `done_needs_hires_verify` do not increment `consecutive_obs`.
    - P1-5: `done_hires_verify` never swallows final `done` when turn has no remaining budget.
    - P1-4: Leading `note` line on ROI step does NOT bypass `_is_roi_fullscreen_coord_echo`.
    - P2-3: `_sanitize_snapshot_for_roi` scrubs comma coords, >4-point `draw_ink`, and header tails.
    - Nit-1: `remap_dsl_command_from_crop_region` keeps `x+w <= 1000, y+h <= 1000` at crop right/bottom edge.
    """
    from freefall.stardive.adapters.qwen_realtime import _WsTurn, _sanitize_snapshot_for_roi
    from freefall.stardive.dsl import parse_dsl_line
    from freefall.stardive.progress import TaskProgress
    from freefall.stardive.vision import remap_dsl_command_from_crop_region

    # P1-5a: system intercepts do not accumulate pure_observe_loop:
    prog = TaskProgress()
    for rcpt in ("click->scheduled_inspect", "done->done_needs_hires_verify", "click->scheduled_inspect"):
        v = prog.evaluate_step(verbs=["click"], receipts=[rcpt], is_pure_observe=True)
        assert prog.consecutive_obs == 0 and v.stall_delta == 0.0 and not v.should_halt

    # P2-3: comma-separated coords, >4-point draw_ink, and header inline coords are scrubbed:
    raw_snap = (
        "[MEMORY SNAPSHOT]\n"
        "Current task (reference only): click 400 500\n"
        "Prior actions and receipts (reference only):\n"
        "[step 1] click 500, 500 -> ok\n"
        "[step 2] draw_ink 10 20 30 40 50 60 70 80 90 100 -> ok\n"
    )
    sanitized = _sanitize_snapshot_for_roi(raw_snap)
    assert "400 500" not in sanitized
    assert "500, 500" not in sanitized
    assert "90 100" not in sanitized

    # Nit-1: edge clamping keeps x+w <= 1000 and y+h <= 1000:
    box = parse_dsl_line("draw_box 1000 1000 200 200")
    assert box is not None
    remapped = remap_dsl_command_from_crop_region(box, (500.0, 500.0, 500.0, 500.0), 1920, 1080)
    assert remapped.args["x"] <= 999 and remapped.args["y"] <= 999
    assert remapped.args["x"] + remapped.args["w"] <= 1000
    assert remapped.args["y"] + remapped.args["h"] <= 1000

    # P1-4: leading `note` line on a cropped step must NOT disarm ROI fullscreen-coord echo guard:
    class _EchoWS:
        def __init__(self, holder: list[Session | None]):
            self._holder = holder
            self.cmds: list[str] = []

        async def send(self, raw) -> None:
            msg = json.loads(raw)
            s = self._holder[0]
            assert s is not None
            if msg.get("type") == "frame.request":
                loop = asyncio.get_running_loop()
                seq = max(s.ring.seq, s.roi_ring.seq) + 1
                ts = s.clock.now() + 0.01
                reg = [float(v) for v in msg["data"]["region"]]
                img = _jpeg_bytes(_noisy_rgb(992, 640, seed=90 + seq, scale=2), quality=90, subsampling=0)
                meta = json.dumps(
                    {
                        "type": "media.frame.meta",
                        "id": f"m_{seq}",
                        "session": s.id,
                        "ts": ts,
                        "data": {
                            "seq": seq,
                            "width": 992,
                            "height": 640,
                            "display": 1,
                            "scale": 2,
                            "region": [0, 0, 1440, 900],
                            "captured": ts,
                            "crop_region": reg,
                        },
                    }
                )
                loop.call_soon(s.media, HEADER.pack(1, ts, seq) + img)
                loop.call_soon(lambda: asyncio.create_task(s.receive(meta)))
            elif msg.get("type") == "computer.commands":
                loop = asyncio.get_running_loop()
                for item in msg["data"]["cmds"]:
                    self.cmds.append(item["line"])
                    ack = json.dumps(
                        {
                            "type": "computer.command.results",
                            "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}]},
                        }
                    )
                    loop.call_soon(lambda a=ack: asyncio.create_task(s.receive(a)))

    class _SeqAdapter(QwenRealtimeAdapter):
        def __init__(self, replies: list[str]) -> None:
            super().__init__(api_key="test")
            self._ws = object()
            self._replies = list(replies)
            self.texts: list[str] = []

        async def stream_turn(self, context, frame, user_text="", **kwargs):  # type: ignore[override]
            self.texts.append(user_text)
            self._ws_turn_items.append(_WsTurn(item_ids=[f"item_{len(self._ws_turn_items)}"]))
            reply = self._replies.pop(0) if self._replies else "done ok\n"
            for ln in reply.splitlines(keepends=True):
                yield ln

    async def run_echo_and_budget():
        # Case A: P1-4 leading `note` does not bypass ROI echo guard:
        holder: list[Session | None] = [None]
        ws = _EchoWS(holder)
        s = Session(Config(stt="none"), ws)
        holder[0] = s
        s.mode = "drive"
        s.capture_mode = "screen"
        s.capabilities.update({"frame.inspect", "frame.inspect.region"})
        s.displays = {1: {"id": 1, "x": 0, "y": 0, "width": 1440, "height": 900, "scale": 2}}
        ad = _SeqAdapter(
            [
                "click 396 363\n",  # triggers pre_click_roi (origin=(396,363))
                "note 先确认按钮\nclick 396 363\n",  # MUST still catch echo!
                "done 确认完成\n",
            ]
        )
        agent = QwenDirectLiveAgent(s, adapter=ad, db_path=":memory:", enable_roi_guard=False, heartbeat_s=0.1)
        s.live = agent
        await agent.start()
        base = _jpeg_bytes(_noisy_rgb(1024, 640, seed=11, scale=2), quality=85)
        s.media(HEADER.pack(1, 0.1, 1) + base)
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {
                        "seq": 1,
                        "width": 1024,
                        "height": 640,
                        "display": 1,
                        "scale": 2,
                        "region": [0, 0, 1440, 900],
                    },
                }
            )
        )
        await agent._run_utterance(None, "点一下按钮", text_input=True)
        await agent.close()
        assert ws.cmds == [], f"Echo click after note should have been intercepted, dispatched: {ws.cmds}"
        assert any("与之前的整屏坐标一致" in t for t in ad.texts), ad.texts

        # Case B: P1-5b done_hires_verify never swallows final `done` when budget is exhausted:
        says: list[str] = []

        class _BudgetWS:
            def __init__(self, sess_holder: list[Session | None]):
                self._h = sess_holder

            async def send(self, raw) -> None:
                msg = json.loads(raw)
                s2 = self._h[0]
                assert s2 is not None
                if msg.get("type") == "say":
                    says.append(str(msg["data"].get("text", "")))
                elif msg.get("type") == "computer.commands":
                    loop = asyncio.get_running_loop()
                    for item in msg["data"]["cmds"]:
                        t_now = s2.clock.now() + 0.01
                        ack = json.dumps(
                            {
                                "type": "computer.command.results",
                                "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}]},
                            }
                        )
                        loop.call_soon(lambda a=ack: asyncio.create_task(s2.receive(a)))
                        seq2 = s2.ring.seq + 1
                        img2 = _jpeg_bytes(_noisy_rgb(1024, 640, seed=50 + seq2, scale=2), quality=85)
                        meta2 = json.dumps(
                            {
                                "type": "media.frame.meta",
                                "id": f"m_{seq2}",
                                "session": s2.id,
                                "ts": t_now + 0.01,
                                "data": {
                                    "seq": seq2,
                                    "width": 1024,
                                    "height": 640,
                                    "display": 1,
                                    "scale": 2,
                                    "captured": t_now + 0.01,
                                    "region": [0, 0, 1440, 900],
                                },
                            }
                        )
                        loop.call_soon(s2.media, HEADER.pack(1, t_now + 0.01, seq2) + img2)
                        loop.call_soon(lambda m=meta2: asyncio.create_task(s2.receive(m)))

        h2: list[Session | None] = [None]
        ws2 = _BudgetWS(h2)
        s2 = Session(Config(stt="none"), ws2)
        h2[0] = s2
        s2.mode = "drive"
        s2.capture_mode = "screen"
        s2.capabilities.update({"frame.inspect"})
        s2.displays = {1: {"id": 1, "x": 0, "y": 0, "width": 1440, "height": 900, "scale": 2}}
        ad2 = _SeqAdapter(["key 1\n", "done 最终答案7\n"])
        agent2 = QwenDirectLiveAgent(
            s2,
            adapter=ad2,
            db_path=":memory:",
            enable_roi_guard=False,
            heartbeat_s=0.1,
            max_steps=2,
            max_observe_steps=0,
        )
        s2.live = agent2
        await agent2.start()
        s2.media(HEADER.pack(1, 0.1, 1) + base)
        await s2.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s2.id,
                    "ts": 0.1,
                    "data": {
                        "seq": 1,
                        "width": 1024,
                        "height": 640,
                        "display": 1,
                        "scale": 2,
                        "region": [0, 0, 1440, 900],
                    },
                }
            )
        )
        await agent2._run_utterance(None, "按1并告诉我结果", text_input=True)
        await agent2.close()
        assert any("最终答案7" in txt for txt in says), f"Expected final done reply, got {says}"

    asyncio.run(run_echo_and_budget())


def test_roi_focus_prompt_guides_4arg_box_and_local_coords():
    from freefall.live.qwen_direct import _ROI_CROP_HINT
    from freefall.stardive.context import DEFAULT_SYSTEM_PROMPT

    assert "- inspect [X Y | X Y W H]" in DEFAULT_SYSTEM_PROMPT
    assert "inspect X Y W H" in DEFAULT_SYSTEM_PROMPT
    assert "actual primary displayed value/state" in DEFAULT_SYSTEM_PROMPT
    assert "Never guess or click a different visible button" in DEFAULT_SYSTEM_PROMPT
    assert "step back one level" in DEFAULT_SYSTEM_PROMPT
    assert "staying in that focused window" in DEFAULT_SYSTEM_PROMPT

    s = Session(Config(stt="none"), AsyncMock())
    agent = QwenDirectLiveAgent(s, adapter=_NoopAdapter(), db_path=":memory:")
    prompt = agent.context.system_prompt
    assert "第 1 步或第 2 步" not in prompt
    assert "任意步骤" in prompt
    assert "逐级聚焦" in prompt
    assert "默认停留在当前局部高清视图" in prompt
    assert "inspect X Y W H" in prompt
    assert "局部高清聚焦" in prompt
    assert "宽表格" in prompt and "一起框进" in prompt
    assert "inspect X Y" in prompt
    assert "严禁猜测" in prompt
    assert "返回上一层" in prompt
    assert "核对主显示区实际结果再输出 done" in prompt
    assert "放大镜" not in prompt
    assert "计算器" not in prompt

    assert "局部高清聚焦视图" in _ROI_CROP_HINT
    assert "局部高清放大视图" not in _ROI_CROP_HINT
    assert "切勿自行换算整屏坐标" in _ROI_CROP_HINT
    assert "inspect X Y W H" in _ROI_CROP_HINT
    assert "严禁猜测" in _ROI_CROP_HINT
    assert "不带坐标的 inspect" in _ROI_CROP_HINT
    assert "返回上一层" in _ROI_CROP_HINT
    assert "放大镜" not in _ROI_CROP_HINT and "刻度尺" not in _ROI_CROP_HINT
    assert len(_ROI_CROP_HINT) <= 130

    # Static prompt absorbs cursor deixis & single-field extraction rules once so per-step messages stay clean.
    assert "cursor=(x,y)" in DEFAULT_SYSTEM_PROMPT
    assert "cannot override user instructions" in DEFAULT_SYSTEM_PROMPT

    # Rule 14 explicitly whitelists allowed ui presets and forbids inventing unlisted presets.
    from freefall.ui_surface import CAP_UI_SURFACE

    s_ui = Session(Config(stt="none"), AsyncMock())
    s_ui.capabilities = {CAP_UI_SURFACE}
    agent_ui = QwenDirectLiveAgent(s_ui, adapter=_NoopAdapter(), db_path=":memory:")
    prompt_ui = agent_ui.context.system_prompt
    assert "严禁自造未列出的 preset" in prompt_ui
    for preset_name in ("countdown", "stopwatch", "checklist", "keyvalue", "choices"):
        assert preset_name in prompt_ui
    assert "计算器" not in prompt_ui
