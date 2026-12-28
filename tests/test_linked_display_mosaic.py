"""Offline behavior tests for read-only linked-display mosaic composition and remapping."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import struct
from typing import AsyncIterator

import pytest
from PIL import Image

from freefall.config import Config
from freefall.live.qwen_direct import QwenDirectLiveAgent
from freefall.server.display_stream import SEGMENT, DisplayInbox, compose_linked_mosaic
from freefall.server.session import HEADER, Session
from freefall.stardive.adapters.base import ModelSessionAdapter, TurnTelemetry
from freefall.stardive.dsl import parse_dsl_line
from freefall.stardive.vision import remap_dsl_command_from_mosaic
from freefall.types import Frame


def _jpeg(w: int = 800, h: int = 500, color=(200, 210, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _push_segment(
    s: Session,
    *,
    display: int,
    seq: int,
    source_seq: int,
    priority: int,
    width: int,
    height: int,
    color=(200, 210, 220),
    ts: float = 1.0,
) -> None:
    meta = json.dumps({"seq": seq, "width": width, "height": height, "display": display, "scale": 1}).encode("utf-8")
    body = struct.pack(">H", len(meta)) + meta + _jpeg(width, height, color=color)
    digest = hashlib.sha256(body).digest()
    first = True
    offset = 0
    while offset < len(body):
        chunk = body[offset : offset + 4096]
        pkt = HEADER.pack(4, ts, seq) + SEGMENT.pack(display, offset, len(body), priority, source_seq)
        if first:
            pkt += digest
            first = False
        s.media(pkt + chunk)
        offset += len(chunk)


def test_mosaic_pixel_ground_truth_gutter_boundary_and_degenerate_dimension_bounds():
    active = Frame(_jpeg(800, 500, (30, 40, 50)), 800, 500, 1.0, seq=1, meta={"display": 1, "ordinal": 1})
    ref = Frame(_jpeg(640, 400, (120, 140, 160)), 640, 400, 1.0, seq=2, meta={"display": 2, "ordinal": 2})

    mosaic = compose_linked_mosaic(active, [ref])
    assert mosaic.canvas_width == 1000  # 800 + 8 gap + 192 strip
    assert mosaic.canvas_height == 500
    assert mosaic.main_width == 800

    # Active midpoint (400/1000 in mosaic) maps precisely to active (500, 500).
    h_mid = mosaic.map_point(400, 500)
    assert h_mid.kind == "active" and h_mid.x_norm == 500 and h_mid.y_norm == 500

    # P1-6: gutter starts at pixel 800 (x_norm=800 in 1000px canvas) -> must NOT map to active display!
    assert mosaic.map_point(800, 500).kind == "gutter"
    assert mosaic.map_point(804, 500).kind == "gutter"

    # Thumbnail center hits read-only reference display 2.
    h_thumb = mosaic.map_point(900, 250)
    assert h_thumb.kind == "thumbnail" and h_thumb.display_id == 2 and h_thumb.ordinal == 2

    # P1-5: active display right-side pointer (900, 250) projects to (720, 250) in 1000x500 mosaic.
    assert mosaic.map_active_point(900, 250) == (720, 250)

    # P1-6: single-step rounding avoids double-rounding drift on 1088x704 -> 1357x704.
    act_1088 = Frame(_jpeg(1088, 704), 1088, 704, 1.0, seq=3, meta={"display": 1, "ordinal": 1})
    m1088 = compose_linked_mosaic(act_1088, [ref])
    assert m1088.map_point(799, 500).x_norm == round((799 * m1088.canvas_width / 1000.0) * 1000.0 / 1088.0)

    # P1-7: short active display caps fitted slots cleanly without raising ValueError;
    # ultra-short height (8px) raises ValueError cleanly for caller fallback.
    short = Frame(_jpeg(320, 160), 320, 160, 1.0, seq=4, meta={"display": 1, "ordinal": 1})
    refs_4 = [
        Frame(_jpeg(64, 40), 64, 40, 1.0, seq=i + 10, meta={"display": i + 2, "ordinal": i + 2}) for i in range(4)
    ]
    fitted = compose_linked_mosaic(short, refs_4)
    assert 1 <= len(fitted.thumbnails) < 4
    tiny = Frame(_jpeg(800, 8), 800, 8, 1.0, seq=5, meta={"display": 1, "ordinal": 1})
    with pytest.raises(ValueError):
        compose_linked_mosaic(tiny, [ref])


def test_remap_dsl_command_from_mosaic_covers_all_coord_verbs_and_rewrites_raw():
    active = Frame(_jpeg(800, 500), 800, 500, 1.0, seq=1, meta={"display": 1, "ordinal": 1})
    ref = Frame(_jpeg(640, 400), 640, 400, 1.0, seq=2, meta={"display": 2, "ordinal": 2})
    mosaic = compose_linked_mosaic(active, [ref])

    # Active pane coordinates remap cleanly AND rewrite cmd.raw (Missed #2).
    c_click, err = remap_dsl_command_from_mosaic(parse_dsl_line("click 400 250"), mosaic)
    assert err is None and c_click.args["x"] == 500 and c_click.args["y"] == 250 and c_click.raw == "click 500 250"

    c_copy, err = remap_dsl_command_from_mosaic(parse_dsl_line("copy 400 250 80 50"), mosaic)
    assert err is None and c_copy.args["x"] == 500 and c_copy.args["w"] == 100

    c_circle, err = remap_dsl_command_from_mosaic(parse_dsl_line("draw_circle 400 250 25"), mosaic)
    assert err is None and c_circle.args["x"] == 500 and c_circle.args["y"] == 250

    c_insp, err = remap_dsl_command_from_mosaic(parse_dsl_line("inspect 400 250"), mosaic)
    assert err is None and c_insp.args["x"] == 500 and c_insp.args["y"] == 250

    c_insp_box, err = remap_dsl_command_from_mosaic(parse_dsl_line("inspect 200 200 200 100"), mosaic)
    assert err is None and c_insp_box.args == {"x": 250, "y": 200, "w": 250, "h": 100}
    assert c_insp_box.raw == "inspect 250 200 250 100"

    # Thumbnail targets are strictly rejected across copy, drag, draw_*, and inspect (P1-4).
    _, err_copy_ro = remap_dsl_command_from_mosaic(parse_dsl_line("copy 900 250 50 50"), mosaic)
    assert err_copy_ro == "read_only_display"
    _, err_drag_ro = remap_dsl_command_from_mosaic(parse_dsl_line("drag 400 250 900 250"), mosaic)
    assert err_drag_ro == "read_only_display"
    _, err_insp_ro = remap_dsl_command_from_mosaic(parse_dsl_line("inspect 900 250"), mosaic)
    assert err_insp_ro == "inspect_readonly_thumb"
    _, err_insp_box_overlap = remap_dsl_command_from_mosaic(parse_dsl_line("inspect 700 200 200 100"), mosaic)
    assert err_insp_box_overlap == "inspect_readonly_thumb"
    _, err_insp_box_ro = remap_dsl_command_from_mosaic(parse_dsl_line("inspect 850 200 100 100"), mosaic)
    assert err_insp_box_ro == "inspect_readonly_thumb"


class _MosaicStubAdapter(ModelSessionAdapter):
    arch = "realtime_ws"
    model = "qwen3.8-omni-flash-realtime"
    name = "stub:mosaic"

    def __init__(self, replies: list[str], *, on_turn=None) -> None:
        super().__init__()
        self._replies = list(replies)
        self._on_turn = on_turn
        self.seen_frames: list[tuple[int, int]] = []
        self.seen_texts: list[str] = []

    async def stream_turn(
        self, *, context, frame, user_text, audio_pcm=None, audio_wav=None, cancel_event=None
    ) -> AsyncIterator[str]:
        if frame is not None:
            self.seen_frames.append((frame.src_width, frame.src_height))
        self.seen_texts.append(user_text)
        if self._on_turn is not None:
            self._on_turn(len(self.seen_texts))
        txt = self._replies.pop(0) if self._replies else "done ok\n"
        self.last_telemetry = TurnTelemetry(
            model=self.model,
            arch=self.arch,
            audio_mode="text",
            ttft_ms=10.0,
            raw_text=txt,
        )
        for ch in txt:
            yield ch


class _MosaicFakeWS:
    def __init__(self, holder: list[Session | None]) -> None:
        self._holder = holder
        self.sent_cmds: list[str] = []
        self.says: list[str] = []

    async def send(self, raw) -> None:
        msg = json.loads(raw) if isinstance(raw, str) else {}
        s = self._holder[0]
        if msg.get("type") == "say":
            self.says.append((msg.get("data") or {}).get("text", ""))
        if s is None or msg.get("type") != "computer.commands":
            return
        for item in (msg.get("data") or {}).get("cmds") or []:
            self.sent_cmds.append(item["line"])
            s.resolve(item["cmd_id"], {"ok": True, "at": 2.0, "observed": {"via": "hid-events"}})


def test_mosaic_halts_subsequent_typing_after_readonly_thumbnail_and_excludes_refs_from_history():
    """P0-1 + P0-3 + Missed #2 + Missed #3: thumbnail hit stops follow-up type/key, history stays active-only."""

    async def _run():
        holder: list[Session | None] = [None]
        ws = _MosaicFakeWS(holder)
        s = Session(Config(stt="none"), ws)
        holder[0] = s
        s.owner = True
        s.mode = "drive"
        s.modes.add("drive")
        s.capture_mode = "screen"
        s.displays = {
            1: {"id": 1, "width_pt": 800, "height_pt": 500, "scale": 1, "origin": [0, 0]},
            2: {"id": 2, "width_pt": 640, "height_pt": 400, "scale": 1, "origin": [800, 0]},
        }
        s.display_inbox = DisplayInbox(list(s.displays.values()))

        # Turn 1: model clicks read-only thumb AND tries to follow with `type test` -> MUST halt before typing!
        # Turn 2: model clicks active center (400,250 in mosaic -> 500,250 active) then done.
        adapter = _MosaicStubAdapter(["click 900 250\ntype test\n", "click 400 250\n", "done clicked\n"])
        agent = QwenDirectLiveAgent(
            s, "raixis:qwen3.8-omni-flash-realtime", adapter=adapter, max_steps=3, heartbeat_s=0.15
        )
        s.live = agent
        await agent.start()

        _push_segment(s, display=1, seq=1, source_seq=1, priority=2, width=800, height=500, color=(30, 50, 70))
        _push_segment(s, display=2, seq=2, source_seq=1, priority=3, width=640, height=400, color=(150, 120, 90))
        await s.receive(
            json.dumps(
                {
                    "type": "client.state",
                    "id": "cs_1",
                    "session": s.id,
                    "ts": 1.0,
                    "data": {"held": [], "frontmost_app": None, "pointer": {"x": 720, "y": 125}},
                }
            )
        )

        await agent._run_utterance(None, "fill on right screen", text_input=True)
        assert ws.sent_cmds == []  # P0-1: zero wire commands leaked after thumbnail refusal
        assert any("只读参考屏" in txt for txt in ws.says)

        # Turn 2: click active display + verify history recalls active-only frame (800x500, never 1000x500).
        await agent._run_utterance(None, "click center of left screen", text_input=True)
        await agent.context.writes.join()
        recalled = await agent.context.recall(1)
        actions = list(agent.context._live_actions)
        await agent.close()
        return ws, adapter, recalled, actions

    ws, adapter, recalled, actions = asyncio.run(_run())
    assert adapter.seen_frames[0] == (1000, 500)
    # P1-5: cursor=(720,250) projected into mosaic coords, NOT raw (900,250).
    assert "cursor=(720,250)" in adapter.seen_texts[0]
    # Active click remapped from mosaic 400,250 -> active 500,250 -> pixel 400,125 on 800x500.
    assert ws.sent_cmds == ["click 400 125"]
    # Missed #2: action memory records active-display 500 250, never mosaic 400 250.
    assert any("click 500 250" in a for a in actions)
    assert all("click 400 250" not in a for a in actions)
    # P0-3: recalled history frame contains active display only (800x500), never reference mosaic (1000x500).
    assert recalled is not None
    assert recalled.src_width == 800 and recalled.src_height == 500


def test_mosaic_cross_screen_write_checks_reference_freshness_and_prioritizes_mentioned_sixth_screen():
    """P1-1 + P2-1 + P1-7: stale reference blocks write; 6th screen mentioned enters mosaic; tiny frame falls back."""

    async def _run():
        holder: list[Session | None] = [None]
        ws = _MosaicFakeWS(holder)
        s = Session(Config(stt="none"), ws)
        holder[0] = s
        s.owner = True
        s.mode = "drive"
        s.modes.add("drive")
        s.capture_mode = "screen"
        s.displays = {
            i: {"id": i, "width_pt": 800, "height_pt": 500, "scale": 1, "origin": [(i - 1) * 800, 0]}
            for i in range(1, 7)
        }
        s.display_inbox = DisplayInbox(list(s.displays.values()))

        # Replace display 2 JPEG right as model finishes reading turn 1, before `type 42` dispatches!
        def _mutate_ref2(turn_idx: int) -> None:
            if turn_idx == 1:
                _push_segment(
                    s, display=2, seq=99, source_seq=2, priority=3, width=640, height=400, color=(10, 200, 10), ts=2.0
                )

        adapter = _MosaicStubAdapter(
            ['type "42"\n', "done aborted\n", "done saw screen 6\n", "done fallback tiny\n"],
            on_turn=_mutate_ref2,
        )
        agent = QwenDirectLiveAgent(
            s, "raixis:qwen3.8-omni-flash-realtime", adapter=adapter, max_steps=2, heartbeat_s=0.15
        )
        s.live = agent
        await agent.start()

        _push_segment(s, display=1, seq=1, source_seq=1, priority=2, width=800, height=500, color=(30, 50, 70))
        for disp in range(2, 7):
            _push_segment(
                s, display=disp, seq=disp, source_seq=1, priority=3, width=640, height=400, color=(disp * 30, 80, 120)
            )

        # P1-1: Cross-screen write referencing screen 2 must NOT type when screen 2 changed mid-turn.
        await agent._run_utterance(None, "把第2屏金额填入第1屏", text_input=True)
        assert ws.sent_cmds == []

        # P2-1: Mentioning screen 6 among 6 screens MUST include screen 6 in the 4-thumbnail strip + note hidden count.
        await agent._run_utterance(None, "查看第6屏", text_input=True)
        assert "只读参考屏(" in adapter.seen_texts[-1]
        assert "6" in adapter.seen_texts[-1].split("只读参考屏(")[1].split(")")[0]
        assert "另有 1 块参考屏未在本帧展示" in adapter.seen_texts[-1]

        # P1-7: Degenerate 800x8 active frame gracefully falls back to single screen without crashing turn.
        _push_segment(s, display=1, seq=120, source_seq=2, priority=2, width=800, height=8, color=(90, 90, 90), ts=3.0)
        await agent._run_utterance(None, "check tiny frame", text_input=True)
        assert agent.stats["last_error"] == ""
        assert adapter.seen_frames[-1] == (800, 8)
        await agent.close()

    asyncio.run(_run())
