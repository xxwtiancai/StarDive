"""Tests for general live context hygiene, UI preset validation, and key+/symbol dispatch."""

from __future__ import annotations

import asyncio
import io
import json
from PIL import Image

from freefall.live.qwen_direct import QwenDirectLiveAgent
from freefall.config import Config
from freefall.server.session import HEADER, Session
from freefall.stardive.adapters.qwen_realtime import QwenRealtimeAdapter


def _jpeg_bytes(img: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def test_unknown_ui_preset_raises_explicit_error_and_recovers_with_observe():
    """#4: Unknown ui preset raises explicit error and _run_utterance recovers via observe instead of failing turn."""
    import pytest
    from freefall.ui_surface import CAP_UI_SURFACE, SurfaceValidationError, normalize_ui_tool_args

    with pytest.raises(SurfaceValidationError, match="unsupported ui preset"):
        normalize_ui_tool_args({"preset": "calculator", "expression": "78+56-45"})

    class _UIWS:
        def __init__(self) -> None:
            self.says: list[str] = []

        async def send(self, text: str) -> None:
            msg = json.loads(text)
            if msg.get("type") == "say":
                self.says.append(str(msg.get("data", {}).get("text", "")))

    class _UIAdapter(QwenRealtimeAdapter):
        def __init__(self, responses: list[str]) -> None:
            super().__init__(api_key="test")
            self._ws = object()
            self._responses = list(responses)
            self.texts: list[str] = []

        async def stream_turn(self, context, frame, user_text="", **kwargs):  # type: ignore[override]
            self.texts.append(user_text)
            reply = self._responses.pop(0) if self._responses else "done ok\n"
            for line in reply.splitlines(keepends=True):
                yield line

    async def run():
        ws = _UIWS()
        s = Session(Config(stt="none"), ws)
        s.mode = "drive"
        s.capture_mode = "screen"
        s.capabilities = {CAP_UI_SURFACE}
        adapter = _UIAdapter(
            [
                'ui {"preset":"calculator","expression":"78+56-45"}\n',
                "done 已改为桌面操作完成\n",
            ]
        )
        agent = QwenDirectLiveAgent(s, adapter=adapter, db_path=":memory:", enable_roi_guard=False)
        s.live = agent
        await agent.start()
        img = Image.new("RGB", (1024, 640), (30, 35, 45))
        s.media(HEADER.pack(1, 0.1, 1) + _jpeg_bytes(img, quality=85))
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
        await agent._run_utterance(None, "算一下 78+56-45", text_input=True)
        await agent.close()
        return ws, adapter

    ws, adapter = asyncio.run(run())
    assert len(adapter.texts) == 2
    assert "ui 指令参数无效" in adapter.texts[1]
    assert any("已改为桌面操作完成" in t for t in ws.says)


def test_memory_compacted_summary_hygiene_and_active_goal_failure_isolation(tmp_path):
    """#5:
    - Corrupted leading fragment ('ge') & empty '- step 8: act=none | receipt=' are stripped from Compacted summary.
    - Non-executed 'scheduled_inspect' turns are filtered from evicted Compacted summary.
    - Long Compacted summary trims cleanly on line boundaries (never mid-word).
    - Pre-goal stale failures (step_id < primary_goal.step_id) do not leak into live_snapshot/build_recovery_packet.
    """
    from contextlib import closing
    from freefall.stardive.context import ColdMemoryStore, CompactionPolicy, ContextManager, workspace_scope_key

    db_path = tmp_path / "hygiene.sqlite"
    scope = workspace_scope_key("hygiene-test")

    with closing(ColdMemoryStore(db_path)) as store:
        # Seed legacy corrupted compacted.md (like real-world 'ge\n- step 8: act=none | receipt=')
        long_lines = ["ge", "- step 8: act=none | receipt="] + [
            f"- step {i}: act=click {100 + i} 200 | receipt=click->dispatched_check_new_frame" for i in range(10, 60)
        ]
        store.append_note(scope + "vfs/compacted.md", "\n".join(long_lines), scope=scope)
        ctx = ContextManager(
            policy=CompactionPolicy(max_hot_images=1, max_turns_before_compact=2),
            store=store,
            scope_key=scope,
        )
        # Seed stale failure from step 75 before a new active goal at step 930
        ctx._step_counter = 75
        ctx.remember_failure("click", "click 450 18", "post_permission_denied", x_norm=450, y_norm=18)
        ctx._step_counter = 930
        ctx.record_user_intent("用计算器算 78+56-45", step_id=930)
        # Add an intercepted scheduled_inspect turn & a real turn, trigger compaction
        r1 = ctx.start_turn(user_text="", frame=None)
        ctx.finish_turn(r1, "click 401 364", "click->scheduled_inspect")
        r2 = ctx.start_turn(user_text="", frame=None)
        ctx.finish_turn(r2, "click 401 363", "click->dispatched_check_new_frame")
        r3 = ctx.start_turn(user_text="", frame=None)
        ctx.finish_turn(r3, "click 434 363", "click->dispatched_check_new_frame")

        packet = ctx.build_recovery_packet()
        assert "\nge\n" not in packet
        assert "Compacted summary:\nge" not in packet
        assert "- step 8: act=none" not in packet
        assert "scheduled_inspect" not in packet
        assert "post_permission_denied" not in packet
        assert "avoid=(450,18)" not in packet
        assert "Failed actions & avoid zones" not in packet
        # PR #759 review P2-5: _window_header must also sanitize VFS vfs/compacted.md:
        assert "\nge\n" not in ctx._window_header
        assert "- step 8: act=none" not in ctx._window_header
        # Every line in Compacted summary must start cleanly (never mid-word):
        comp_section = packet.split("Compacted summary:\n", 1)[1].split("\nPrior actions", 1)[0]
        for ln in comp_section.splitlines():
            if ln.strip():
                assert ln.startswith(("- step ", "...")), f"corrupted summary line: {ln!r}"

        # PR #759 review P1-4: snapshot_durable_key must not freeze when only filtered pre-goal failures exist:
        k1 = ctx.snapshot_durable_key()
        ctx.remember_action("click 500 500", "ok")
        k2 = ctx.snapshot_durable_key()
        assert k1 != k2, f"snapshot_durable_key froze on filtered-out failures: {k1}"

        # PR #759 review P1-3: paused/asked keeps primary_goal.step_id boundary; done/cancelled/error returns {}:
        ctx.set_primary_goal_status("paused")
        assert ctx.snapshot_failures() == {}
        ctx.set_primary_goal_status("asked")
        assert ctx.snapshot_failures() == {}
        ctx._step_counter = 935
        ctx.remember_failure("click", "click 500 500", "stale_target", x_norm=500, y_norm=500)
        ctx.set_primary_goal_status("paused")
        assert len(ctx.snapshot_failures()) == 1
        for terminal_status in ("done", "cancelled", "error"):
            ctx.set_primary_goal_status(terminal_status)
            assert ctx.snapshot_failures() == {}, f"Expected empty failures on status={terminal_status}"

        # PR #759 review P2-7: multi-command turn ending in ->scheduled_inspect must NOT lose earlier note:
        ctx2 = ContextManager(
            policy=CompactionPolicy(max_hot_images=1, max_turns_before_compact=2),
            store=ColdMemoryStore(":memory:"),
            scope_key="multi-cmd-evict:",
        )
        m1 = ctx2.start_turn(user_text="", frame=None)
        ctx2.finish_turn(m1, "note 重要金额=1234\nclick 401 364", "note->note_in_session; click->scheduled_inspect")
        m2 = ctx2.start_turn(user_text="", frame=None)
        ctx2.finish_turn(m2, "click 401 363", "click->dispatched_check_new_frame")
        m3 = ctx2.start_turn(user_text="", frame=None)
        ctx2.finish_turn(m3, "done ok", "done->done")
        assert "重要金额=1234" in ctx2._compacted_summary


def test_key_plus_symbol_translation_and_unsupported_key_observe_feedback():
    """Bug #1 & PR #759 review P1-1 / P1-2:
    - Bare `key +` and `key plus` translate to `type "+"` (works across macOS, Windows US/zh-CN QWERTY
      drive/background, and Python local executor without Shift layout_vk refusal).
    - Modifier combos including spaced `+` (`cmd++`, `cmd + +`, `ctrl + +`, `shift + +`, `cmd+ +`)
      normalize to `press <mod>++`; malformed `cmd+++c` returns None (`unsupported_key`).
    - Single printable shifted symbols (`*`, `%`) translate to `type`.
    - Truly unsupported key names return None and recover via `unsupported_key` observe hint.
    """
    from freefall.commands import Command, parse_line
    from freefall.live.qwen_direct import dsl_to_stardive_line
    from freefall.stardive.dsl import parse_dsl_line

    for dsl, expected in [
        ("key +", 'type "+"'),
        ("key plus", 'type "+"'),
        ("key cmd++", "press cmd++"),
        ("key cmd + +", "press cmd++"),
        ("key cmd+ +", "press cmd++"),
        ("key ctrl + +", "press control++"),
        ("key shift + +", "press shift++"),
        ("key cmd+plus", "press cmd++"),
        ("key minus", "press -"),
        ("key *", 'type "*"'),
        ("key %", 'type "%"'),
    ]:
        cmd = parse_dsl_line(dsl)
        assert cmd is not None, f"DSL failed to parse: {dsl}"
        line = dsl_to_stardive_line(cmd, 1280, 800)
        assert line == expected, f"{dsl} -> {line!r}, expected {expected!r}"
        parsed = parse_line(line, width=1280, height=800)
        assert isinstance(parsed, Command), f"parse_line failed on {line!r}: {parsed!r}"

    for bad_dsl in ("key nonexistent_weird_key", "key cmd+++c"):
        bad_cmd = parse_dsl_line(bad_dsl)
        assert bad_cmd is not None
        assert dsl_to_stardive_line(bad_cmd, 1280, 800) is None

    class _KeyWS:
        def __init__(self) -> None:
            self.executed: list[str] = []
            self.says: list[str] = []

        async def send(self, text: str) -> None:
            msg = json.loads(text)
            mtype = msg.get("type")
            if mtype == "say":
                self.says.append(str(msg.get("data", {}).get("text", "")))
            elif mtype == "computer.commands":
                for item in msg["data"]["cmds"]:
                    self.executed.append(item["line"])
                    await holder[0].receive(
                        json.dumps(
                            {
                                "type": "computer.command.results",
                                "data": {"results": [{"cmd_id": item["cmd_id"], "ok": True, "via": "cg"}]},
                            }
                        )
                    )

    holder: list[Session | None] = [None]

    class _KeyAdapter(QwenRealtimeAdapter):
        def __init__(self, responses: list[str]) -> None:
            super().__init__(api_key="test")
            self._ws = object()
            self._responses = list(responses)
            self.texts: list[str] = []

        async def stream_turn(self, context, frame, user_text="", **kwargs):  # type: ignore[override]
            self.texts.append(user_text)
            reply = self._responses.pop(0) if self._responses else "done ok\n"
            for line in reply.splitlines(keepends=True):
                yield line

    async def run():
        ws = _KeyWS()
        s = Session(Config(stt="none"), ws)
        holder[0] = s
        s.mode = "drive"
        s.modes.add("drive")
        s.capture_mode = "screen"
        adapter = _KeyAdapter(["key +\n", "key nonexistent_weird_key\n", "done 已完成\n"])
        agent = QwenDirectLiveAgent(s, adapter=adapter, db_path=":memory:", enable_roi_guard=False)
        s.live = agent
        await agent.start()
        img = Image.new("RGB", (1024, 640), (30, 35, 45))
        s.media(HEADER.pack(1, 0.1, 1) + _jpeg_bytes(img, quality=85))
        await s.receive(
            json.dumps(
                {
                    "type": "media.frame.meta",
                    "id": "m_1",
                    "session": s.id,
                    "ts": 0.1,
                    "data": {"seq": 1, "width": 1024, "height": 640, "display": 1, "scale": 1},
                }
            )
        )
        await agent._run_utterance(None, "按一下加号", text_input=True)
        await agent.close()
        return ws, adapter

    ws, adapter = asyncio.run(run())
    assert ws.executed == ['type "+"']
    assert any("按键名称无效" in t for t in adapter.texts)
    assert any("已完成" in t for t in ws.says)


def test_valid_ui_preset_missing_param_gets_param_fix_hint_not_unsupported_preset_ban():
    """PR #759 review P2-8: valid preset missing required fields hints to fix fields instead of banning ui."""
    from freefall.ui_surface import CAP_UI_SURFACE

    class _UIWS:
        def __init__(self) -> None:
            self.says: list[str] = []

        async def send(self, text: str) -> None:
            msg = json.loads(text)
            if msg.get("type") == "say":
                self.says.append(str(msg.get("data", {}).get("text", "")))

    class _UIAdapter(QwenRealtimeAdapter):
        def __init__(self, responses: list[str]) -> None:
            super().__init__(api_key="test")
            self._ws = object()
            self._responses = list(responses)
            self.texts: list[str] = []

        async def stream_turn(self, context, frame, user_text="", **kwargs):  # type: ignore[override]
            self.texts.append(user_text)
            reply = self._responses.pop(0) if self._responses else "done ok\n"
            for line in reply.splitlines(keepends=True):
                yield line

    async def run():
        ws = _UIWS()
        s = Session(Config(stt="none"), ws)
        s.mode = "drive"
        s.capture_mode = "screen"
        s.capabilities = {CAP_UI_SURFACE}
        adapter = _UIAdapter(
            [
                'ui {"preset":"countdown","label":"煮面"}\n',
                "done 已修正\n",
            ]
        )
        agent = QwenDirectLiveAgent(s, adapter=adapter, db_path=":memory:", enable_roi_guard=False)
        s.live = agent
        await agent.start()
        img = Image.new("RGB", (1024, 640), (30, 35, 45))
        s.media(HEADER.pack(1, 0.1, 1) + _jpeg_bytes(img, quality=85))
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
        await agent._run_utterance(None, "帮我设个煮面倒计时", text_input=True)
        await agent.close()
        return adapter

    adapter = asyncio.run(run())
    assert len(adapter.texts) == 2
    assert "参数校验失败" in adapter.texts[1]
    assert "请勿重试无效 ui" not in adapter.texts[1]
