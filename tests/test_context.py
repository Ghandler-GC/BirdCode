from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

import pytest
from runtime_support import ScriptedChatModel

from birdcode.context.manager import (
    AGGREGATE_CHAR_LIMIT,
    KEEP_MAX_TOKENS,
    KEEP_RECENT_TOKENS,
    MIN_KEEP_MESSAGES,
    PERSISTED_TAG,
    SINGLE_RESULT_CHAR_LIMIT,
    CompactCircuitBreaker,
    _align_keep_start_to_tool_pair,
    _compute_keep_start_index,
    apply_tool_result_budget,
    auto_compact,
    build_compact_messages,
    cleanup_tool_results,
    compute_compact_threshold,
    create_replacement_state,
    ensure_session_dir,
    extract_summary,
    make_persisted_preview,
    persist_tool_result,
    should_auto_compact,
)
from birdcode.conversation import (
    _CHARS_PER_TOKEN,
    ConversationManager,
    Message,
    ToolResultBlock,
    ToolUseBlock,
    estimate_tokens,
)

# ---------------------------------------------------------------------------
# persist_tool_result
# ---------------------------------------------------------------------------

class TestPersistToolResult:
    def test_writes_file(self, tmp_path: Path) -> None:
        fp = persist_tool_result("toolu_001", "hello world", tmp_path)
        assert fp.exists()
        assert fp.read_text() == "hello world"

    def test_content_addressed_for_reused_tool_id(self, tmp_path: Path) -> None:
        first = persist_tool_result("toolu_002", "first", tmp_path)
        second = persist_tool_result("toolu_002", "second", tmp_path)

        assert first != second
        assert first.read_text() == "first"
        assert second.read_text() == "second"

    def test_untrusted_tool_id_cannot_escape_storage_root(
        self, tmp_path: Path
    ) -> None:
        storage = tmp_path / "tool-results"
        storage.mkdir()

        result = persist_tool_result("../../escaped", "secret", storage)

        assert result.parent.resolve() == storage.resolve()
        assert result.read_text(encoding="utf-8") == "secret"
        assert not (tmp_path / "escaped.txt").exists()

    @pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits are not Windows ACLs")
    def test_persisted_result_is_private(self, tmp_path: Path) -> None:
        result = persist_tool_result("toolu_private", "secret", tmp_path)

        assert stat.S_IMODE(result.stat().st_mode) == 0o600

# ---------------------------------------------------------------------------
# make_persisted_preview
# ---------------------------------------------------------------------------

class TestMakePersistedPreview:
    def test_contains_tag_and_path(self, tmp_path: Path) -> None:
        content = "x" * 10_000
        preview = make_persisted_preview(content, tmp_path / "test.txt")
        assert preview.startswith(PERSISTED_TAG)
        assert "test.txt" in preview
        assert "</persisted-output>" in preview

    def test_preview_truncated(self, tmp_path: Path) -> None:
        content = "a" * 5_000
        preview = make_persisted_preview(content, tmp_path / "test.txt")
        lines = preview.split("\n")
        preview_lines = [l for l in lines if l.startswith("aaa")]
        # 开头 1500 + 结尾 500，总量仍为 2KB。
        assert [len(line) for line in preview_lines] == [1_500, 500]

# ---------------------------------------------------------------------------
# apply_tool_result_budget
# ---------------------------------------------------------------------------

class TestApplyToolResultBudget:
    def test_single_oversized_persisted(self, tmp_path: Path) -> None:
        conv = ConversationManager()
        big_content = "x" * (SINGLE_RESULT_CHAR_LIMIT + 100)
        conv.history.append(
            Message(
                role="user",
                content="",
                tool_results=[
                    ToolResultBlock(
                        tool_use_id="toolu_big",
                        content=big_content,
                    )
                ],
            )
        )
        state = create_replacement_state()

        api_conv, records = apply_tool_result_budget(conv, tmp_path, state)

        tr = api_conv.history[0].tool_results[0]
        assert tr.content.startswith(PERSISTED_TAG)
        persisted = list(tmp_path.glob("*.txt"))
        assert len(persisted) == 1
        assert persisted[0].read_text(encoding="utf-8") == big_content
        assert conv.history[0].tool_results[0].content == big_content  # 原始内容未被改动
        assert len(records) == 1 and records[0].tool_use_id == "toolu_big"

    def test_missing_persisted_result_is_recreated_from_authoritative_content(
        self, tmp_path: Path
    ) -> None:
        content = "x" * (SINGLE_RESULT_CHAR_LIMIT + 100)
        conv = ConversationManager(
            history=[
                Message(
                    role="user",
                    content="",
                    tool_results=[
                        ToolResultBlock(tool_use_id="toolu_recreate", content=content)
                    ],
                )
            ]
        )
        state = create_replacement_state()
        first, _ = apply_tool_result_budget(conv, tmp_path, state)
        preview = first.history[0].tool_results[0].content
        stored = Path(preview.split("完整内容已保存到：\n", 1)[1].split("\n", 1)[0])
        stored.unlink()

        second, _ = apply_tool_result_budget(conv, tmp_path, state)
        replacement = second.history[0].tool_results[0].content
        recreated = Path(
            replacement.split("完整内容已保存到：\n", 1)[1].split("\n", 1)[0]
        )

        assert recreated.exists()
        assert recreated.read_text(encoding="utf-8") == content

    def test_under_limit_untouched(self, tmp_path: Path) -> None:
        conv = ConversationManager()
        small_content = "x" * 100
        conv.history.append(
            Message(
                role="user",
                content="",
                tool_results=[
                    ToolResultBlock(tool_use_id="toolu_sm", content=small_content)
                ],
            )
        )
        state = create_replacement_state()

        api_conv, records = apply_tool_result_budget(conv, tmp_path, state)

        tr = api_conv.history[0].tool_results[0]
        assert tr.content == small_content
        assert not (tmp_path / "toolu_sm.txt").exists()
        assert records == []
        assert "toolu_sm" in state.seen_ids
        assert "toolu_sm" not in state.replacements

    def test_aggregate_limit(self, tmp_path: Path) -> None:
        conv = ConversationManager()
        results = []
        for i in range(5):
            results.append(
                ToolResultBlock(
                    tool_use_id=f"toolu_agg_{i}",
                    content="x" * (AGGREGATE_CHAR_LIMIT // 4),
                )
            )
        conv.history.append(Message(role="user", content="", tool_results=results))
        state = create_replacement_state()

        api_conv, _ = apply_tool_result_budget(conv, tmp_path, state)

        total = sum(len(tr.content) for tr in api_conv.history[0].tool_results)
        assert total <= AGGREGATE_CHAR_LIMIT
        # 原始内容未被改动
        orig_total = sum(len(tr.content) for tr in conv.history[0].tool_results)
        assert orig_total == 5 * (AGGREGATE_CHAR_LIMIT // 4)

    def test_aggregate_limit_preserves_independent_result_messages(
        self, tmp_path: Path
    ) -> None:
        conv = ConversationManager()
        for index in range(5):
            conv.add_tool_results_message(
                [
                    ToolResultBlock(
                        tool_use_id=f"toolu_independent_{index}",
                        content="x" * (AGGREGATE_CHAR_LIMIT // 4),
                    )
                ],
                message_id=f"result-message-{index}",
            )
        state = create_replacement_state()

        api_conv, _ = apply_tool_result_budget(conv, tmp_path, state)

        assert len(api_conv.history) == 5
        assert all(len(message.tool_results) == 1 for message in api_conv.history)
        assert [message.message_id for message in api_conv.history] == [
            f"result-message-{index}" for index in range(5)
        ]
        assert sum(
            len(message.tool_results[0].content) for message in api_conv.history
        ) <= AGGREGATE_CHAR_LIMIT

    def test_already_persisted_skipped(self, tmp_path: Path) -> None:
        conv = ConversationManager()
        persisted_content = f"{PERSISTED_TAG}\nalready persisted\n</persisted-output>"
        conv.history.append(
            Message(
                role="user",
                content="",
                tool_results=[
                    ToolResultBlock(tool_use_id="toolu_done", content=persisted_content)
                ],
            )
        )
        state = create_replacement_state()

        api_conv, _ = apply_tool_result_budget(conv, tmp_path, state)

        tr = api_conv.history[0].tool_results[0]
        assert tr.content == persisted_content
        # 外部已预先打过标签的结果同样会被记录到 state.replacements 中，
        # 这样后续重复应用时仍能保持逐字节一致。
        assert state.replacements["toolu_done"] == persisted_content

# ---------------------------------------------------------------------------
# compute_compact_threshold
# ---------------------------------------------------------------------------

class TestComputeCompactThreshold:
    def test_auto_threshold(self) -> None:
        assert compute_compact_threshold(200_000) == 167_000

    def test_manual_threshold(self) -> None:
        assert compute_compact_threshold(200_000, manual=True) == 177_000

    def test_smaller_window(self) -> None:
        assert compute_compact_threshold(128_000) == 95_000

# ---------------------------------------------------------------------------
# should_auto_compact
# ---------------------------------------------------------------------------

class TestShouldAutoCompact:
    def test_below_threshold(self) -> None:
        assert not should_auto_compact(100_000, 200_000)

    def test_at_threshold(self) -> None:
        assert should_auto_compact(167_000, 200_000)

    def test_above_threshold(self) -> None:
        assert should_auto_compact(180_000, 200_000)

# ---------------------------------------------------------------------------
# extract_summary
# ---------------------------------------------------------------------------

class TestExtractSummary:
    def test_extracts_between_tags(self) -> None:
        output = "<analysis>blah</analysis>\n<summary>\nthe summary\n</summary>"
        assert extract_summary(output) == "the summary"

    def test_no_tags_returns_full(self) -> None:
        output = "no tags here"
        assert extract_summary(output) == output

    def test_only_summary_tag(self) -> None:
        output = "<summary>just this</summary>"
        assert extract_summary(output) == "just this"

# ---------------------------------------------------------------------------
# CompactCircuitBreaker
# ---------------------------------------------------------------------------

class TestCompactCircuitBreaker:
    def test_starts_closed(self) -> None:
        breaker = CompactCircuitBreaker()
        assert not breaker.is_open()

    def test_opens_after_max_failures(self) -> None:
        breaker = CompactCircuitBreaker(max_failures=3)
        breaker.record_failure()
        breaker.record_failure()
        assert not breaker.is_open()
        breaker.record_failure()
        assert breaker.is_open()

    def test_success_resets(self) -> None:
        breaker = CompactCircuitBreaker(max_failures=3)
        breaker.record_failure()
        breaker.record_failure()
        breaker.record_success()
        assert not breaker.is_open()
        breaker.record_failure()
        assert not breaker.is_open()

# ---------------------------------------------------------------------------
# build_compact_messages
# ---------------------------------------------------------------------------

class TestBuildCompactMessages:
    def test_basic_structure(self) -> None:
        msgs = build_compact_messages("the summary")
        assert len(msgs) == 1
        assert msgs[0].role == "user"
        assert msgs[0].content.startswith(
            "以下摘要替代了较早的对话，可能省略细节；缺少关键依据时重新查证。\n\n"
        )
        assert "the summary" in msgs[0].content

# ---------------------------------------------------------------------------
# 会话目录管理
# ---------------------------------------------------------------------------

class TestSessionDir:
    def test_ensure_creates_dir(self, tmp_path: Path) -> None:
        session_dir = ensure_session_dir(str(tmp_path))
        assert session_dir.exists()
        assert session_dir.is_dir()

    def test_cleanup(self, tmp_path: Path) -> None:
        session_dir = ensure_session_dir(str(tmp_path))
        (session_dir / "test.txt").write_text("data")
        assert len(list(session_dir.iterdir())) == 1

        cleanup_tool_results(session_dir)
        assert session_dir.exists()
        assert len(list(session_dir.iterdir())) == 0


# ---------------------------------------------------------------------------
# 真实用量锚点 + 增量估算（current_tokens）
# ---------------------------------------------------------------------------

class TestUsageAnchor:
    def test_cold_start_falls_back_to_char_estimate(self) -> None:
        """尚无锚点时：current_tokens 按字符数对整段历史进行估算。"""
        conv = ConversationManager()
        conv.add_user_message("x" * 350)
        assert conv.baseline_tokens == 0
        # 350 个字符 / 3.5 == 100 个 token，与对历史调用 estimate_tokens 的结果一致。
        assert conv.current_tokens() == estimate_tokens(conv.history) == 100

    def test_anchor_aggregates_all_usage_components(self) -> None:
        """baseline = input + cache_read + cache_creation + output。"""
        conv = ConversationManager()
        conv.add_user_message("hi")
        conv.record_usage_anchor(
            input_tokens=1000,
            output_tokens=200,
            cache_read=5000,
            cache_creation=300,
        )
        assert conv.baseline_tokens == 1000 + 5000 + 300 + 200
        assert conv.anchor_count == len(conv.history)
        # last_input_tokens 与之保持同步，以兼容旧的读取方。
        assert conv.last_input_tokens == conv.baseline_tokens

    def test_current_tokens_is_baseline_plus_increment(self) -> None:
        """存在锚点时，只对锚点之后追加的消息进行估算。"""
        conv = ConversationManager()
        conv.add_user_message("first turn")
        conv.record_usage_anchor(input_tokens=8000, output_tokens=100)
        baseline = conv.baseline_tokens  # 8100

        # 还没有新消息 -> 正好等于基准值（不会重新估算历史）。
        assert conv.current_tokens() == baseline

        # 追加一条 700 个字符的 tool result -> 在基准之上再加 200 个估算 token。
        conv.add_tool_results_message(
            [ToolResultBlock(tool_use_id="t1", content="y" * 700)]
        )
        assert conv.current_tokens() == baseline + 200
        # 锚点之前的消息通过基准值采信，不再重复计数。
        increment = estimate_tokens(conv.history[conv.anchor_count:])
        assert increment == 200

    def test_anchor_beats_char_estimate_after_cache_hit(self) -> None:
        """命中缓存后，真实 input（很小）所对应的锚点会低于同一段大历史按字符的估算值，
        这样就不会把缓存命中的 token 重复多算。"""
        conv = ConversationManager()
        conv.add_user_message("z" * 35000)  # 按字符估算会得到 10000 个 token
        # 缓存命中：prompt 的大部分是从缓存读取的，真实 input 很小。
        conv.record_usage_anchor(
            input_tokens=200, output_tokens=50, cache_read=9000
        )
        # 锚点反映真实的 9250，而不是被夸大的按字符估算值。
        assert conv.current_tokens() == 9250
        assert conv.current_tokens() < estimate_tokens(conv.history)

    def test_replace_history_resets_anchor(self) -> None:
        """压缩会清除锚点，使下一次检查从冷启动开始。"""
        conv = ConversationManager()
        conv.add_user_message("old turn")
        conv.record_usage_anchor(input_tokens=9000, output_tokens=100)
        assert conv.baseline_tokens > 0

        conv.replace_history([Message(role="user", content="summary " + "s" * 70)])
        assert conv.baseline_tokens == 0
        assert conv.anchor_count == 0
        assert conv.last_input_tokens == 0
        # 此时回退到按字符估算已被摘要后的历史。
        assert conv.current_tokens() == estimate_tokens(conv.history)


class TestEstimateTokens:
    def test_empty(self) -> None:
        assert estimate_tokens([]) == 0

    def test_counts_text_thinking_tools_and_results(self) -> None:
        from birdcode.conversation import ThinkingBlock

        msgs = [
            Message(role="user", content="a" * 35),
            Message(
                role="assistant",
                content="b" * 35,
                thinking_blocks=[ThinkingBlock(thinking="c" * 35, signature="sig")],
                tool_uses=[ToolUseBlock("id", "Tool", {"k": "v"})],
            ),
            Message(
                role="user",
                content="",
                tool_results=[ToolResultBlock(tool_use_id="id", content="d" * 35)],
            ),
        ]
        # text(35) + text(35)+thinking(35)+工具名/参数 + result(35)
        est = estimate_tokens(msgs)
        # 下界：仅这四个 35 字符的块就是 140 个字符 / 3.5 = 40。
        assert est >= int(140 / _CHARS_PER_TOKEN)


# ---------------------------------------------------------------------------
# 流式用量 -> 锚点流水线（cache 字段透传）
# ---------------------------------------------------------------------------

class TestStreamUsageCacheFields:
    def test_stream_end_carries_cache_fields(self) -> None:
        from birdcode.tools.base import StreamEnd

        end = StreamEnd(
            stop_reason="end_turn",
            input_tokens=1,
            output_tokens=2,
            cache_read=3,
            cache_creation=4,
        )
        assert end.cache_read == 3 and end.cache_creation == 4

# ---------------------------------------------------------------------------
# 保留最近原文的窗口：keepStartIndex 计算 + 工具配对
# ---------------------------------------------------------------------------

# _CHARS_PER_TOKEN == 3.5，所以一条 N*3.5 个字符的消息估算约为 N 个 token。
def _user(text_tokens: int) -> Message:
    return Message(role="user", content="u" * int(text_tokens * _CHARS_PER_TOKEN))


def _assistant(text_tokens: int) -> Message:
    return Message(role="assistant", content="a" * int(text_tokens * _CHARS_PER_TOKEN))


class TestComputeKeepStartIndex:
    def test_empty_history(self) -> None:
        assert _compute_keep_start_index([]) == 0

    def test_stops_at_token_floor(self) -> None:
        # 10 条消息，每条约 4000 个 token。从尾部往前走，走到第 3 条时
        # 累计达到约 12000 >= KEEP_RECENT_TOKENS（10000）便停止 -> 保留最后 3 条。
        msgs = [_user(4000) for _ in range(10)]
        keep_start = _compute_keep_start_index(msgs)
        kept = msgs[keep_start:]
        assert len(kept) == 3
        assert keep_start == 7
        assert estimate_tokens(kept) >= KEEP_RECENT_TOKENS

    def test_message_floor_when_tail_is_tiny(self) -> None:
        # 极小的消息永远达不到 token 下限，所以最终是保底的 MIN_KEEP_MESSAGES
        # 条数停止了遍历。
        msgs = [_user(50) for _ in range(20)]
        keep_start = _compute_keep_start_index(msgs)
        assert len(msgs[keep_start:]) == MIN_KEEP_MESSAGES
        assert keep_start == 20 - MIN_KEEP_MESSAGES

    def test_max_cap_stops_swallowing_history(self) -> None:
        # 一条超大的尾部消息（> KEEP_MAX_TOKENS）会被保留（永远不会拒绝
        # 最后一条消息），但遍历会在把更早的消息纳入之前就停止。
        big = _user(KEEP_MAX_TOKENS // 1000 * 1000 + 5000)
        msgs = [_user(4000) for _ in range(6)] + [big]
        keep_start = _compute_keep_start_index(msgs)
        assert keep_start == len(msgs) - 1  # 只保留那条超大的尾部消息
        assert estimate_tokens(msgs[keep_start:]) > KEEP_MAX_TOKENS

    def test_short_history_keeps_everything(self) -> None:
        # 消息数少于 MIN_KEEP_MESSAGES -> keep_start 一直走到 0。
        msgs = [_user(50) for _ in range(3)]
        assert _compute_keep_start_index(msgs) == 0


class TestAlignKeepStartToToolPair:
    def test_orphan_tool_result_pulled_back_to_tool_use(self) -> None:
        # assistant(tool_use) 在 idx2，user(tool_result) 在 idx3。如果 keep_start
        # 落在 idx3，就会保留一个悬空的 tool_result -> 回退到 idx2。
        msgs = [
            _user(10),
            _assistant(10),
            Message(role="assistant", content="call",
                    tool_uses=[ToolUseBlock("t1", "ReadFile", {})]),
            Message(role="user", content="",
                    tool_results=[ToolResultBlock("t1", "data")]),
        ]
        assert _align_keep_start_to_tool_pair(msgs, 3) == 2

    def test_non_tool_boundary_untouched(self) -> None:
        msgs = [_user(10), _assistant(10), _user(10)]
        assert _align_keep_start_to_tool_pair(msgs, 2) == 2

    @pytest.mark.parametrize("result_ids", [("t1", "t2"), ("t2", "t1")])
    def test_separate_parallel_results_keep_the_whole_call_batch(
        self, result_ids: tuple[str, str],
    ) -> None:
        from langchain_core.messages import AIMessage, ToolMessage

        from birdcode.langgraph_runtime.streaming import langchain_messages_to_conversation

        conversation, _ = langchain_messages_to_conversation([
            AIMessage(content="", tool_calls=[
                {"id": "t1", "name": "ReadFile", "args": {}},
                {"id": "t2", "name": "ReadFile", "args": {}},
            ]),
            ToolMessage(content="short", tool_call_id=result_ids[0]),
            ToolMessage(content="x" * 35_000, tool_call_id=result_ids[1]),
            AIMessage(content="done"),
        ])

        assert _compute_keep_start_index(conversation.history) == 0

    def test_later_result_also_aligns_a_non_tool_boundary(self) -> None:
        msgs = [
            Message(role="assistant", content="", tool_uses=[ToolUseBlock("t1", "ReadFile", {})]),
            _user(10),
            Message(role="user", content="", tool_results=[ToolResultBlock("t1", "data")]),
        ]

        assert _align_keep_start_to_tool_pair(msgs, 1) == 0

    def test_expanded_boundary_includes_dependencies_of_newly_kept_results(self) -> None:
        msgs = [
            Message(role="assistant", content="", tool_uses=[ToolUseBlock("t1", "ReadFile", {})]),
            Message(role="assistant", content="", tool_uses=[ToolUseBlock("t2", "ReadFile", {})]),
            Message(role="user", content="", tool_results=[ToolResultBlock("t1", "first")]),
            Message(role="user", content="", tool_results=[ToolResultBlock("t2", "second")]),
        ]

        assert _align_keep_start_to_tool_pair(msgs, 3) == 0

    def test_reused_id_matches_the_nearest_preceding_call(self) -> None:
        msgs = [
            Message(role="assistant", content="", tool_uses=[ToolUseBlock("t1", "ReadFile", {})]),
            Message(role="user", content="", tool_results=[ToolResultBlock("t1", "old")]),
            _assistant(10),
            Message(role="assistant", content="", tool_uses=[ToolUseBlock("t1", "Grep", {})]),
            Message(role="user", content="", tool_results=[ToolResultBlock("t1", "new")]),
        ]

        assert _align_keep_start_to_tool_pair(msgs, 4) == 3

    def test_unmatched_result_does_not_attach_to_an_unrelated_call(self) -> None:
        msgs = [
            Message(role="assistant", content="", tool_uses=[ToolUseBlock("t1", "ReadFile", {})]),
            Message(role="user", content="", tool_results=[ToolResultBlock("missing", "data")]),
        ]

        assert _align_keep_start_to_tool_pair(msgs, 1) == 1

    def test_pairing_preserved_via_compute(self) -> None:
        # 计算出的 keep_start 若会把一对 tool_use/tool_result 拆开，则会被纠正。
        msgs = [_user(4000) for _ in range(6)]
        # 让位于自然保留边界处的消息成为一个 tool_result，且其对应的
        # tool_use 正好紧挨在它前面。
        msgs[6:6] = []  # 空操作，仅为显式表达意图而保留
        msgs = [
            _user(4000), _user(4000), _user(4000), _user(4000),
            Message(role="assistant", content="call",
                    tool_uses=[ToolUseBlock("tx", "Grep", {})]),
            Message(role="user", content="",
                    tool_results=[ToolResultBlock("tx", "y" * (4000 * 3))]),
            _user(4000),
        ]
        keep_start = _compute_keep_start_index(msgs)
        kept = msgs[keep_start:]
        # 如果保留了某个 tool_result，那么它对应的 tool_use 也必须被保留（不留孤儿）。
        kept_result_ids = {
            tr.tool_use_id for m in kept for tr in m.tool_results
        }
        kept_use_ids = {
            tu.tool_use_id for m in kept for tu in m.tool_uses
        }
        assert kept_result_ids <= kept_use_ids


# ---------------------------------------------------------------------------
# auto_compact：原文保留最近消息 + 摘要只覆盖前缀 + 重置锚点
# ---------------------------------------------------------------------------

class _SummaryClient:
    """一个极简的流式客户端：返回固定的摘要，并记录下它被要求去摘要的那段历史。"""

    def __init__(self, summary_body: str = "PREFIX SUMMARY") -> None:
        self.summary_body = summary_body
        self.summarized_history: list[Message] | None = None

    async def stream(self, conversation, system="", tools=None):
        from birdcode.tools.base import StreamEnd, TextDelta

        # 快照记录交给摘要器的内容（不含编排器额外添加的开头 prompt
        # 以及结尾的"请生成摘要"指令）。
        self.summarized_history = list(conversation.history)
        yield TextDelta(text=f"<summary>{self.summary_body}</summary>")
        yield StreamEnd(stop_reason="end_turn", input_tokens=10, output_tokens=10)


class _IncompleteSummaryClient:
    def __init__(self, text: str, stop_reason: str | None) -> None:
        self.text = text
        self.stop_reason = stop_reason

    async def stream(self, conversation, system="", tools=None):
        from birdcode.tools.base import StreamEnd, TextDelta

        del conversation, system
        if self.text:
            yield TextDelta(text=self.text)
        if self.stop_reason is not None:
            yield StreamEnd(stop_reason=self.stop_reason)


def _make_long_conversation(n_tail: int = 6, tail_tokens: int = 4000) -> ConversationManager:
    conv = ConversationManager()
    # 值得做摘要的旧前缀（远高于 MIN_SUMMARIZE_PREFIX_TOKENS）。
    for i in range(8):
        conv.history.append(_user(3000))
        conv.history.append(_assistant(3000))
    # 一些可区分的、最近的尾部消息，我们将断言它们会原文保留下来。
    for i in range(n_tail):
        conv.history.append(
            Message(role="user", content=f"RECENT_{i}_" + "z" * int(tail_tokens * _CHARS_PER_TOKEN))
        )
    return conv


@pytest.mark.asyncio
class TestAutoCompactKeepRecent:
    @pytest.mark.parametrize(
        ("client", "expected_error"),
        [
            (_IncompleteSummaryClient("", "end_turn"), "摘要为空"),
            (
                _IncompleteSummaryClient(
                    "<summary>INCOMPLETE SUMMARY", "max_tokens"
                ),
                "输出被截断",
            ),
            (
                _IncompleteSummaryClient("<summary>NO STOP REASON</summary>", None),
                "响应未完整结束",
            ),
        ],
    )
    async def test_incomplete_summary_preserves_original_history(
        self,
        tmp_path: Path,
        client: _IncompleteSummaryClient,
        expected_error: str,
    ) -> None:
        conv = _make_long_conversation()
        conv.record_usage_anchor(input_tokens=200_000)
        original_history = list(conv.history)
        original_usage = (
            conv.baseline_tokens,
            conv.anchor_count,
            conv.last_input_tokens,
        )
        breaker = CompactCircuitBreaker()

        result = await auto_compact(
            conv,
            ScriptedChatModel(client),
            context_window=200_000,
            session_dir=tmp_path,
            breaker=breaker,
        )

        assert isinstance(result, str)
        assert expected_error in result
        assert conv.history == original_history
        assert (
            conv.baseline_tokens,
            conv.anchor_count,
            conv.last_input_tokens,
        ) == original_usage
        assert breaker.consecutive_failures == 1

    @pytest.mark.parametrize(
        "overflow_message",
        [
            "API error (400): prompt is too long: 210000 tokens > 200000 maximum",
            "API error (400): This model's maximum context length is 65536 tokens. "
            "However, you requested 70000 tokens.",
            "API error (400): context_length_exceeded",
            "API error (400): input length and `max_tokens` exceed context limit",
        ],
    )
    async def test_summary_overflow_drops_oldest_turns_and_retries(
        self, tmp_path: Path, overflow_message: str
    ) -> None:
        from birdcode.context.manager import CompactEvent

        class _OverflowOnceClient(_SummaryClient):
            def __init__(self) -> None:
                super().__init__()
                self.history_sizes: list[int] = []

            async def stream(self, conversation, system="", tools=None):
                self.history_sizes.append(len(conversation.history))
                if len(self.history_sizes) == 1:
                    raise RuntimeError(overflow_message)
                async for event in super().stream(conversation, system):
                    yield event

        conv = _make_long_conversation()
        conv.record_usage_anchor(input_tokens=200_000)
        client = _OverflowOnceClient()

        result = await auto_compact(
            conv, ScriptedChatModel(client), context_window=200_000, session_dir=tmp_path,
        )

        assert isinstance(result, CompactEvent)
        assert len(client.history_sizes) == 2
        assert client.history_sizes[1] < client.history_sizes[0]

    async def test_non_overflow_error_does_not_drop_history_for_retry(
        self, tmp_path: Path
    ) -> None:
        class _RateLimitedClient(_SummaryClient):
            calls = 0

            async def stream(self, conversation, system="", tools=None):
                type(self).calls += 1
                raise RuntimeError("Error code: 429 - Rate limited. Please wait.")
                yield  # pragma: no cover

        conv = _make_long_conversation()
        conv.record_usage_anchor(input_tokens=200_000)
        original_history = list(conv.history)

        result = await auto_compact(
            conv, ScriptedChatModel(_RateLimitedClient()), context_window=200_000, session_dir=tmp_path,
        )

        assert isinstance(result, str)
        assert _RateLimitedClient.calls == 1
        assert conv.history == original_history

    async def test_recent_messages_kept_verbatim(self, tmp_path: Path) -> None:
        conv = _make_long_conversation()
        # 快照记录保留窗口选中了哪些尾部消息，让断言跟随算法本身，
        # 而不是依赖写死的数量。
        keep_start = _compute_keep_start_index(conv.history)
        kept_before = list(conv.history[keep_start:])
        assert kept_before, "fixture should keep a non-empty tail"

        client = _SummaryClient()
        # 钉一个很高的锚点，使自动压缩阈值被触发。
        conv.record_usage_anchor(input_tokens=200_000)

        result = await auto_compact(
            conv, ScriptedChatModel(client), context_window=200_000, session_dir=tmp_path,
        )

        # 已完成压缩。
        from birdcode.context.manager import CompactEvent
        assert isinstance(result, CompactEvent)

        joined = "\n".join(m.content for m in conv.history)
        # 摘要存在……
        assert "PREFIX SUMMARY" in joined
        # ……并且保留下来的最近原文仍是逐字原样，没有被改写进摘要里。
        # 保留的尾部对象是同一批消息实例，被原样沿用了下来。
        for m in kept_before:
            assert m in conv.history

    async def test_summary_only_covers_prefix(self, tmp_path: Path) -> None:
        conv = _make_long_conversation()
        keep_start = _compute_keep_start_index(conv.history)
        kept_contents = {m.content for m in conv.history[keep_start:]}
        client = _SummaryClient()
        conv.record_usage_anchor(input_tokens=200_000)

        await auto_compact(
            conv, ScriptedChatModel(client), context_window=200_000, session_dir=tmp_path,
        )

        # 喂给摘要器的历史绝不能包含任何被保留的尾部消息
        #（摘要只覆盖 messages[:keep_start]）。
        assert client.summarized_history is not None
        summarized_contents = {m.content for m in client.summarized_history}
        assert not (kept_contents & summarized_contents)

    async def test_manual_focus_is_included_in_summary_prompt(
        self, tmp_path: Path
    ) -> None:
        conv = _make_long_conversation()
        client = _SummaryClient()

        result = await auto_compact(
            conv,
            ScriptedChatModel(client),
            context_window=200_000,
            session_dir=tmp_path,
            manual=True,
            focus="重点保留权限系统设计",
        )

        from birdcode.context.manager import CompactEvent

        assert isinstance(result, CompactEvent)
        assert client.summarized_history is not None
        assert "重点保留权限系统设计" in client.summarized_history[0].content

    async def test_tool_pair_not_split(self, tmp_path: Path) -> None:
        conv = ConversationManager()
        for i in range(8):
            conv.history.append(_user(3000))
            conv.history.append(_assistant(3000))
        # 最近的尾部以一对 tool_use/tool_result 结尾。
        conv.history.append(
            Message(role="assistant", content="calling",
                    tool_uses=[ToolUseBlock("tk", "Grep", {})])
        )
        conv.history.append(
            Message(role="user", content="",
                    tool_results=[ToolResultBlock("tk", "RESULT_DATA")])
        )
        conv.record_usage_anchor(input_tokens=200_000)
        client = _SummaryClient()

        await auto_compact(
            conv, ScriptedChatModel(client), context_window=200_000, session_dir=tmp_path,
        )

        # 如果 tool_result 被保留下来，它对应的 tool_use 也必须一起保留。
        result_ids = {tr.tool_use_id for m in conv.history for tr in m.tool_results}
        use_ids = {tu.tool_use_id for m in conv.history for tu in m.tool_uses}
        assert result_ids <= use_ids

    async def test_separate_parallel_results_survive_compaction_with_their_calls(
        self, tmp_path: Path,
    ) -> None:
        from langchain_core.messages import AIMessage, ToolMessage

        from birdcode.context.manager import CompactEvent
        from birdcode.langgraph_runtime.streaming import langchain_messages_to_conversation

        tail, _ = langchain_messages_to_conversation([
            AIMessage(content="", tool_calls=[
                {"id": "t1", "name": "ReadFile", "args": {}},
                {"id": "t2", "name": "ReadFile", "args": {}},
            ]),
            ToolMessage(content="first result", tool_call_id="t1"),
            ToolMessage(content="x" * 35_000, tool_call_id="t2"),
            AIMessage(content="done"),
        ])
        conv = _make_long_conversation(n_tail=0)
        conv.history.extend(tail.history)
        conv.record_usage_anchor(input_tokens=200_000)
        client = _SummaryClient()

        result = await auto_compact(
            conv, ScriptedChatModel(client), context_window=200_000, session_dir=tmp_path,
        )

        assert isinstance(result, CompactEvent)
        assert conv.history[-len(tail.history):] == tail.history
        assert result.boundary.keep == tail.history
        assert client.summarized_history is not None
        assert not any(message.tool_uses or message.tool_results for message in client.summarized_history)

    async def test_anchor_reset_after_compact(self, tmp_path: Path) -> None:
        conv = _make_long_conversation()
        conv.record_usage_anchor(input_tokens=200_000)
        assert conv.baseline_tokens > 0 and conv.anchor_count > 0
        client = _SummaryClient()

        await auto_compact(
            conv, ScriptedChatModel(client), context_window=200_000, session_dir=tmp_path,
        )

        # replace_history 必须已经把过期的锚点清零。
        assert conv.baseline_tokens == 0
        assert conv.anchor_count == 0
        assert conv.last_input_tokens == 0

    async def test_too_few_messages_degrades_to_no_compaction(
        self, tmp_path: Path
    ) -> None:
        conv = ConversationManager()
        for i in range(3):
            conv.history.append(
                Message(role="user", content=f"ONLY_{i}_" + "z" * 100)
            )
        before = list(conv.history)
        client = _SummaryClient()

        result = await auto_compact(
            conv, ScriptedChatModel(client), context_window=200_000, session_dir=tmp_path,
            manual=True,
        )

        # 没有可摘要的内容 -> 降级处理：历史保持不变，不添加任何摘要。
        assert result is None
        assert conv.history == before
        assert client.summarized_history is None

    async def test_event_carries_boundary_summary_and_keep(
        self, tmp_path: Path
    ) -> None:
        # 返回的 CompactEvent 必须把一个结构化的 boundary（摘要 + 精确逐字
        # 保留的尾部）交给会话层，使其能持久化一条 compact_boundary 记录。
        conv = _make_long_conversation()
        keep_start = _compute_keep_start_index(conv.history)
        kept_before = list(conv.history[keep_start:])
        client = _SummaryClient()
        conv.record_usage_anchor(input_tokens=200_000)

        result = await auto_compact(
            conv, ScriptedChatModel(client), context_window=200_000, session_dir=tmp_path,
        )

        from birdcode.context.manager import CompactEvent

        assert isinstance(result, CompactEvent)
        assert result.boundary is not None
        assert result.boundary.summary == "PREFIX SUMMARY"
        # 保留的尾部与原样沿用下来的内容完全一致。
        assert result.boundary.keep == kept_before


# ---------------------------------------------------------------------------
# 压缩缺口回归：预览保留结尾、旧结果裁剪可重读、压缩前原文落盘、用户原话
# ---------------------------------------------------------------------------


class TestPreviewKeepsTail:
    def test_preview_keeps_head_and_tail(self, tmp_path: Path) -> None:
        content = "HEAD_LINE\n" + "m" * 60_000 + "\nTraceback: FINAL_ERROR"
        preview = make_persisted_preview(content, tmp_path / "out.txt")

        assert "HEAD_LINE" in preview
        assert "FINAL_ERROR" in preview
        assert "省略" in preview
        assert len(preview) < 3_000

    def test_short_content_is_not_split(self, tmp_path: Path) -> None:
        content = "short output"
        preview = make_persisted_preview(content, tmp_path / "out.txt")

        assert "short output" in preview
        assert "省略" not in preview


def _old_turns_with_result(result_content: str, turns: int = 12) -> ConversationManager:
    conv = ConversationManager()
    conv.history.append(
        Message(role="assistant", content="", tool_uses=[ToolUseBlock("old", "Bash", {})])
    )
    conv.history.append(
        Message(role="user", content="", tool_results=[ToolResultBlock("old", result_content)])
    )
    for index in range(turns):
        conv.history.append(Message(role="user", content=f"q{index}"))
        conv.history.append(Message(role="assistant", content=f"a{index}"))
    return conv


class TestOldResultsAreNeverRewritten:
    """Old tool results stay verbatim; only compaction shrinks history."""

    def test_old_large_result_stays_verbatim(self, tmp_path: Path) -> None:
        original = "START\n" + "s" * 5_000 + "\nEND_OF_LOG_ERROR"
        conv = _old_turns_with_result(original, turns=30)

        api_conv, _ = apply_tool_result_budget(conv, tmp_path, create_replacement_state())

        assert api_conv.history[1].tool_results[0].content == original

    def test_history_prefix_is_identical_as_the_conversation_grows(
        self, tmp_path: Path
    ) -> None:
        conv = _old_turns_with_result("x" * 5_000, turns=5)
        before, _ = apply_tool_result_budget(conv, tmp_path, create_replacement_state())

        for index in range(5, 30):
            conv.history.append(Message(role="user", content=f"q{index}"))
            conv.history.append(Message(role="assistant", content=f"a{index}"))
            after, _ = apply_tool_result_budget(
                conv, tmp_path, create_replacement_state()
            )
            assert after.history[: len(before.history)] == before.history, index
            before = after


class TestCompactThresholdRatio:
    def test_ratio_lowers_auto_threshold(self) -> None:
        assert compute_compact_threshold(200_000, ratio=0.7) == 140_000

    def test_ratio_never_exceeds_reserved_formula(self) -> None:
        assert compute_compact_threshold(200_000, ratio=0.95) == compute_compact_threshold(200_000)

    def test_unset_ratio_keeps_formula(self) -> None:
        assert compute_compact_threshold(200_000, ratio=0.0) == 200_000 - 20_000 - 13_000

    def test_should_auto_compact_uses_ratio(self) -> None:
        assert should_auto_compact(150_000, 200_000, ratio=0.7)
        assert not should_auto_compact(150_000, 200_000)

    @pytest.mark.asyncio
    async def test_auto_compact_triggers_at_ratio(self, tmp_path: Path) -> None:
        conv = _make_long_conversation()
        conv.record_usage_anchor(input_tokens=150_000)
        client = _SummaryClient()

        untouched = await auto_compact(
            conv, ScriptedChatModel(client), context_window=200_000, session_dir=tmp_path,
        )
        compacted = await auto_compact(
            conv, ScriptedChatModel(client), context_window=200_000, session_dir=tmp_path,
            compact_ratio=0.7,
        )

        from birdcode.context.manager import CompactEvent

        assert untouched is None
        assert isinstance(compacted, CompactEvent)


def _conversation_with_user_turns() -> ConversationManager:
    conv = ConversationManager()
    for index in range(8):
        conv.history.append(
            Message(role="user", content=f"USER_ORIGINAL_{index}: 请不要修改公共接口")
        )
        conv.history.append(
            Message(role="assistant", content="", tool_uses=[ToolUseBlock(f"t{index}", "Grep", {})])
        )
        conv.history.append(
            Message(
                role="user",
                content="",
                tool_results=[ToolResultBlock(f"t{index}", f"TOOL_OUTPUT_{index}_" + "o" * 9_000)],
            )
        )
        conv.history.append(Message(role="assistant", content="a" * 3_000))
    conv.history.append(Message(role="user", content="<system-reminder>\nNOTE_REMINDER\n</system-reminder>"))
    for index in range(6):
        conv.history.append(
            Message(role="user", content=f"RECENT_{index}_" + "z" * int(4000 * _CHARS_PER_TOKEN))
        )
    return conv


@pytest.mark.asyncio
class TestCompactPreservesEvidence:
    async def test_summarized_prefix_is_written_to_readable_transcript(
        self, tmp_path: Path
    ) -> None:
        conv = _conversation_with_user_turns()
        conv.record_usage_anchor(input_tokens=200_000)

        await auto_compact(
            conv, ScriptedChatModel(_SummaryClient()), context_window=200_000,
            session_dir=tmp_path,
        )

        summary_message = conv.history[0].content
        assert "请用 ReadFile 读取完整会话记录" in summary_message
        transcript_paths = [
            Path(token.rstrip("。，"))
            for token in summary_message.split()
            if "compact-" in token
        ]
        assert transcript_paths, summary_message
        transcript = transcript_paths[0].read_text(encoding="utf-8")
        assert "USER_ORIGINAL_0" in transcript
        assert "TOOL_OUTPUT_0_" + "o" * 9_000 in transcript
        assert transcript_paths[0].parent.resolve() == tmp_path.resolve() / "compacted"

    async def test_user_messages_are_kept_verbatim_by_code(self, tmp_path: Path) -> None:
        conv = _conversation_with_user_turns()
        conv.record_usage_anchor(input_tokens=200_000)

        await auto_compact(
            conv, ScriptedChatModel(_SummaryClient("SUMMARY WITHOUT USER WORDS")),
            context_window=200_000, session_dir=tmp_path,
        )

        summary_message = conv.history[0].content
        for index in range(8):
            assert f"USER_ORIGINAL_{index}: 请不要修改公共接口" in summary_message
        assert "NOTE_REMINDER" not in summary_message
        assert "TOOL_OUTPUT_0_" not in summary_message
        assert summary_message.index("USER_ORIGINAL_0") < summary_message.index("USER_ORIGINAL_7")

    async def test_user_messages_survive_a_second_compaction(self, tmp_path: Path) -> None:
        conv = _conversation_with_user_turns()
        conv.record_usage_anchor(input_tokens=200_000)
        await auto_compact(
            conv, ScriptedChatModel(_SummaryClient("FIRST")), context_window=200_000,
            session_dir=tmp_path,
        )
        for index in range(8):
            conv.history.append(Message(role="user", content=f"LATER_USER_{index}"))
            conv.history.append(Message(role="assistant", content="b" * 12_000))
        for index in range(6):
            conv.history.append(
                Message(role="user", content=f"TAIL2_{index}_" + "z" * int(4000 * _CHARS_PER_TOKEN))
            )
        conv.record_usage_anchor(input_tokens=200_000)

        await auto_compact(
            conv, ScriptedChatModel(_SummaryClient("SECOND")), context_window=200_000,
            session_dir=tmp_path,
        )

        summary_message = conv.history[0].content
        assert "SECOND" in summary_message
        assert summary_message.count("USER_ORIGINAL_0: 请不要修改公共接口") == 1
        assert "LATER_USER_7" in summary_message
        assert summary_message.index("USER_ORIGINAL_0") < summary_message.index("LATER_USER_0")

    async def test_user_message_section_is_bounded(self, tmp_path: Path) -> None:
        conv = ConversationManager()
        for index in range(40):
            conv.history.append(Message(role="user", content=f"BULK_{index:02d}_" + "w" * 4_000))
            conv.history.append(Message(role="assistant", content="a" * 2_000))
        for index in range(6):
            conv.history.append(
                Message(role="user", content=f"RECENT_{index}_" + "z" * int(4000 * _CHARS_PER_TOKEN))
            )
        conv.record_usage_anchor(input_tokens=200_000)

        await auto_compact(
            conv, ScriptedChatModel(_SummaryClient()), context_window=200_000,
            session_dir=tmp_path,
        )

        from birdcode.context.manager import USER_MESSAGES_TOKEN_BUDGET

        summary_message = conv.history[0].content
        # 最早一条通常是任务目标，始终保留；其余从最新往前填满预算。
        assert "BULK_00_" in summary_message
        assert "BULK_39_" in summary_message
        assert "BULK_05_" not in summary_message
        assert "条用户消息因篇幅省略" in summary_message
        section = summary_message.split("## 用户原话", 1)[1]
        assert estimate_tokens([Message(role="user", content=section)]) < USER_MESSAGES_TOKEN_BUDGET * 1.2
