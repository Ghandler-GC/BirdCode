from pathlib import Path

import pytest

from birdcode.runtime.goal import GoalStore
from birdcode.runtime.turn_evidence import TurnEvidence, NO_CHANGE, UNVERIFIED, VERIFIED


def test_no_default_limits_and_restore(tmp_path):
    store = GoalStore(tmp_path / 'goal.json')
    store.create('完成修复')
    assert store.state.max_rounds == 0
    assert store.state.token_budget == 0
    for _ in range(25):
        store.begin_turn()
        store.report_progress('checked another case')
        store.finish_turn(TurnEvidence(NO_CHANGE))
    restored = GoalStore(store.path)
    assert restored.state.rounds == 25
    assert restored.state.status == 'active'
    assert '完成修复' in restored.reminder()


def test_completion_requires_evidence_and_is_rechecked_at_turn_end(tmp_path):
    store = GoalStore(tmp_path / 'goal.json')
    store.create('fix')
    store.begin_turn()
    with pytest.raises(ValueError, match='证据'):
        store.request_complete(TurnEvidence(UNVERIFIED))
    store.request_complete(TurnEvidence(VERIFIED))
    assert store.state.status == 'active'
    store.finish_turn(TurnEvidence(UNVERIFIED))
    assert store.state.status == 'active'
    store.begin_turn()
    store.request_complete(TurnEvidence(VERIFIED))
    store.finish_turn(TurnEvidence(VERIFIED))
    assert store.state.status == 'completed'


def test_blocked_needs_three_consecutive_turns_not_three_calls(tmp_path):
    store = GoalStore(tmp_path / 'goal.json')
    store.create('fix')
    for index in range(3):
        store.begin_turn()
        for _ in range(4):
            store.report_blocker('missing input')
        store.finish_turn(TurnEvidence(NO_CHANGE))
        assert store.state.blocked_turns == index + 1
        assert store.state.status == ('blocked' if index == 2 else 'active')


def test_progress_breaks_blocker_streak(tmp_path):
    store = GoalStore(tmp_path / 'goal.json')
    store.create('fix')
    store.begin_turn()
    store.report_blocker('missing input')
    store.finish_turn(TurnEvidence(NO_CHANGE))
    store.begin_turn()
    store.report_progress('found the input')
    store.finish_turn(TurnEvidence(NO_CHANGE))
    assert store.state.blocked_turns == 0


def test_explicit_limits_pause_and_resume(tmp_path):
    store = GoalStore(tmp_path / 'goal.json')
    store.create('fix', max_rounds=1, token_budget=10)
    store.pause('用户插话')
    assert store.state.status == 'paused'
    store.resume()
    store.begin_turn()
    store.add_usage(10)
    assert store.state.status == 'budget_exhausted'
    store.finish_turn(TurnEvidence(NO_CHANGE))
    assert not store.should_continue
    store.create('another', max_rounds=1)
    store.begin_turn()
    store.report_progress('done some work')
    store.finish_turn(TurnEvidence(NO_CHANGE))
    assert store.state.status == 'round_limit'


def test_clear_persists(tmp_path):
    store = GoalStore(tmp_path / 'goal.json')
    store.create('fix')
    store.clear()
    assert GoalStore(store.path).state is None


def test_restored_runtime_requires_user_resume_and_compaction_keeps_goal(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    from birdcode.tools import ToolRegistry
    first = LangChainRuntimeAgent(registry=ToolRegistry(), protocol='openai-compat',
        work_dir=str(tmp_path), session_id='goal-restore', checkpointer=InMemorySaver())
    first.goal_store.create('keep this exact target')
    restored = LangChainRuntimeAgent(registry=ToolRegistry(), protocol='openai-compat',
        work_dir=str(tmp_path), session_id='goal-restore', checkpointer=InMemorySaver())
    assert restored.goal_store.state.status == 'paused'
    restored.goal_store.resume()
    messages = restored._after_compaction([])
    assert any('keep this exact target' in m.content for m in messages)


@pytest.mark.asyncio
async def test_runtime_really_continues_beyond_twenty_rounds_and_completes(tmp_path):
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    from birdcode.tools import ToolRegistry
    from birdcode.tools.goal import GoalUpdateTool
    from birdcode.conversation import ConversationManager

    class Model:
        calls = 0
        def bind(self, **kw): return self
        def bind_tools(self, *a, **kw): return self
        async def ainvoke(self, messages, **kw):
            self.calls += 1
            if self.calls % 2:
                round_number = (self.calls + 1) // 2
                return AIMessage(content='', tool_calls=[{'id': f'report-{self.calls}',
                    'name': 'GoalUpdate', 'args': {
                        'status': 'completed' if round_number == 22 else 'progress',
                        'detail': f'checked case {round_number}'}}])
            return AIMessage(content='round finished')

    registry = ToolRegistry()
    model = Model()
    agent = LangChainRuntimeAgent(model=model, registry=registry, protocol='openai-compat',
                                 work_dir=str(tmp_path), checkpointer=InMemorySaver())
    registry.register(GoalUpdateTool(lambda: agent.goal_store))
    agent.goal_store.create('check cases')
    try:
        await agent.run_to_completion('start', ConversationManager())
        assert agent.goal_store.state.rounds == 22
        assert agent.goal_store.state.status == 'completed'
        assert model.calls == 44
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_goal_can_verify_changes_from_previous_round(tmp_path):
    from birdcode.runtime.turn_evidence import TurnEvidenceRecorder
    store = GoalStore(tmp_path / 'goal.json')
    store.create('fix')
    store.begin_turn()
    store.finish_turn(TurnEvidence(UNVERIFIED, changed_files=('app.py',)))
    restored = GoalStore(store.path)
    recorder = TurnEvidenceRecorder(tmp_path, use_git=False)
    recorder.inherit_unverified_changes(restored.state.pending_files)
    recorder.record_call('c', 'Bash', {'command': 'pytest -q'})
    await recorder.record_result('c', 'Bash', is_error=False, exit_code=0)
    evidence = await recorder.current()
    assert evidence.status == VERIFIED
    restored.begin_turn()
    restored.request_complete(evidence)
    restored.finish_turn(evidence)
    assert restored.state.status == 'completed'


@pytest.mark.asyncio
async def test_usage_budget_stops_before_next_model_call(tmp_path):
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    from birdcode.tools import ToolRegistry
    from birdcode.tools.goal import GoalGetTool
    from birdcode.conversation import ConversationManager

    class Model:
        calls = 0
        def bind(self, **kw): return self
        def bind_tools(self, *a, **kw): return self
        async def ainvoke(self, messages, **kw):
            self.calls += 1
            return AIMessage(content='', tool_calls=[{'id': 'read-goal', 'name': 'GoalGet', 'args': {}}],
                usage_metadata={'input_tokens': 20, 'output_tokens': 5, 'total_tokens': 25})

    registry = ToolRegistry()
    model = Model()
    agent = LangChainRuntimeAgent(model=model, registry=registry, protocol='openai-compat',
        work_dir=str(tmp_path), checkpointer=InMemorySaver())
    registry.register(GoalGetTool(agent.goal_store))
    agent.goal_store.create('work', token_budget=10)
    try:
        events = [event async for event in agent.run(ConversationManager())]
        assert model.calls == 1
        assert agent.goal_store.state.status == 'budget_exhausted'
        assert agent.goal_store.state.used_tokens == 25
    finally:
        await agent.close()


def test_project_cannot_raise_goal_limits():
    from birdcode.config import AppConfig, GoalConfig, _merge_config
    from birdcode.validator import ConfigError
    base = AppConfig(providers=[], goal=GoalConfig(max_rounds=3, token_budget=100))
    override = AppConfig(providers=[], goal=GoalConfig(max_rounds=0), goal_fields_explicit=frozenset({'max_rounds'}))
    with pytest.raises(ConfigError, match='cannot raise goal'):
        _merge_config(base, override)

