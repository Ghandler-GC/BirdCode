import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.langgraph_runtime.state import RUNTIME_NOTIFICATION_MESSAGE_KEY
from birdcode.tools import ToolRegistry


def make_agent(tmp_path, model=None):
    return LangChainRuntimeAgent(model=model, registry=ToolRegistry(), protocol='openai-compat',
                                work_dir=str(tmp_path), checkpointer=InMemorySaver())


def test_steering_is_real_user_message_and_drains_once(tmp_path):
    agent = make_agent(tmp_path)
    agent.steer('先检查测试')
    messages = agent._drain_model_notifications()
    assert len(messages) == 1
    assert isinstance(messages[0], HumanMessage)
    assert messages[0].content == '先检查测试'
    assert not messages[0].additional_kwargs.get(RUNTIME_NOTIFICATION_MESSAGE_KEY)
    assert agent._drain_model_notifications() == []


@pytest.mark.asyncio
async def test_late_steering_runs_another_model_call_and_is_saved(tmp_path):
    class Model:
        calls = 0
        def bind(self, **kw): return self
        def bind_tools(self, *args, **kw): return self
        async def ainvoke(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                agent.steer('补充要求')
            return AIMessage(content='answer')
    model = Model()
    agent = make_agent(tmp_path, model)
    conv = ConversationManager()
    await agent.run_to_completion('original', conv)
    assert model.calls == 2
    assert any(m.role == 'user' and m.content == '补充要求' for m in conv.history)


@pytest.mark.asyncio
async def test_live_terminal_input_routes_steering_but_preserves_tool_answers(tmp_path):
    import io
    from types import SimpleNamespace
    from birdcode.line_terminal import LineTerminalRunner, LineTranscript
    agent = make_agent(tmp_path)
    agent.goal_store.create('fix')
    runner = LineTerminalRunner(agent, transcript=LineTranscript(io.StringIO()), input_fn=lambda _: '')
    runner._turn_active = True
    runner._run_state = 'Working'
    runner.input._buffer = SimpleNamespace(text='')
    runner.input._resolve_input('补充要求')
    assert agent.goal_store.state.status == 'paused'
    assert agent._steering[0].content == '补充要求'
    assert not runner.input._pending_submissions
    runner._run_state = 'Input required'
    future = asyncio.get_running_loop().create_future()
    runner.input._input_future = future
    runner.input._resolve_input('问题的回答')
    assert future.result() == '问题的回答'
    assert len(agent._steering) == 1


@pytest.mark.asyncio
async def test_running_command_cancels_only_after_confirmation(tmp_path):
    import io
    from birdcode.line_terminal import LineTerminalRunner, LineTranscript
    agent = make_agent(tmp_path)
    runner = LineTerminalRunner(agent, transcript=LineTranscript(io.StringIO()), input_fn=lambda _: '')
    task = asyncio.create_task(asyncio.Event().wait())
    runner._turn_task = task
    runner._turn_active = True
    runner._run_state = 'Working'
    assert runner._accept_running_input('/exit')
    assert not task.cancelling()
    assert runner._accept_running_input('n')
    assert not task.cancelling()
    runner._accept_running_input('/exit')
    runner._accept_running_input('y')
    assert task.cancelling()
    assert runner.input._pending_submissions.popleft() == '/exit'
    await asyncio.gather(task, return_exceptions=True)



@pytest.mark.asyncio
async def test_a_failure_while_steering_keeps_the_text_and_the_interface(tmp_path):
    # The input handler runs inside a key binding; an exception escaping it
    # stops the whole interface at prompt_toolkit's "Press ENTER to continue".
    import io
    from types import SimpleNamespace
    from birdcode.line_terminal import LineTerminalRunner, LineTranscript
    agent = make_agent(tmp_path)

    def broken(text):
        raise OSError('disk full')

    agent.steer = broken
    output = io.StringIO()
    runner = LineTerminalRunner(agent, transcript=LineTranscript(output), input_fn=lambda _: '')
    runner._turn_active = True
    runner._run_state = 'Working'
    runner.input._buffer = SimpleNamespace(text='', cursor_position=0)
    runner.input._resolve_input('补充要求')
    assert runner.input._buffer.text == '补充要求'
    assert runner.input._buffer.cursor_position == len('补充要求')
    assert not runner.input._pending_submissions
    assert '没有送达' in output.getvalue() and 'disk full' in output.getvalue()


@pytest.mark.asyncio
async def test_escape_cancels_the_turn_even_if_the_goal_cannot_be_paused(tmp_path):
    import io
    from birdcode.line_terminal import LineTerminalRunner, LineTranscript
    agent = make_agent(tmp_path)
    agent.goal_store.create('fix')

    def broken(reason=''):
        raise OSError('read-only file system')

    agent.goal_store.pause = broken
    output = io.StringIO()
    runner = LineTerminalRunner(agent, transcript=LineTranscript(output), input_fn=lambda _: '')
    turn = asyncio.create_task(asyncio.Event().wait())
    runner._turn_task = turn
    runner._turn_active = True
    runner._cancel_active_turn()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert runner._cancel_turn_requested
    assert '目标没能暂停' in output.getvalue() and 'read-only file system' in output.getvalue()
