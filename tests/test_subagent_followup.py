import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from birdcode.agents.task_manager import TaskManager


class Agent:
    team_name = ''
    _team_manager = None
    agent_id = 'child'
    total_input_tokens = total_output_tokens = 0
    supports_background_followup = True

    def __init__(self):
        self.close = AsyncMock()
        self.messages = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    def steer(self, text):
        self.messages.append(text)

    async def run_to_completion(self, text, conversation=None, **kwargs):
        self.calls += 1
        self.started.set()
        if self.calls == 1:
            await self.release.wait()
        return text


@pytest.mark.asyncio
async def test_running_delivery_completed_followup_and_final_cleanup():
    manager = TaskManager()
    agent = Agent()
    tid = manager.launch(agent, 'first', name='reader')
    await agent.started.wait()
    await manager.send('reader', 'steering')
    assert agent.messages == ['steering']
    agent.release.set()
    await manager.supervisor_wait(tid)
    agent.close.assert_not_awaited()
    await manager.send(tid, 'followup')
    await manager.supervisor_wait(tid)
    assert manager.get(tid).result == 'followup'
    assert manager.get(tid).execution_id == 2
    # A delayed callback and event from the previous execution cannot touch
    # this execution's state, progress, or completion notification.
    old_task = asyncio.create_task(asyncio.sleep(0))
    old_task.cancel()
    await asyncio.gather(old_task, return_exceptions=True)
    manager._on_managed_task_done(tid, old_task)
    from birdcode.runtime.events import ToolUseEvent
    count = manager.get(tid).progress.tool_call_count
    manager.note_event(tid, ToolUseEvent('ReadFile', 'old', {}), execution_id=1)
    assert manager.get(tid).progress.tool_call_count == count
    # A completion notice from execution 1 cannot claim execution 2 finished.
    assert len(manager.poll_completed()) == 1
    await manager.shutdown()
    agent.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_interrupt_preserves_agent_and_can_resume():
    manager = TaskManager()
    agent = Agent()
    tid = manager.launch(agent, 'first')
    await agent.started.wait()
    assert await manager.interrupt(tid)
    await manager.send(tid, 'resume')
    await manager.supervisor_wait(tid)
    assert manager.get(tid).result == 'resume'
    await manager.shutdown()


@pytest.mark.asyncio
async def test_resuming_must_obey_concurrency_limit():
    manager = TaskManager(max_concurrent=1)
    first = Agent()
    first.release.set()
    tid = manager.launch(first, 'first')
    await manager.supervisor_wait(tid)
    busy = Agent()
    busy_id = manager.launch(busy, 'busy')
    await busy.started.wait()
    with pytest.raises(ValueError, match='limit'):
        await manager.send(tid, 'again')
    await manager.shutdown()
