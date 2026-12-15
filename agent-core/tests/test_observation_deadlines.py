"""An observation has its own clock and can never complete an input request."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from handiwork_core.contracts import CoreError
from handiwork_core.ipc import Session
from handiwork_core.timeouts import Timeouts


async def test_slow_observation_can_outlive_ack_budget(monkeypatch):
    monkeypatch.setenv("HANDIWORK_STEP_ACK_TIMEOUT_S", "0.01")
    monkeypatch.setenv("HANDIWORK_OBSERVATION_TIMEOUT_S", "1.25")
    session = Session(None)
    session.send = AsyncMock()
    assert session.timeouts.observation == 1.25
    assert Timeouts().step_ack == 5 and Timeouts().observation == 10
    request = asyncio.create_task(session.observe(["ax_tree"]))
    await asyncio.sleep(0.04)
    reply = session.send.call_args.kwargs["message_id"]
    assert session.deliver(dict(type="observation", reply_to=reply, payload={"bundle_id": "editor"}))
    assert await request == {"bundle_id": "editor"}
    with pytest.raises(CoreError, match="TIMEOUT_WAITING_FOR_EXECUTION_RESULT"):
        await session.ask("execute_step", dict(plan_id="p", step_id="s"), "execution_result")


async def test_late_observation_cannot_acknowledge_step_or_satisfy_new_look():
    session = Session(None, Timeouts(observation=0.01))
    session.send = AsyncMock()
    with pytest.raises(CoreError, match="TIMEOUT_WAITING_FOR_OBSERVATION"):
        await session.observe()
    old = session.send.call_args.kwargs["message_id"]
    assert not session.pending
    step = dict(plan_id="p", step_id="s")
    ack = asyncio.create_task(session.ask("execute_step", step, "execution_result", message_id="ack"))
    await asyncio.sleep(0)
    late = dict(type="observation", reply_to=old, payload=dict(ax_tree_json=dict(nodes=[])))
    assert not session.deliver(late)
    assert not session.deliver(late | dict(reply_to="ack"))
    assert not ack.done() and session.latest_tree is None
    assert session.deliver(dict(type="execution_result", reply_to="ack", payload=step))
    assert await ack == step
    look = asyncio.create_task(session.observe())
    await asyncio.sleep(0)
    assert not session.deliver(late)
    assert session.deliver(late | dict(reply_to=session.send.call_args.kwargs["message_id"]))
    assert await look == late["payload"]


async def test_sheet_visible_before_its_image_retries_the_whole_observation(observation, monkeypatch):
    from test_trim_landing import run_with

    from handiwork_core import runner

    monkeypatch.setattr(runner, "VISUAL_SAMPLE_S", 0.001)
    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 1)
    sheet = dict(idx=0, parent=-1, role="AXWindow", subrole="AXDialog")
    opening = observation | dict(
        ax_tree_json=dict(nodes=[sheet], truncated=True), window_b64=None, window_image_size=None
    )
    ready = observation | dict(
        ax_tree_json=dict(nodes=[sheet, dict(idx=1, parent=0, role="AXTextField")], truncated=False)
    )
    observe = AsyncMock(side_effect=[opening, ready, ready])
    run = run_with(observation, observe)
    await run.refresh(["ax_tree", "window"])
    assert observe.await_count == 3
    assert run.obs == ready
