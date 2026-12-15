"""Replay s11 -> s12 with real Session correlation and a simulated daemon.

Only the AX trees and the original timeline tile (175,575)-(570,750)
remain from model calls 9 through 12. Intermediate samples were not saved.
"""

import gzip
import json
from pathlib import Path

import pytest
from test_runner_gate import pure_run

from handiwork_core import runner
from handiwork_core.compiler.skill_compiler import Trace
from handiwork_core.contracts import CoreError
from handiwork_core.grounding.hover_reveal import hover_reveal, resolve_marks
from handiwork_core.grounding.hybrid_grounder import Target, model_target, move_for
from handiwork_core.ipc import Session


@pytest.mark.parametrize("scenario", ["timeout", "latest", "stale", "verification"])
async def test_hover_then_drag(monkeypatch, scenario):
    path = Path(__file__).parent / "fixtures/weekly-20.json.gz"
    baseline, _, before, shown = json.loads(gzip.decompress(path.read_bytes()))
    requests = {}
    sent = []
    planned = shown["observation_id"]
    assert planned == "EF8E685E-39AA-4852-83FF-D9B80BE81B3C"

    class Socket:
        async def send_json(self, env):
            kind, payload, key = env["type"], env["payload"], env["id"]
            if kind == "observe_request":
                number = len(requests)
                assert number <= 10
                handle = planned if number == 7 else f"sample-{number}"
                requests[key] = handle
                if number == 8 and scenario == "timeout":
                    return  # Reply after the visual settle deadline.
                view = before if number <= 1 or number in (3, 5) else shown
                if scenario == "timeout" and 2 <= number <= 7:
                    view = before if number % 2 == 0 else shown
                if number == 10:
                    # End the replay on the first post-drag read.
                    view = view | dict(window_b64=None)
                session.deliver(
                    dict(type="observation", reply_to=key, payload=view | dict(observation_id=handle))
                )
            elif kind == "flight_path_preview":
                sent.append(payload)
                discarded = payload.get("discarded_request_ids", [])
                latest = next(requests[k] for k in reversed(requests) if k not in discarded)
                approved = latest == payload["observation_id"]
                session.deliver(
                    dict(
                        type="user_confirm_plan",
                        reply_to=key,
                        payload=dict(
                            plan_id=payload["plan_id"],
                            approved=approved,
                            reason="autopilot" if approved else "cleared",
                        ),
                    )
                )
            elif kind == "execute_step":
                assert payload["observation_id"] == requests[next(reversed(requests))]
                session.deliver(
                    dict(
                        type="execution_result",
                        reply_to=key,
                        payload=dict(plan_id=payload["plan_id"], step_id=payload["step_id"], ok=True),
                    )
                )

    session = Session(Socket())
    session.hello = dict(requires_observation_id=True, screens=[dict(frame=before["window_frame"])])
    run = pure_run(session)
    run.options["arm"] = runner.HYBRID
    run.bundle = before["bundle_id"]
    run.result = dict(run_id="offline", steps=[])
    include = ["ax_tree", "window", "crop"]
    run.observe(await session.observe(include))
    pointer = Target(339.2, 532.384)
    step = dict(step_id="s11", action="hover", duration_ms=300)
    entry = Trace(step, run.obs, pointer, hover_baseline=baseline)
    monkeypatch.setattr(runner, "VISUAL_SAMPLE_S", 0)
    monkeypatch.setattr(runner, "VISUAL_SETTLE_S", 1)
    # Alternate the two recorded frames to keep sampling until the
    # final stable pair (or the outstanding seventh observation).
    monkeypatch.setattr(runner, "pixels_changed", lambda *_: True)
    await run.execute(move_for(step, pointer, run.obs, 11), "vlm", None, live_entry=entry)
    assert run.obs["observation_id"] == planned
    if scenario == "timeout":
        assert not session.deliver(dict(type="observation", reply_to=next(reversed(requests)), payload=shown))
    elif scenario == "verification":
        await run.verify_only(["ax_tree"])
    else:
        newer = await session.observe(include)
        if scenario == "stale":
            run.observe(newer)
            run.obs = shown  # Simulate an erroneous echo of the superseded handle.
        else:
            run.observe(newer)
    assert len(requests) == 9
    reveal = hover_reveal(baseline, run.obs, pointer, previous=before)
    answer, selected = resolve_marks(dict(action="drag", ax_id=-1, to_x=0.28, to_y=0.74), run.obs, reveal)
    grip = model_target(answer, run.obs)
    grip.reveal_box = selected[""]
    # The mark's diff-box centre (334.8, 534) is on the pulsing rim. Round 24
    # grips the fitted centre of the rim inside the mark instead.
    assert (grip.x, grip.y, grip.drop.x, grip.drop.y) == pytest.approx((338.8, 532, 286.72, 533.2))
    drag = move_for(dict(step_id="s12", action="drag"), grip, run.obs, 12)
    if scenario == "stale":
        with pytest.raises(CoreError, match="USER_ABORT"):
            await run.preview([drag], "hybrid_vlm")
    else:
        await run.execute(drag, "vlm", None)
    assert all(p["source"] == "hybrid_vlm" for p in sent)
    assert len(sent) == 2
    assert sent[-1].get("discarded_request_ids", []) == (
        [list(requests)[8]] if scenario in {"timeout", "verification"} else []
    )


def test_only_observed_hover_guidance():
    path = Path(__file__).parent / "fixtures/weekly-20.json.gz"
    baseline, previous, before, shown = json.loads(gzip.decompress(path.read_bytes()))
    for start, end, point in [
        (baseline, previous, Target(342.016, 529.12)),
        (previous, before, Target(343.552, 528.78)),
    ]:
        missed = hover_reveal(baseline, end, point, previous=start)
        assert not missed.boxes and "nothing new appeared" in missed.describe()
        assert "try hovering" not in missed.describe()
    revealed = hover_reveal(baseline, shown, Target(339.2, 532.384), previous=before)
    assert -1 in revealed.boxes and "[-1]" in revealed.describe()
