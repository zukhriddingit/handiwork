"""Time saved-task matching against the Python schema validator, without a Mac app or model.

From agent-core run `uv run python tools/bench_matching.py`. This includes SQLite
search, parsing, schema and dependency checks, scoring and candidate selection.
It excludes app observation, human approval and execution.
"""

import json
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from pydantic import model_validator

from handiwork_core.compiler.skill_schema import Skill
from handiwork_core.contracts import SCHEMAS, validator
from handiwork_core.memory import episodic_store


class ReferenceSkill(Skill):
    """Use the original Python schema path and the same dependency checks."""

    @model_validator(mode="after")
    def check_schema(self, info):
        validator(self.reference).validate(self.root)
        return self


def compare(length, count):
    doc = json.loads((SCHEMAS / "fixtures/skill_example.json").read_text())
    steps = []
    for i in range(length):
        step = doc["steps"][i % len(doc["steps"])].copy()
        step.pop("depends_on", None)
        steps.append(step | {"step_id": f"s{i}"})
    bundle = "com.example.reports"
    store = episodic_store.Store(":memory:")
    try:
        for i in range(count):
            item = doc | dict(
                bundle_id=bundle, skill_id=f"export_{i}", steps=steps, window_context=f"Report {i}"
            )
            context = {"defaults": {"filename": f"report {i}"}}
            key = f"report {i}"
            store.save(item, key, context)
        # Every candidate has the same triggers. The window title breaks the tie.
        times = {ReferenceSkill: [], Skill: []}
        for trial in range(24):
            order = (ReferenceSkill, Skill) if trial % 2 else (Skill, ReferenceSkill)
            for model in order:
                with patch.object(episodic_store, "Skill", model):
                    start = perf_counter_ns()
                    result = store.match(bundle, "export csv", f"Report {count - 1}")
                    ms = (perf_counter_ns() - start) / 1e6
                assert result == (item, context, key)
                if trial >= 4:
                    times[model].append(ms)
        old, new = median(times[ReferenceSkill]), median(times[Skill])
        print(f"{length:5d} {count:10d} {old:10.3f} {new:10.3f} {old / new:7.1f}x")
    finally:
        store.db.close()


if __name__ == "__main__":
    print("steps candidates  python_ms current_ms  speedup")
    for steps in (1, 4, 20, 50):
        for candidates in (1, 20):
            compare(steps, candidates)
