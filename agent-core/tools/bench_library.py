"""Compare menu lookups through the local API using an in-memory library.

From agent-core run `uv run python tools/bench_library.py`. This measures FastAPI's
in-process response, JSON decoding and app filtering. It excludes menu drawing,
network transport, task execution and model calls.
"""

import json
import os
import secrets
import tempfile
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from fastapi.testclient import TestClient

from handiwork_core.contracts import SCHEMAS
from handiwork_core.main import create_app


def compare(client, bundle, total):
    # The first 20 tasks belong to the selected app. Check the full ordered
    # summaries on every iteration, even if both paths happen to be equally fast.
    visible = min(total, 20)
    expected = [f"task_{i}" for i in reversed(range(visible))]
    params = ({"summary": True}, {"summary": True, "bundle_id": bundle})
    timings = [[], []]
    sizes = [0, 0]
    for trial in range(24):
        pair = []
        for path in (0, 1) if trial % 2 else (1, 0):
            start = perf_counter_ns()
            reply = client.get("/api/skills", params=params[path])
            rows = reply.json()
            matches = [row for row in rows if row["bundle_id"] == bundle]
            elapsed = (perf_counter_ns() - start) / 1e6
            reply.raise_for_status()
            assert len(rows) == (visible if path else total)
            assert [row["skill_id"] for row in matches] == expected
            pair.append(matches)
            if trial >= 4:
                timings[path].append(elapsed)
            sizes[path] = len(reply.content)
        assert pair[0] == pair[1]
    old, new = map(median, timings)
    print(f"{total:6} {visible:8} {old:9.3f} {new:9.3f} {sizes[0]:10} {sizes[1]:10}")


def benchmark(home):
    task = json.loads((SCHEMAS / "fixtures/skill_example.json").read_text())
    token = secrets.token_urlsafe(32)
    settings = {
        "HOME": home,
        "PYTHON_DOTENV_DISABLED": "1",
        "HANDIWORK_VLM": "none",
        "HANDIWORK_DB_PATH": ":memory:",
        "HANDIWORK_API_TOKEN": token,
    }
    with (
        patch.dict(os.environ, settings, clear=True),
        TestClient(
            create_app(), base_url="http://127.0.0.1:18420", headers={"x-handiwork-token": token}
        ) as client,
    ):
        store = client.app.state.service.store
        print(" tasks  visible    all_ms    app_ms  all_bytes  app_bytes")
        count = 0
        for total in (1, 20, 500, 2000):
            for i in range(count, total):
                bundle = task["bundle_id"] if i < 20 else f"com.example.other{i % 50}"
                item = task | {"skill_id": f"task_{i}", "bundle_id": bundle}
                client.portal.call(store.save, item, item["skill_id"], {})
            count = total
            compare(client, task["bundle_id"], total)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        benchmark(scratch)
