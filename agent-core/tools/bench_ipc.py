"""Compare inbound IPC parsing and validation on saved Shotcut observations, offline.

From agent-core run `uv run python tools/bench_ipc.py`. No daemon or model required.
"""

import gzip
import json
from functools import partial
from pathlib import Path
from statistics import median
from timeit import repeat

from pydantic import RootModel

from handiwork_core.contracts import SCHEMAS, Envelope, ipc_validator, validator

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
REFERENCE = validator(Envelope.reference)
MESSAGE = RootModel[dict]


def reference(raw):
    body = MESSAGE.model_validate_json(raw).root
    REFERENCE.validate(body)
    return body


def current(raw):
    return Envelope.model_validate_json(raw).root


def benchmark():
    examples = json.loads((SCHEMAS / "fixtures/ipc_examples.json").read_text())
    template = next(e["envelope"] for e in examples if e["envelope"]["type"] == "observation")
    with gzip.open(FIXTURES / "weekly-31.json.gz") as file:
        views = json.load(file)["views"]
    # Select small, median and large trees with a complete image in this fixture.
    views = sorted(
        (v for v in views if isinstance(v.get("window_b64"), str) and v.get("ax_tree_json")),
        key=lambda v: len(v["ax_tree_json"]["nodes"]),
    )
    for view in (views[0], views[len(views) // 2], views[-1]):
        view.pop("reencoded", None)  # fixture metadata, absent on the wire
        for image in (False, True):
            payload = view if image else view | {"window_b64": None, "window_image_size": None}
            body = template | {"payload": payload}
            raw = json.dumps(body, separators=(",", ":"))
            assert ipc_validator().is_valid(body)
            assert current(raw) == reference(raw) == body
            times = []
            for parse in (reference, current):
                samples = repeat(partial(parse, raw), repeat=5, number=10)
                times.append(median(samples) * 1000 / 10)
            before, after = times
            print(
                f"{len(view['ax_tree_json']['nodes']):4} nodes, image={image!s:5}  "
                f"{before:.3f} ms -> {after:.3f} ms  {before / after:.1f}x"
            )


if __name__ == "__main__":
    benchmark()
