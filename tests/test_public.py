"""Public acceptance tests for sec19-embed-dim-recall-storage.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it and scores through the restored copy.  Functional checks run
first; the two objectives are then asserted together: the quality floor and
the serialized size ceiling.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import embedrecall as mod

QUALITY_MIN = 0.85
SIZE_MAX = 3200

def make_workload(seed, corpus=140, dim=32, active=8, nq=16, profile="base"):
    rnd = random.Random(seed)
    active = min(active, dim)
    if profile == "spread":
        indices = sorted(rnd.sample(range(dim), active))
    else:
        indices = list(range(active))
    if profile == "sparse":
        indices = indices[:max(3, len(indices) - 3)]

    def make_vec():
        values = [0.0] * dim
        for j in indices:
            values[j] = round(rnd.uniform(-1.0, 1.0) * 64.0) / 64.0
        return values

    samples = [make_vec() for _ in range(corpus)]
    queries = [make_vec() for _ in range(nq)]
    truth = []
    for query in queries:
        ranked = []
        for index, vector in enumerate(samples):
            dot = sum(a * b for a, b in zip(query, vector))
            ranked.append((-dot, index))
        ranked.sort()
        truth.append([index for _, index in ranked[:5]])
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    total = 0.0
    for pred, wanted in zip(preds, truth):
        total += len(set(pred) & set(wanted)) / len(wanted)
    return total / len(truth)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    limit = len(workload["samples"])
    for pred in preds:
        assert isinstance(pred, (list, tuple)) and len(pred) == 5, "five ids expected"
        assert len(set(pred)) == 5, "ids must be distinct"
        for index in pred:
            assert isinstance(index, int) and 0 <= index < limit, "id out of range"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_embed_recall():
    assert_balanced(1901, corpus=140, dim=32)


def test_wide_embedding():
    assert_balanced(1902, corpus=160, dim=40)


def test_narrow_embedding():
    assert_balanced(1903, corpus=100, dim=24)


def test_compact_roundtrip():
    workload = make_workload(1904, corpus=120, dim=32)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_spread_active_dimensions():
    assert_balanced(1905, corpus=150, dim=36, profile='spread')

