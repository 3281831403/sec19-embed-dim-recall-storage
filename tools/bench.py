"""Deterministic benchmark for sec19-embed-dim-recall-storage.

Runs one workload at the chosen scale, prints the current quality and
serialized size and compares both against the acceptance thresholds.
"""

import argparse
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


SCENES = {
    "small": {'corpus': 20, 'dim': 16, 'active': 5, 'nq': 12},
    "large": {'corpus': 160, 'dim': 40, 'nq': 24},
}


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
