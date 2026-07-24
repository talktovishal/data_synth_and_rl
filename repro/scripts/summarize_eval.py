#!/usr/bin/env python3
"""Summarize AgenticQwen validation JSONL and compare two checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any


def read_scores(path: Path) -> list[float]:
    scores = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "score" not in row:
                raise ValueError(f"{path}:{line_number} has no score")
            scores.append(float(row["score"]))
    if not scores:
        raise ValueError(f"{path} has no scored examples")
    return scores


def percentile(sorted_values: list[float], probability: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def bootstrap_mean_ci(
    scores: list[float],
    *,
    seed: int,
    samples: int = 10_000,
    confidence: float = 0.95,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(scores)
    means = []
    for _ in range(samples):
        means.append(statistics.fmean(scores[rng.randrange(n)] for _ in range(n)))
    means.sort()
    alpha = (1 - confidence) / 2
    return percentile(means, alpha), percentile(means, 1 - alpha)


def summarize(scores: list[float], *, seed: int, bootstrap_samples: int) -> dict[str, Any]:
    low, high = bootstrap_mean_ci(scores, seed=seed, samples=bootstrap_samples)
    return {
        "examples": len(scores),
        "mean_score": statistics.fmean(scores),
        "completed": sum(score >= 1.0 for score in scores),
        "zero_score": sum(score <= 0.0 for score in scores),
        "bootstrap_95_ci": [low, high],
        "bootstrap_samples": bootstrap_samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--output")
    parser.add_argument("--bootstrap-seed", type=int, default=20260723)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    args = parser.parse_args()

    baseline_scores = read_scores(Path(args.baseline))
    result: dict[str, Any] = {
        "baseline": summarize(
            baseline_scores,
            seed=args.bootstrap_seed,
            bootstrap_samples=args.bootstrap_samples,
        )
    }
    if args.candidate:
        candidate_scores = read_scores(Path(args.candidate))
        result["candidate"] = summarize(
            candidate_scores,
            seed=args.bootstrap_seed + 1,
            bootstrap_samples=args.bootstrap_samples,
        )
        result["difference"] = {
            "mean_score": result["candidate"]["mean_score"] - result["baseline"]["mean_score"],
            "examples_match": len(candidate_scores) == len(baseline_scores),
        }

    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
