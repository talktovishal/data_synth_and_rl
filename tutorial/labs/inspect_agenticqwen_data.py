#!/usr/bin/env python3
"""Inspect trainer-ready AgenticQwen data and write a tutorial report."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

POLICY_RE = re.compile(r"<policy>(.*?)</policy>", re.DOTALL)
TOOLS_RE = re.compile(r"<tools>(.*?)</tools>", re.DOTALL)


def released_group_id(variant_id: str) -> str:
    return variant_id.split("::", 1)[0]


def extract_tag(pattern: re.Pattern[str], text: str) -> str:
    matches = pattern.findall(text)
    return matches[-1].strip() if matches else ""


def percentile(values: list[int], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def numeric_summary(values: list[int]) -> dict[str, float]:
    if not values:
        return {"min": 0, "median": 0, "p90": 0, "p99": 0, "max": 0, "mean": 0}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "p90": percentile(values, 0.90),
        "p99": percentile(values, 0.99),
        "max": max(values),
        "mean": statistics.fmean(values),
    }


def parse_expected_paths(value: str) -> tuple[int, int, list[str], list[str]]:
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return 0, 0, [], []
    if not isinstance(parsed, dict):
        return 0, 0, [], []
    normal = parsed.get("normal_path") or []
    hack = parsed.get("hack_path") or []
    if not isinstance(normal, list):
        normal = []
    if not isinstance(hack, list):
        hack = []

    def names(path: Any) -> list[str]:
        if not isinstance(path, list):
            return []
        return [
            str(step.get("tool_name", "<unnamed>"))
            for step in path
            if isinstance(step, dict)
        ]

    return len(normal), len(hack), names(normal), names(hack)


def read_split(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "This lab requires pyarrow. Install repro/requirements-cpu.txt."
        ) from exc
    return pq.read_table(path).to_pylist()


def prompt_parts(row: dict[str, Any]) -> tuple[str, str]:
    prompt = row.get("prompt") or []
    system = prompt[0].get("content", "") if len(prompt) > 0 else ""
    user = prompt[1].get("content", "") if len(prompt) > 1 else ""
    return system, user


def summarize_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    row_list = list(rows)
    group_counts = Counter(released_group_id(str(row["id"])) for row in row_list)
    lengths: dict[str, list[int]] = {
        "system": [],
        "policy": [],
        "tools": [],
        "user": [],
        "task_background": [],
        "rubrics": [],
        "expected_world_state": [],
        "normal_path_steps": [],
        "hack_path_steps": [],
    }
    invalid_world_state = 0
    missing_policy = 0
    missing_tools = 0

    for row in row_list:
        system, user = prompt_parts(row)
        policy = extract_tag(POLICY_RE, system)
        tools = extract_tag(TOOLS_RE, system)
        if not policy:
            missing_policy += 1
        if not tools:
            missing_tools += 1

        expected = row.get("tool_return_expected") or ""
        normal_count, hack_count, _, _ = parse_expected_paths(expected)
        try:
            json.loads(expected)
        except (json.JSONDecodeError, TypeError):
            invalid_world_state += 1

        lengths["system"].append(len(system))
        lengths["policy"].append(len(policy))
        lengths["tools"].append(len(tools))
        lengths["user"].append(len(user))
        lengths["task_background"].append(len(row.get("task_background") or ""))
        lengths["rubrics"].append(len(row.get("rubrics") or ""))
        lengths["expected_world_state"].append(len(expected))
        lengths["normal_path_steps"].append(normal_count)
        lengths["hack_path_steps"].append(hack_count)

    return {
        "rows": len(row_list),
        "groups": len(group_counts),
        "group_sizes": numeric_summary(list(group_counts.values())),
        "lengths": {name: numeric_summary(values) for name, values in lengths.items()},
        "missing_policy_tags": missing_policy,
        "missing_tools_tags": missing_tools,
        "invalid_world_state_json": invalid_world_state,
        "group_ids": set(group_counts),
    }


def fmt(value: float | int) -> str:
    if isinstance(value, float) and not value.is_integer():
        return f"{value:.1f}"
    return str(int(value))


def summary_table(summary: dict[str, Any]) -> list[str]:
    labels = {
        "system": "System prompt characters",
        "policy": "Policy characters",
        "tools": "Tool-schema characters",
        "user": "Initial user characters",
        "task_background": "Private background characters",
        "rubrics": "Rubric characters",
        "expected_world_state": "Expected-world-state characters",
        "normal_path_steps": "Expected normal-path steps",
        "hack_path_steps": "Expected hack-path steps",
    }
    lines = [
        "| Quantity | Min | Median | Mean | P90 | P99 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in labels.items():
        values = summary["lengths"][key]
        lines.append(
            f"| {label} | {fmt(values['min'])} | {fmt(values['median'])} | "
            f"{fmt(values['mean'])} | {fmt(values['p90'])} | "
            f"{fmt(values['p99'])} | {fmt(values['max'])} |"
        )
    return lines


def excerpt(value: str, limit: int = 600) -> str:
    compact = re.sub(r"\s+", " ", value).strip()
    return compact if len(compact) <= limit else compact[:limit] + "…"


def sample_section(row: dict[str, Any], split: str, index: int) -> list[str]:
    system, user = prompt_parts(row)
    policy = extract_tag(POLICY_RE, system)
    tools = extract_tag(TOOLS_RE, system)
    normal_count, hack_count, normal_names, hack_names = parse_expected_paths(
        row.get("tool_return_expected") or ""
    )
    return [
        "## One decomposed example",
        "",
        f"- Split: `{split}`",
        f"- Row index: `{index}`",
        f"- Unique variant ID: `{row['id']}`",
        f"- Released group ID: `{released_group_id(str(row['id']))}`",
        f"- Expected normal path: {normal_count} step(s), `{normal_names}`",
        f"- Expected hack path: {hack_count} step(s), `{hack_names}`",
        "",
        "### Student-visible initial user request",
        "",
        f"> {excerpt(user)}",
        "",
        "### Student-visible policy excerpt",
        "",
        f"> {excerpt(policy)}",
        "",
        "### Student-visible tool-schema excerpt",
        "",
        f"> {excerpt(tools)}",
        "",
        "### Environment-private task background excerpt",
        "",
        f"> {excerpt(row.get('task_background') or '')}",
        "",
        "### Judge-only completion rubric",
        "",
        f"> {excerpt(row.get('rubrics') or '')}",
        "",
        "The expected tool/world-state values are intentionally not copied into "
        "the student prompt. They are consumed through `extra_info` by the mock "
        "environment.",
    ]


def render_report(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    manifest: dict[str, Any],
    *,
    sample_split: str,
    sample_index: int,
) -> str:
    train = summarize_rows(train_rows)
    validation = summarize_rows(val_rows)
    overlap = train["group_ids"] & validation["group_ids"]
    combined = summarize_rows([*train_rows, *val_rows])
    source = manifest.get("source", {})
    split_manifest = manifest.get("split", {})

    lines = [
        "# Generated AgenticQwen data report",
        "",
        "This report is generated by `tutorial/labs/inspect_agenticqwen_data.py`.",
        "",
        "## Provenance",
        "",
        f"- Dataset: `{source.get('repo_id', 'unknown')}`",
        f"- File: `{source.get('filename', 'unknown')}`",
        f"- Resolved revision: `{source.get('resolved_revision', 'unknown')}`",
        f"- Source SHA-256: `{source.get('sha256', 'unknown')}`",
        f"- Split seed: `{split_manifest.get('seed', 'unknown')}`",
        f"- Train membership SHA-256: "
        f"`{split_manifest.get('train_membership_sha256', 'unknown')}`",
        f"- Validation membership SHA-256: "
        f"`{split_manifest.get('validation_membership_sha256', 'unknown')}`",
        "",
        "## Isolation checks",
        "",
        "| Split | Rows | Released ID groups |",
        "|---|---:|---:|",
        f"| Train | {train['rows']} | {train['groups']} |",
        f"| Validation | {validation['rows']} | {validation['groups']} |",
        f"| Combined | {combined['rows']} | {combined['groups']} |",
        "",
        f"- Overlapping released IDs: **{len(overlap)}**",
        f"- Missing `<policy>` tags: **{combined['missing_policy_tags']}**",
        f"- Missing `<tools>` tags: **{combined['missing_tools_tags']}**",
        f"- Invalid expected-world-state JSON: "
        f"**{combined['invalid_world_state_json']}**",
        "",
        "## Related variants per released ID",
        "",
        "| Min | Median | Mean | P90 | P99 | Max |",
        "|---:|---:|---:|---:|---:|---:|",
        (
            f"| {fmt(combined['group_sizes']['min'])} | "
            f"{fmt(combined['group_sizes']['median'])} | "
            f"{fmt(combined['group_sizes']['mean'])} | "
            f"{fmt(combined['group_sizes']['p90'])} | "
            f"{fmt(combined['group_sizes']['p99'])} | "
            f"{fmt(combined['group_sizes']['max'])} |"
        ),
        "",
        "## Record-size and path statistics",
        "",
        *summary_table(combined),
        "",
    ]

    sample_rows = train_rows if sample_split == "train" else val_rows
    if sample_index < 0 or sample_index >= len(sample_rows):
        raise IndexError(
            f"--sample-index {sample_index} is outside {sample_split} "
            f"range 0..{len(sample_rows) - 1}"
        )
    lines.extend(sample_section(sample_rows[sample_index], sample_split, sample_index))
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Zero group overlap demonstrates task-family isolation, not merely "
            "unique row IDs.",
            "- Large system prompts contain both policy and tool definitions; "
            "they are a major context-length and rollout-memory driver.",
            "- Private background, rubric, and expected world state are environment "
            "or judge inputs, not student-visible answer keys.",
            "- Normal/hack path lengths describe expected environment interactions; "
            "they are not copied as target action sequences.",
            "",
        ]
    )
    return "\n".join(lines).rstrip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="repro/artifacts/data/trainer")
    parser.add_argument("--manifest", default="repro/artifacts/data/data_manifest.json")
    parser.add_argument("--output")
    parser.add_argument("--sample-split", choices=("train", "val"), default="val")
    parser.add_argument("--sample-index", type=int, default=0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data_dir = Path(args.data_dir)
    manifest_path = Path(args.manifest)
    train_rows = read_split(data_dir / "train.parquet")
    val_rows = read_split(data_dir / "val.parquet")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = render_report(
        train_rows,
        val_rows,
        manifest,
        sample_split=args.sample_split,
        sample_index=args.sample_index,
    )
    print(report)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report + "\n", encoding="utf-8")
        print(f"\nWrote report to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
