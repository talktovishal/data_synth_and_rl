#!/usr/bin/env python3
"""Prepare the released AgenticQwen data for the vendored verl trainer.

The split is based on SHA-256(seed + id), so membership is independent of input
row order and Python/runtime versions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

DEFAULT_REPO_ID = "alibaba-pai/AgenticQwen-Data"
DEFAULT_FILENAME = "agenticqwen_synthetic_data.parquet"
REQUIRED_TEXT_FIELDS = (
    "id",
    "system",
    "user",
    "task_background",
    "rubrics",
    "test_policy",
    "user_escape_strategy",
)


def parse_json_value(value: Any, *, default: Any) -> Any:
    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return default
    return default


def first_role(messages: list[dict[str, Any]], role: str) -> str:
    for message in messages:
        if message.get("role") == role and isinstance(message.get("content"), str):
            return message["content"]
    return ""


def convert_release_row(row: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    messages = parse_json_value(row.get("messages_json"), default=[])
    if not isinstance(messages, list):
        messages = []

    system = row.get("system") or first_role(messages, "system")
    user = row.get("user") or first_role(messages, "user")
    task_id = str(row.get("id") or "").strip()

    missing = []
    for field in REQUIRED_TEXT_FIELDS:
        value = task_id if field == "id" else row.get(field)
        if field == "system":
            value = system
        elif field == "user":
            value = user
        if not isinstance(value, str) or not value.strip():
            missing.append(field)
    if missing:
        return None, "missing:" + ",".join(missing)

    if "<policy>" not in system or "</policy>" not in system:
        return None, "system_missing_policy_tags"
    if "<tools>" not in system or "</tools>" not in system:
        return None, "system_missing_tools_tags"

    tool_return_expected = parse_json_value(
        row.get("tool_return_expected_json", row.get("tool_return_expected")),
        default={},
    )
    if not isinstance(tool_return_expected, (dict, list)):
        return None, "invalid_tool_return_expected"

    converted = {
        "id": task_id,
        "prompt": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "task_background": row["task_background"],
        "rubrics": row["rubrics"],
        "test_policy": row["test_policy"],
        "user_escape_strategy": row["user_escape_strategy"],
        "tool_return_expected": tool_return_expected,
    }
    return converted, None


def stable_key(seed: int, task_id: str) -> str:
    return hashlib.sha256(f"{seed}\0{task_id}".encode()).hexdigest()


def example_fingerprint(example: dict[str, Any]) -> str:
    payload = {key: value for key, value in example.items() if key != "id"}
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def split_examples(
    rows: Iterable[dict[str, Any]],
    *,
    seed: int,
    val_size: int,
    max_train: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    groups: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    seen_fingerprints: set[str] = set()
    rejected: Counter[str] = Counter()

    for row in rows:
        converted, reason = convert_release_row(row)
        if reason:
            rejected[reason] += 1
            continue
        assert converted is not None
        source_task_id = converted["id"]
        fingerprint = example_fingerprint(converted)
        row_key = f"{source_task_id}\0{fingerprint}"
        if row_key in seen_fingerprints:
            rejected["duplicate_row"] += 1
            continue
        seen_fingerprints.add(row_key)
        converted["id"] = f"{source_task_id}::{fingerprint[:16]}"
        groups.setdefault(source_task_id, []).append((fingerprint, converted))

    ordered_groups = sorted(groups.items(), key=lambda item: stable_key(seed, item[0]))
    for _, examples in ordered_groups:
        examples.sort(key=lambda item: item[0])
    if val_size < 1:
        raise ValueError("--val-size must be at least 1")
    total_rows = sum(len(examples) for _, examples in ordered_groups)
    if total_rows <= val_size:
        raise ValueError(
            f"Only {total_rows} valid unique rows remain; --val-size={val_size} "
            "would leave no training examples."
        )

    validation: list[dict[str, Any]] = []
    train: list[dict[str, Any]] = []
    selecting_validation = True
    for _, examples in ordered_groups:
        converted_examples = [item[1] for item in examples]
        if selecting_validation:
            validation.extend(converted_examples)
            if len(validation) >= val_size:
                selecting_validation = False
        else:
            train.extend(converted_examples)

    if max_train is not None:
        if max_train < 1:
            raise ValueError("--max-train must be at least 1")
        limited_train: list[dict[str, Any]] = []
        for _, examples in ordered_groups:
            converted_examples = [item[1] for item in examples]
            if converted_examples[0] in validation:
                continue
            limited_train.extend(converted_examples)
            if len(limited_train) >= max_train:
                break
        train = limited_train
    return train, validation, rejected


def read_json_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError(f"{path} must contain a JSON array")
    return value


def read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Parquet input requires pyarrow. Install repro/requirements-cpu.txt."
        ) from exc
    table = pq.read_table(path)
    return table.to_pylist()


def load_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if args.input:
        input_path = Path(args.input).resolve()
        if input_path.suffix.lower() == ".parquet":
            rows = read_parquet_rows(input_path)
        else:
            rows = read_json_rows(input_path)
        return rows, {
            "kind": "local",
            "path": str(input_path),
            "sha256": sha256_file(input_path),
        }

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face download requires huggingface-hub. "
            "Install repro/requirements-cpu.txt."
        ) from exc

    info = HfApi().dataset_info(args.repo_id, revision=args.revision)
    resolved_revision = info.sha
    downloaded = hf_hub_download(
        repo_id=args.repo_id,
        filename=args.filename,
        repo_type="dataset",
        revision=resolved_revision,
        cache_dir=args.cache_dir,
    )
    source_path = Path(downloaded)
    rows = read_parquet_rows(source_path)
    return rows, {
        "kind": "huggingface",
        "repo_id": args.repo_id,
        "filename": args.filename,
        "requested_revision": args.revision,
        "resolved_revision": resolved_revision,
        "downloaded_path": str(source_path.resolve()),
        "sha256": sha256_file(source_path),
    }


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(rows, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")


def write_trainer_parquet(
    repo_root: Path,
    train: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise RuntimeError(
            "Trainer Parquet output requires datasets and pyarrow. "
            "Install repro/requirements-cpu.txt."
        ) from exc

    sys.path.insert(0, str(repo_root / "RL"))
    from my_script.data_process.virtual_tool_use_convert_parquet import (  # noqa: PLC0415
        make_map_fn,
        normalize_examples_before_arrow,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows, name in (
        ("train", train, "train.parquet"),
        ("test", validation, "val.parquet"),
    ):
        normalized = normalize_examples_before_arrow(rows)
        dataset = Dataset.from_list(normalized)
        dataset = dataset.map(make_map_fn(split), with_indices=True)
        dataset.to_parquet(output_dir / name)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def membership_hash(rows: list[dict[str, Any]]) -> str:
    payload = "\n".join(sorted(row["id"] for row in rows)).encode()
    return hashlib.sha256(payload).hexdigest()


def git_commit(repo_root: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def git_is_dirty(repo_root: Path) -> bool | None:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    return bool(result.stdout.strip()) if result.returncode == 0 else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Local JSON, JSONL, or Parquet source (for offline use)")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--filename", default=DEFAULT_FILENAME)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--cache-dir", default="repro/cache/huggingface")
    parser.add_argument("--output-dir", default="repro/artifacts/data")
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument(
        "--format",
        choices=("json", "parquet", "both"),
        default="both",
        help="Write upstream JSON, trainer Parquet, or both.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    output_dir = Path(args.output_dir).resolve()

    rows, source = load_rows(args)
    train, validation, rejected = split_examples(
        rows,
        seed=args.seed,
        val_size=args.val_size,
        max_train=args.max_train,
    )

    artifacts: dict[str, dict[str, Any]] = {}
    if args.format in {"json", "both"}:
        for name, records in (("train", train), ("val", validation)):
            path = output_dir / "raw" / f"{name}.json"
            write_json(path, records)
            artifacts[f"raw/{name}.json"] = {
                "rows": len(records),
                "sha256": sha256_file(path),
            }

    if args.format in {"parquet", "both"}:
        trainer_dir = output_dir / "trainer"
        write_trainer_parquet(repo_root, train, validation, trainer_dir)
        for name, records in (("train", train), ("val", validation)):
            path = trainer_dir / f"{name}.parquet"
            artifacts[f"trainer/{name}.parquet"] = {
                "rows": len(records),
                "sha256": sha256_file(path),
            }

    manifest = {
        "schema_version": 1,
        "source": source,
        "repository": {
            "git_commit": git_commit(repo_root),
            "git_dirty": git_is_dirty(repo_root),
            "preparation_script_sha256": sha256_file(Path(__file__).resolve()),
        },
        "split": {
            "algorithm": (
                "group by released id; sort groups by sha256(seed + NUL + released id); "
                "add complete groups to validation until at least val_size rows"
            ),
            "seed": args.seed,
            "requested_val_size": args.val_size,
            "max_train": args.max_train,
            "train_rows": len(train),
            "validation_rows": len(validation),
            "train_source_groups": len({row["id"].split("::", 1)[0] for row in train}),
            "validation_source_groups": len(
                {row["id"].split("::", 1)[0] for row in validation}
            ),
            "train_membership_sha256": membership_hash(train),
            "validation_membership_sha256": membership_hash(validation),
        },
        "rejected": dict(sorted(rejected.items())),
        "artifacts": artifacts,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "data_manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"Prepared {len(train)} train and {len(validation)} validation rows.")
    print(f"Rejected rows: {sum(rejected.values())} {dict(rejected)}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
