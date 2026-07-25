#!/usr/bin/env python3
"""Preflight the public AgenticQwen reproduction without exposing secrets."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REQUIRED_ENDPOINT_KEYS = (
    "MOCK_USER_API_BASE",
    "MOCK_USER_API_KEY",
    "MOCK_USER_MODEL_NAME",
    "MOCK_TOOL_API_BASE",
    "MOCK_TOOL_API_KEY",
    "MOCK_TOOL_MODEL_NAME",
    "REWARD_API_BASE",
    "REWARD_API_KEY",
    "REWARD_MODEL_NAME",
)


@dataclass
class Check:
    name: str
    status: str
    detail: str


def load_env_file(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    if not path.exists():
        return result
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key.strip()] = value.strip().strip("\"'")
    return result


def gpu_inventory() -> tuple[list[dict[str, float | str]], str | None]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return [], "nvidia-smi is not installed or not on PATH"
    result = subprocess.run(
        [
            executable,
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        return [], result.stderr.strip() or "nvidia-smi failed"
    gpus = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        name, memory = [part.strip() for part in line.rsplit(",", 1)]
        gpus.append({"name": name, "memory_mib": float(memory)})
    return gpus, None


def add(checks: list[Check], name: str, ok: bool, detail: str, *, warning: bool = False) -> None:
    status = "pass" if ok else ("warn" if warning else "fail")
    checks.append(Check(name, status, detail))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("local", "gpu"), default="local")
    parser.add_argument("--env-file", default="RL/.local.env")
    parser.add_argument("--data-dir", default="repro/artifacts/data/trainer")
    parser.add_argument("--min-gpus", type=int, default=8)
    parser.add_argument("--min-memory-gib", type=float, default=79)
    parser.add_argument("--json-output")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    checks: list[Check] = []

    add(
        checks,
        "python",
        sys.version_info >= (3, 10),
        f"{platform.python_implementation()} {platform.python_version()}",
    )
    required_files = (
        "RL/verl/trainer/main_ppo.py",
        "RL/my_script/reward_function.py",
        "RL/my_script/tool_config.yaml",
        "RL/my_script/scripts/run_virtual_tool_repro_8b.sh",
    )
    for relative in required_files:
        add(checks, relative, (repo_root / relative).exists(), "present" if (repo_root / relative).exists() else "missing")

    demo_path = repo_root / "RL/my_data/raw/tool_use/tool_use_demo.json"
    try:
        demo = json.loads(demo_path.read_text(encoding="utf-8"))
        valid_demo = bool(demo) and all(
            key in demo[0]
            for key in ("id", "prompt", "task_background", "rubrics", "tool_return_expected")
        )
        add(checks, "bundled demo schema", valid_demo, f"{len(demo)} examples")
    except Exception as exc:  # pragma: no cover - diagnostic path
        add(checks, "bundled demo schema", False, repr(exc))

    optional_modules = ("datasets", "pyarrow", "huggingface_hub")
    for module in optional_modules:
        present = importlib.util.find_spec(module) is not None
        add(
            checks,
            f"python module: {module}",
            present,
            "installed" if present else "needed for released-data preparation",
            warning=args.profile == "local",
        )

    data_dir = (repo_root / args.data_dir).resolve()
    train_path = data_dir / "train.parquet"
    val_path = data_dir / "val.parquet"
    data_present = train_path.exists() and val_path.exists()
    add(
        checks,
        "trainer data files",
        data_present,
        str(data_dir),
        warning=args.profile == "local",
    )
    if data_present and importlib.util.find_spec("pyarrow") is not None:
        import pyarrow.parquet as pq

        train_table = pq.read_table(train_path, columns=["id"])
        val_table = pq.read_table(val_path, columns=["id"])
        train_groups = {
            str(value).split("::", 1)[0]
            for value in train_table.column("id").to_pylist()
        }
        val_groups = {
            str(value).split("::", 1)[0]
            for value in val_table.column("id").to_pylist()
        }
        leakage = train_groups & val_groups
        add(
            checks,
            "group-safe split",
            not leakage,
            (
                f"train_rows={train_table.num_rows}, val_rows={val_table.num_rows}, "
                f"overlapping_released_ids={len(leakage)}"
            ),
        )

        manifest_path = data_dir.parent / "data_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            artifact_data = manifest.get("artifacts", {})
            expected_train = artifact_data.get("trainer/train.parquet", {}).get("sha256")
            expected_val = artifact_data.get("trainer/val.parquet", {}).get("sha256")
            hashes_match = (
                expected_train == sha256_file(train_path)
                and expected_val == sha256_file(val_path)
            )
            add(
                checks,
                "trainer artifact hashes",
                hashes_match,
                f"manifest={manifest_path}",
            )
        else:
            add(
                checks,
                "data manifest",
                False,
                f"missing {manifest_path}",
                warning=args.profile == "local",
            )

    if args.profile == "gpu":
        add(checks, "operating system", platform.system() == "Linux", platform.platform())
        gpus, gpu_error = gpu_inventory()
        add(checks, "NVIDIA inventory", gpu_error is None, gpu_error or f"{len(gpus)} GPU(s)")
        if gpu_error is None:
            add(
                checks,
                "GPU count",
                len(gpus) >= args.min_gpus,
                f"found {len(gpus)}, require {args.min_gpus}",
            )
            smallest_gib = min((float(gpu["memory_mib"]) / 1024 for gpu in gpus), default=0)
            add(
                checks,
                "GPU memory",
                smallest_gib >= args.min_memory_gib,
                f"smallest GPU {smallest_gib:.1f} GiB, require {args.min_memory_gib:.1f} GiB",
            )

        env_path = (repo_root / args.env_file).resolve()
        file_env = load_env_file(env_path)
        missing = []
        placeholders = []
        for key in REQUIRED_ENDPOINT_KEYS:
            value = os.getenv(key, file_env.get(key, ""))
            if not value:
                missing.append(key)
            elif "replace-" in value or "your-endpoint" in value:
                placeholders.append(key)
        add(
            checks,
            "LLM endpoint configuration",
            not missing and not placeholders,
            f"missing={missing}, placeholders={placeholders}; values are not printed",
        )

    for check in checks:
        marker = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}[check.status]
        print(f"[{marker}] {check.name}: {check.detail}")

    if args.json_output:
        output = Path(args.json_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps([asdict(check) for check in checks], indent=2) + "\n",
            encoding="utf-8",
        )

    failures = [check for check in checks if check.status == "fail"]
    print(f"Summary: {len(checks) - len(failures)} non-failing, {len(failures)} failing.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
