#!/usr/bin/env python3
"""Capture immutable metadata for an AgenticQwen reproduction run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def command_output(command: list[str], cwd: Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def public_environment() -> dict[str, str]:
    prefixes = (
        "MODEL_",
        "PROJECT_",
        "EXPERIMENT_",
        "N_GPUS_",
        "TRAIN_",
        "VAL_",
        "MAX_",
        "PPO_",
        "LEARNING_",
        "ROLLOUT_",
        "TENSOR_",
        "GPU_",
        "TOTAL_",
        "SAVE_",
        "TEST_",
        "RESUME_",
        "RUN_",
        "REPRO_",
    )
    result = {}
    for key, value in os.environ.items():
        if key.startswith(prefixes) and not any(marker in key for marker in SECRET_MARKERS):
            result[key] = value
    return dict(sorted(result.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--command-file")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    train_file = Path(args.train_file).resolve()
    val_file = Path(args.val_file).resolve()
    command_path = Path(args.command_file).resolve() if args.command_file else None

    gpu_query = command_output(
        [
            shutil.which("nvidia-smi") or "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.total,driver_version",
            "--format=csv,noheader",
        ]
    )
    pip_freeze = command_output([sys.executable, "-m", "pip", "freeze"])

    manifest = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": args.stage,
        "model": args.model,
        "repository": {
            "commit": command_output(["git", "rev-parse", "HEAD"], repo_root),
            "branch": command_output(["git", "branch", "--show-current"], repo_root),
            "status": command_output(["git", "status", "--short"], repo_root),
            "remotes": command_output(["git", "remote", "-v"], repo_root),
        },
        "data": {
            "train_file": str(train_file),
            "train_sha256": sha256_file(train_file),
            "val_file": str(val_file),
            "val_sha256": sha256_file(val_file),
        },
        "runtime": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "pip_freeze": pip_freeze.splitlines() if pip_freeze else None,
        },
        "gpus": gpu_query.splitlines() if gpu_query else None,
        "public_environment": public_environment(),
        "command": (
            command_path.read_text(encoding="utf-8")
            if command_path and command_path.exists()
            else None
        ),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Run manifest: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
