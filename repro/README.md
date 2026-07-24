# AgenticQwen Qwen3-8B controlled reproduction

New to agentic RL? Follow the guided [`../tutorial/`](../tutorial/README.md)
course first. This document is the compact operator runbook; the tutorial
explains why each stage exists and walks through the important code.

This directory turns the public AgenticQwen release into an auditable experiment:

1. start from the untouched `Qwen/Qwen3-8B` checkpoint;
2. deterministically prepare the public `alibaba-pai/AgenticQwen-Data` dataset;
3. evaluate the base checkpoint on a frozen validation split;
4. run one epoch of the released agentic GRPO recipe;
5. evaluate the merged checkpoint on the identical split;
6. compare task-completion rates and retain every evaluated trajectory.

This is a reproduction of the **public method and directional result**, not an
exact reproduction of the paper's final table. The paper used additional
unreleased data and an iterative flywheel that is simplified in the public
repository.

## What this adds

- `scripts/prepare_released_data.py`: released schema -> upstream JSON and
  trainer-ready Parquet, with a deterministic ID-based split.
- `scripts/doctor.py`: local and GPU-host preflight checks without printing API
  secrets.
- `scripts/capture_run_manifest.py`: captures git, data hashes, configuration,
  package, OS, and GPU metadata.
- `scripts/summarize_eval.py`: computes completion-rate summaries and bootstrap
  confidence intervals from the validation JSONL emitted by `verl`.
- `../RL/my_script/scripts/run_virtual_tool_repro_8b.sh`: a parameterized,
  non-circular launcher for baseline evaluation, GRPO, post-training evaluation,
  and checkpoint merging.
- `tests/`: CPU-only tests for deterministic data conversion and evaluation
  summaries.

## Stage 0: local smoke tests

Python 3.10+ is sufficient for the CPU-only tests:

```bash
python -m unittest discover -s repro/tests -v
python repro/scripts/doctor.py --profile local
bash -n RL/my_script/scripts/run_virtual_tool_repro_8b.sh
```

To exercise Parquet generation locally, create an isolated environment:

```bash
python -m venv .venv-repro
source .venv-repro/bin/activate
python -m pip install -r repro/requirements-cpu.txt
```

Use `repro/requirements-cpu.lock.txt` instead when regenerating the exact
committed data artifact hashes on Python 3.12.

On Windows PowerShell, activation is:

```powershell
.\.venv-repro\Scripts\Activate.ps1
python -m pip install -r repro\requirements-cpu.txt
```

## Stage 1: prepare the released data

The default validation split contains at least 500 rows. The released file uses
the same `id` for several related task variants, so the converter keeps complete
ID groups together to prevent train/validation leakage. Groups are selected by
sorting a SHA-256 digest of `seed + released task id`; membership does not depend
on source row order or Python's random implementation.

```bash
python repro/scripts/prepare_released_data.py \
  --output-dir repro/artifacts/data \
  --val-size 500 \
  --seed 20260723 \
  --format both
```

For a cheap end-to-end infrastructure trial, cap the training set:

```bash
python repro/scripts/prepare_released_data.py \
  --output-dir repro/artifacts/data-smoke \
  --val-size 32 \
  --max-train 256 \
  --seed 20260723 \
  --format both
```

The command writes:

```text
repro/artifacts/data/
├── raw/train.json
├── raw/val.json
├── trainer/train.parquet
├── trainer/val.parquet
└── data_manifest.json
```

`data_manifest.json` records the resolved Hugging Face dataset revision, upstream
git commit, split parameters, rejection counts, membership hashes, and artifact
hashes. Do not move validation examples into training after inspecting results.
The verified manifest from the initial preparation is committed at
`repro/manifests/agenticqwen_data_seed_20260723.json`; the large data files stay
git-ignored.

## Stage 2: configure the virtual environment

On the GPU host, copy the example files:

```bash
cp repro/configs/agenticqwen_8b.env.example repro/configs/agenticqwen_8b.env
cp RL/.local.env.example RL/.local.env
```

`agenticqwen_8b.env` controls reproducible, non-secret training settings.
`RL/.local.env` contains the OpenAI-compatible endpoints used for the mock user,
mock tool, and reward judge. For the first run, pin all three roles to one exact
teacher model/version if possible.

Never commit `.local.env`.

Install the released training stack on a Linux/CUDA host:

```bash
cd RL
USE_MEGATRON=0 bash my_script/scripts/install.sh
python -m pip install --no-deps .
cd ..
python repro/scripts/doctor.py \
  --profile gpu \
  --env-file RL/.local.env \
  --data-dir repro/artifacts/data/trainer
```

The upstream installer is CUDA- and Linux-specific. Capture the resulting
environment rather than assuming a later package resolution will be identical.

## Stage 3: frozen baseline evaluation

The launcher refuses a starting model whose path contains `AgenticQwen` unless
`ALLOW_TRAINED_START=1` is explicitly set. This prevents accidentally measuring
the released trained checkpoint as the baseline.

Inspect the exact command without launching:

```bash
cd RL
REPRO_CONFIG=../repro/configs/agenticqwen_8b.env \
REPRO_MODE=eval \
RUN_LABEL=baseline \
DRY_RUN=1 \
bash my_script/scripts/run_virtual_tool_repro_8b.sh
```

Run it:

```bash
REPRO_CONFIG=../repro/configs/agenticqwen_8b.env \
REPRO_MODE=eval \
RUN_LABEL=baseline \
bash my_script/scripts/run_virtual_tool_repro_8b.sh
```

Validation uses greedy decoding with one rollout per task. Generated trajectories
are written under `repro/artifacts/runs/baseline/validation/`.

## Stage 4: agentic GRPO

```bash
REPRO_CONFIG=../repro/configs/agenticqwen_8b.env \
REPRO_MODE=train \
RUN_LABEL=grpo-seed-20260723 \
bash my_script/scripts/run_virtual_tool_repro_8b.sh
```

The default configuration follows the released 8B recipe: full-parameter GRPO,
batch size 64, 16 sampled rollouts per prompt, up to 10,000 response tokens and
15 assistant/user turns, tensor parallelism 2, one epoch, and eight GPUs.

The launcher uses `trainer.resume_mode=disable` by default. Resume only by setting
`RESUME_MODE=auto` or `RESUME_MODE=resume_path` intentionally.

Merge the latest actor checkpoint:

```bash
REPRO_CONFIG=../repro/configs/agenticqwen_8b.env \
REPRO_MODE=merge \
RUN_LABEL=grpo-seed-20260723 \
bash my_script/scripts/run_virtual_tool_repro_8b.sh
```

## Stage 5: post-training evaluation

Point `MODEL_PATH` at the merged directory without changing the validation data:

```bash
MODEL_PATH=repro/artifacts/runs/grpo-seed-20260723/checkpoints/merge \
ALLOW_TRAINED_START=1 \
REPRO_CONFIG=../repro/configs/agenticqwen_8b.env \
REPRO_MODE=eval \
RUN_LABEL=post-grpo-seed-20260723 \
bash my_script/scripts/run_virtual_tool_repro_8b.sh
```

Summarize the baseline and trained outputs:

```bash
python repro/scripts/summarize_eval.py \
  --baseline repro/artifacts/runs/baseline/validation/0.jsonl \
  --candidate repro/artifacts/runs/post-grpo-seed-20260723/validation/0.jsonl \
  --output repro/artifacts/runs/comparison.json \
  --bootstrap-seed 20260723
```

Treat a single run as evidence that the pipeline works, not as a final model
comparison. A credible reported result should use at least three training seeds
or document why that was economically infeasible.

## GPU recommendation

For the faithful public 8B recipe, rent **one node with 8 x H100 80 GB or 8 x
H200 141 GB**. The upstream launcher was written for 8 x H100. Eight A100 80 GB
may work with lower throughput and possible reductions to rollout concurrency,
but should be classified as an adapted run.

Smaller options are useful only as infrastructure trials:

| Hardware | Suitable use |
|---|---|
| 1 x 24-48 GB GPU | data prep, endpoint tests, inference with quantization |
| 2-4 x H100 80 GB | reduced batch/rollout/context smoke run |
| 8 x A100 80 GB | plausible adapted full-parameter run |
| 8 x H100/H200 | recommended reproduction target |

The long multi-turn rollouts dominate memory and cost. Reducing `ROLLOUT_N`,
`MAX_RESPONSE_LENGTH`, `TRAIN_BATCH_SIZE`, or `MAX_TURNS` makes a useful smoke
test but is no longer the released recipe.

## Acceptance criteria

The reproduction gate is complete only when:

- the baseline and candidate use the same validation membership hash;
- the base run starts from `Qwen/Qwen3-8B`;
- mock-user, mock-tool, and judge model identifiers are pinned and recorded;
- both validation JSONL files are retained;
- the candidate completion rate and confidence interval are reported;
- failure examples are inspected for judge errors and reward hacking;
- the exact code commit, data revision, command, packages, and GPU inventory are
  present in each run manifest.
