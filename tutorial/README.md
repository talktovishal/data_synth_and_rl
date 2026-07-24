# Learn Agentic RL by reproducing AgenticQwen

This is a learn-by-building course. The project is not complete when a training
command exits successfully; it is complete when you can explain the data flow,
trace a rollout, derive the learning signal, defend the experiment, diagnose
failures, and reproduce the result on a fresh machine.

The running project is deliberately concrete:

> Starting from untouched `Qwen/Qwen3-8B`, does one epoch of the public
> AgenticQwen full-parameter GRPO recipe improve held-out completion rate in its
> virtual multi-turn tool environment?

We will answer that question first. Kimi-based trajectory distillation and
GDPval-style artifact tasks come later, after this baseline is understood and
reproduced.

## How to use the course

Every module has the same six parts:

1. **Question** — the problem the module answers.
2. **Mental model** — the concepts in plain language and precise terms.
3. **Code tour** — the small set of source files that implements the concept.
4. **Lab** — a command you run or a change you make.
5. **Artifact** — evidence produced by the lab.
6. **Exit gate** — what you must be able to demonstrate before continuing.

Do not skip an exit gate. Later modules assume the earlier mental model is
solid. Keep a copy of [`LEARNING_LOG_TEMPLATE.md`](LEARNING_LOG_TEMPLATE.md) as
your lab notebook.

## The system we are building

```mermaid
flowchart LR
    D["Task/environment record"] --> P["Student policy<br/>Qwen3-8B"]
    P --> A["Action or tool call"]
    A --> E["Mock user + mock tool<br/>LLM-backed environment"]
    E --> O["Observation"]
    O --> P
    P --> T["Terminated trajectory"]
    T --> J["Rubric judge"]
    J --> R["Binary reward"]
    R --> G["GRPO advantage + policy update"]
    G --> P
```

There are four model roles, even if one provider serves several of them:

- **student policy** — the Qwen3-8B weights we evaluate and update;
- **mock user** — reveals private user details or reacts to the agent;
- **mock tool** — simulates structured tool execution against a hidden world
  state;
- **reward judge** — decides whether the completed trajectory satisfies the
  rubric.

Only the first model is trained in this reproduction. The other three define
the environment and reward measurement, so their exact versions must be pinned.

## Curriculum

| Module | Learn | Do | Exit artifact | Compute |
|---|---|---|---|---|
| 0. Experimental contract | Hypothesis, treatment, controls, metric, threats | Freeze the question and acceptance criteria | Versioned experiment contract | CPU |
| 1. Data anatomy | Public versus private state, task groups, leakage, trainer schema | Inspect all released rows and one task deeply | Dataset report | CPU |
| 2. One rollout | Agent loop, messages, tools, observations, termination | Replay one task manually and diagram its state transitions | Annotated trajectory | CPU/API |
| 3. Environment models | Mock user, mock tool, hidden world state, endpoint contracts | Test each endpoint independently | Endpoint qualification report | API |
| 4. Reward | Rubrics, binary judge, false positives/negatives, reward hacking | Score hand-built good/bad trajectories | Judge calibration set | API |
| 5. Baseline evaluation | Frozen evaluation, greedy decoding, sampling, confidence intervals | Evaluate untouched Qwen3-8B | Baseline trajectories and metrics | GPU/API |
| 6. GRPO foundations | Policy, rollout group, log-probability, relative advantage, clipping | Calculate one toy GRPO update by hand and in code | GRPO worksheet | CPU |
| 7. Trainer mapping | How Hydra config reaches `verl`, FSDP, SGLang, async rollout | Trace every important launcher argument | Configuration map | CPU |
| 8. GPU system | Memory consumers, tensor parallelism, FSDP, concurrency | Build and preflight the Linux/CUDA environment | Passing GPU doctor and manifest | 8-GPU node |
| 9. Infrastructure smoke run | Failure isolation and reduced recipes | Train 256 rows with reduced rollouts/context | Merged smoke checkpoint | GPU/API |
| 10. Full reproduction | Full-parameter GRPO operations and monitoring | Run the frozen public recipe | Checkpoints, logs, trajectories | 8×H100/H200 |
| 11. Post-training evaluation | Fair comparison and uncertainty | Re-evaluate on identical validation membership | Baseline/candidate comparison | GPU/API |
| 12. Failure analysis | Reward hacking, environment drift, judge disagreement | Audit successes and failures manually | Error taxonomy | CPU/API |
| 13. Reproduction report | Claims, limitations, cost, provenance | Publish an end-to-end tutorial and results | Reproduction report | CPU |
| 14. Distillation extension | SFT trajectories, DAgger, GRPO, Kimi teacher signals | Design the next controlled experiment | Kimi/GDPval proposal | Later |

## Current progress

- [x] Module 0 tutorial and experiment contract
- [x] Module 1 tutorial and reproducible data-inspection lab
- [ ] Module 2: trace and replay one rollout
- [ ] Module 3: qualify environment and judge endpoints
- [ ] Module 4: calibrate the reward judge
- [ ] Module 5: run the frozen base-model evaluation
- [ ] Module 6+: training theory, systems, execution, and analysis

Start with [`00_experiment_contract.md`](00_experiment_contract.md), then continue
to [`01_data_anatomy.md`](01_data_anatomy.md).

## Rules for a trustworthy run

- Never train on validation task groups.
- Never change the environment model, judge, prompt, or decoding configuration
  between baseline and candidate evaluation.
- Never call an adapted low-resource recipe a reproduction of the full recipe.
- Never summarize only the mean reward; retain and inspect trajectories.
- Never treat the LLM judge as ground truth without calibration.
- Record code commit, dataset revision and hashes, model revision, endpoints,
  packages, command line, GPU inventory, and random seeds.

## What “done” means

A successful course participant can:

- explain every field in a released data row and who is allowed to see it;
- trace a task from Parquet record through the multi-turn environment to reward;
- explain GRPO without relying on “it is like PPO”;
- estimate the main memory and cost drivers;
- run baseline, smoke training, full training, merge, and post-evaluation;
- detect train/validation leakage and reward-model failure;
- publish a result with enough provenance for another person to rerun it.
