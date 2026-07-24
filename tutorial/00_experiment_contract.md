# Module 0 — Define the experiment before touching a GPU

## Question

What exactly are we trying to demonstrate, and what evidence would change our
mind?

This sounds administrative, but it is the foundation of the entire project.
Without a frozen question, it is easy to change data, prompts, judges, decoding,
or metrics until the result looks favorable.

## The experimental contract

### Research question

Starting from the untouched `Qwen/Qwen3-8B` checkpoint, does one epoch of the
public AgenticQwen full-parameter GRPO recipe improve completion on held-out
virtual tool-use tasks?

### Unit of evaluation

One task-environment variant. Several variants share a released task ID and
therefore share underlying policy/tool structure. All variants with the same
released ID must remain in the same split.

### Treatment

One epoch of full-parameter GRPO using:

- training batch size 64;
- 16 sampled rollouts per training prompt;
- up to 10,000 response tokens;
- up to 15 assistant turns and 15 user turns;
- learning rate `1e-6`;
- Qwen3-8B as the starting policy;
- the public mock-user/mock-tool environment and completion reward.

The executable source of truth is
[`RL/my_script/scripts/run_virtual_tool_repro_8b.sh`](../RL/my_script/scripts/run_virtual_tool_repro_8b.sh).

### Control

The untouched Qwen3-8B base checkpoint evaluated before training.

### Primary metric

Mean binary task-completion reward over the frozen validation split:

$$
\widehat{J}(\pi) = \frac{1}{N}\sum_{i=1}^{N} r_i,\qquad r_i\in\{0,1\}.
$$

In words: the fraction of validation tasks that the rubric judge labels
completed.

### Secondary diagnostics

- zero-reward rate;
- number of interaction turns;
- malformed tool calls;
- missing termination markers;
- API and environment failures;
- judge disagreement on a manually audited subset;
- token usage and wall-clock cost.

### Independent variable

Policy weights: untouched Qwen3-8B versus the GRPO-trained checkpoint.

### Controlled variables

The comparison is valid only if these remain fixed:

- validation membership and order-independent membership hash;
- system/user prompts and tool schema;
- mock-user model and version;
- mock-tool model and version;
- reward-judge model and version;
- endpoint behavior;
- greedy validation decoding;
- maximum context, turns, and tool-response lengths;
- reward function implementation.

### Acceptance criteria

The mechanical reproduction succeeds when:

1. both evaluations cover the same validation membership hash;
2. all trajectories and run manifests are retained;
3. the candidate mean reward exceeds the baseline mean reward;
4. a bootstrap confidence interval and raw task-level scores are reported;
5. a manual audit finds no dominant judge or environment artifact explaining
   the gain.

One training seed demonstrates that the machinery works. A strong comparative
claim should use at least three training seeds.

## What this experiment is not

This distinction prevents several common conceptual errors:

- It is **not supervised fine-tuning** on teacher answers.
- It is **not chain-of-thought distillation**.
- It is **not an exact reproduction** of the paper's unreleased 100K-example,
  multi-round flywheel.
- It is **not GDPval training or evaluation**.
- It is **not yet using Kimi as teacher, simulator, or judge**.

The public data provides task and environment specifications. During training,
the current student policy produces new trajectories on-policy. A judge converts
the result into reward, and GRPO updates the policy weights.

## Mental model: optimization versus measurement

Training tries to maximize expected reward:

$$
J(\theta)=
\mathbb{E}_{x\sim D_{\text{train}},
\tau\sim\pi_\theta,E}
\left[R(x,\tau)\right].
$$

- \(x\) is a task/environment record.
- \(\pi_\theta\) is Qwen3-8B with trainable parameters \(\theta\).
- \(E\) is the mock-user/mock-tool environment.
- \(\tau\) is the multi-turn trajectory.
- \(R\) is the rubric-based completion judge.

Evaluation estimates performance on a separate sample:

$$
\widehat{J}_{\text{val}}(\theta)=
\frac{1}{N}\sum_{x_i\in D_{\text{val}}}
R(x_i,\tau_i).
$$

If data groups leak, or the environment/judge changes between evaluations, then
the difference is no longer attributable only to the policy update.

## Code tour

| Concern | Source |
|---|---|
| Frozen non-secret hyperparameters | [`repro/configs/agenticqwen_8b.env.example`](../repro/configs/agenticqwen_8b.env.example) |
| Baseline/train/merge launcher | [`RL/my_script/scripts/run_virtual_tool_repro_8b.sh`](../RL/my_script/scripts/run_virtual_tool_repro_8b.sh) |
| Data revision and membership hashes | [`repro/manifests/agenticqwen_data_seed_20260723.json`](../repro/manifests/agenticqwen_data_seed_20260723.json) |
| Run provenance | [`repro/scripts/capture_run_manifest.py`](../repro/scripts/capture_run_manifest.py) |
| Evaluation summary and confidence interval | [`repro/scripts/summarize_eval.py`](../repro/scripts/summarize_eval.py) |

## Lab

Copy the experiment record in
[`LEARNING_LOG_TEMPLATE.md`](LEARNING_LOG_TEMPLATE.md) and answer:

1. What single variable do we want to change between baseline and candidate?
2. Name five variables that must remain fixed.
3. Why is “the loss went down” not the success metric?
4. What evidence could make an apparent reward improvement untrustworthy?
5. Which part of the system is stochastic during training but deterministic in
   the frozen evaluation?

## Artifact

A completed “Module 0” section in your learning log. This becomes the opening
section of the final reproduction report.

## Exit gate

Before Module 1, you should be able to explain the experiment in two minutes
without using the phrases “fine-tune it and see” or “the benchmark goes up.” You
should name the treatment, control, metric, held-out unit, and major threats to
validity precisely.
