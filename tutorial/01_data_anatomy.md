# Module 1 — Understand the task and environment data

## Question

What is one AgenticQwen training example, what does the student see, what remains
private to the simulator, and how does it become a `verl` training record?

## First correction: this is not a response dataset

A conventional SFT record often looks like:

```text
instruction -> desired assistant response
```

The public AgenticQwen record instead looks like:

```text
visible task + private environment specification + success rubric
```

There may be prior messages in the release, but the public RL converter uses
only the system and initial user messages as the student prompt. It does not
train Qwen to imitate a stored teacher response. Fresh responses and tool calls
are sampled from the current policy during each rollout.

## Raw released schema

The public Parquet contains 37,401 rows. These are the important fields:

| Field | Meaning | Visible to student? | Consumer |
|---|---|---:|---|
| `id` | Released task-family identifier | Indirectly no | Split/group logic |
| `system` | Policy, behavior requirements, and tool schemas | Yes | Student policy |
| `user` | Initial user request | Yes | Student policy |
| `task_background` | Private user facts and context | No | Mock user |
| `rubrics` | Conditions for successful completion | No | Reward judge |
| `test_policy` | What policy behavior the case tests | No | Mock user/environment |
| `user_escape_strategy` | How the simulated user may react or push back | No | Mock user |
| `messages_json` | Released message/trajectory material | Not used as the RL target | Audit/source data |
| `tool_return_expected_json` | Hidden world state and expected tool behavior | No | Mock tool |

The public release reuses one `id` for roughly 4–12 related variants. In our
verified snapshot there are 4,782 released IDs across 37,401 rows. Splitting
rows independently would put related variants in both train and validation.

## Visible state versus hidden state

For one rollout:

```mermaid
flowchart TB
    subgraph Visible["Student-visible"]
      S["System policy + tool schemas"]
      U["Initial user request"]
      H["Conversation and tool observations so far"]
    end
    subgraph Hidden["Environment-only"]
      B["Task background"]
      TP["Test policy"]
      ES["User escape strategy"]
      W["Expected tool/world state"]
      RB["Completion rubric"]
    end
    S --> P["Qwen policy"]
    U --> P
    H --> P
    P --> C["Tool call / question / final answer"]
    B --> E["Mock user/tool"]
    TP --> E
    ES --> E
    W --> E
    C --> E
    E --> H
    C --> J["Judge"]
    RB --> J
```

If hidden fields accidentally enter the prompt, the model can solve the task by
reading the answer key rather than interacting with the environment. That is
data leakage even when train and validation files are separate.

## Why related IDs stay together

Let \(g(x)\) be the released ID of row \(x\). We require:

$$
\{g(x):x\in D_{\text{train}}\}
\cap
\{g(x):x\in D_{\text{val}}\}
=\varnothing.
$$

Our converter:

1. validates required text and `<policy>`/`<tools>` tags;
2. groups rows by released `id`;
3. hashes `seed + NUL + released_id`;
4. sorts groups by that hash;
5. assigns whole groups to validation until at least the requested row count;
6. creates a unique variant ID from the row-content fingerprint.

The result is 36,898 training rows in 4,717 groups and 503 validation rows in
65 groups, with zero overlapping released IDs.

Read `convert_release_row`, `example_fingerprint`, `stable_key`, and
`split_examples` in
[`repro/scripts/prepare_released_data.py`](../repro/scripts/prepare_released_data.py).

## How a raw row becomes a trainer row

The first conversion creates this conceptual object:

```python
{
    "id": unique_variant_id,
    "prompt": [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ],
    "task_background": task_background,
    "rubrics": rubrics,
    "test_policy": test_policy,
    "user_escape_strategy": user_escape_strategy,
    "tool_return_expected": hidden_world_state,
}
```

The upstream `make_map_fn` in
[`RL/my_script/data_process/virtual_tool_use_convert_parquet.py`](../RL/my_script/data_process/virtual_tool_use_convert_parquet.py)
then:

- extracts `<policy>...</policy>` from the system message;
- extracts `<tools>...</tools>`;
- keeps `prompt` as the student-visible messages;
- moves private fields under `extra_info.tools_kwargs.mock_tool.create_kwargs`;
- places the rubric and question in `extra_info` for reward computation;
- labels the record `my_tool_agent_with_user` so `verl` selects the custom
  multi-turn loop.

The distinction is architectural:

```text
prompt
└── input to student tokenizer/model

extra_info
├── inputs used to construct the environment
├── hidden state for mock tools/users
└── rubric/question used by reward computation
```

## Why `tool_return_expected` becomes a string

Different tasks use different tool schemas. The nested `input` and output
objects therefore have incompatible Arrow structures. A Parquet column must
have one consistent type. The upstream
`normalize_examples_before_arrow` serializes this heterogeneous object to JSON
text so Arrow sees one stable `string` type. The mock tool parses and uses that
JSON later.

This is a serialization decision, not a modeling decision. The semantics remain
structured even though the storage type is text.

## Lab

From the repository root:

```powershell
.\.venv-repro\Scripts\python.exe tutorial\labs\inspect_agenticqwen_data.py `
  --data-dir repro\artifacts\data\trainer `
  --manifest repro\artifacts\data\data_manifest.json `
  --output tutorial\generated\data_report.md
```

Linux:

```bash
python tutorial/labs/inspect_agenticqwen_data.py \
  --data-dir repro/artifacts/data/trainer \
  --manifest repro/artifacts/data/data_manifest.json \
  --output tutorial/generated/data_report.md
```

Then read the generated
[`generated/data_report.md`](generated/data_report.md) and complete
[`exercises/01_data_questions.md`](exercises/01_data_questions.md).

For an additional task sample:

```bash
python tutorial/labs/inspect_agenticqwen_data.py \
  --data-dir repro/artifacts/data/trainer \
  --manifest repro/artifacts/data/data_manifest.json \
  --sample-index 10
```

## Code-reading checklist

Read these in order:

1. `convert_release_row` — raw schema validation and visible prompt assembly.
2. `example_fingerprint` — stable unique identity for task variants.
3. `split_examples` — group-safe deterministic splitting.
4. `write_trainer_parquet` — reuse of upstream mapping logic.
5. upstream `make_map_fn` — final `verl` schema construction.
6. `MockSandboxFusionTool.create` — private fields entering the environment.
7. `compute_score_virtual_tool_completion` — rubric entering reward evaluation.

Do not try to understand the entire `verl` trainer yet. At this stage, follow
one record and its information boundaries.

## Artifact

- a generated data report;
- completed Module 1 exercises;
- a hand-drawn or digital diagram marking each field as student-visible,
  environment-private, or judge-only.

## Exit gate

You are ready for Module 2 when you can:

- explain why these rows are not SFT target pairs;
- identify the exact two messages initially shown to Qwen;
- explain why `task_background` and `tool_return_expected` must remain hidden;
- explain group leakage and reproduce the zero-overlap check;
- trace every raw field into either `prompt` or `extra_info`;
- explain why a nested object is serialized as a string in Parquet.
