# Module 1 exercises — Data anatomy

Answer before opening the key.

1. Why is `messages_json` not automatically a supervised training target in the
   public reproduction?
2. Which exact fields form the initial student prompt?
3. What is the difference between `task_background` and
   `tool_return_expected_json`?
4. Why is row-level random splitting unsafe for this release?
5. How does the converter give related variants unique IDs without separating
   their split membership?
6. Where does the rubric live in the trainer record, and which component uses
   it?
7. Why is `tool_return_expected` serialized to JSON text before Parquet output?
8. Suppose validation reward improves but the post-training evaluation uses a
   different mock-tool model. What can you conclude?
9. Suppose a hidden expected tool result appears inside `prompt`. What kind of
   failure is this?
10. What evidence in the generated report demonstrates split isolation?

<details>
<summary>Answer key</summary>

1. The RL converter constructs the prompt from only the system and initial user
   messages. The current student samples new trajectories during rollout;
   `messages_json` is source/audit material, not selected as the desired answer.
2. `system` and `user`, represented as the two entries in `prompt`.
3. `task_background` supplies private user facts and behavior to the mock user.
   `tool_return_expected_json` supplies private world/tool state used to simulate
   tool results.
4. One released ID has several closely related variants. Independent row
   splitting would place variants of the same underlying task family in both
   train and validation.
5. It groups on the original released ID for splitting, fingerprints each
   variant's content, and appends a fingerprint prefix to create the trainer ID.
6. It is stored in `extra_info.rubrics` and consumed by the custom completion
   reward function and LLM judge.
7. Different tools create heterogeneous nested objects that cannot share one
   Arrow struct schema. JSON text preserves the structure while giving Parquet a
   consistent string column.
8. You cannot attribute the difference only to the trained policy; the
   environment changed and is a confounder.
9. Hidden-state leakage or answer-key leakage.
10. The report shows zero overlapping released group IDs, plus distinct
    train/validation membership hashes.

</details>
