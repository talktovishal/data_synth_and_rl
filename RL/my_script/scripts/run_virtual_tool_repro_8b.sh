#!/usr/bin/env bash
# Controlled public AgenticQwen reproduction for Qwen3-8B.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${RL_ROOT}/.." && pwd)"
cd "${RL_ROOT}"

REPRO_CONFIG="${REPRO_CONFIG:-${REPO_ROOT}/repro/configs/agenticqwen_8b.env}"
if [[ -f "${REPRO_CONFIG}" ]]; then
  # shellcheck disable=SC1090
  source "${REPRO_CONFIG}"
fi

REPRO_MODE="${REPRO_MODE:-eval}"
RUN_LABEL="${RUN_LABEL:-${REPRO_MODE}-seed-${EXPERIMENT_SEED:-20260723}}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-8B}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/repro/artifacts/data/trainer}"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/repro/artifacts/runs}"
RUN_DIR="${RUN_ROOT}/${RUN_LABEL}"

PROJECT_NAME="${PROJECT_NAME:-agenticqwen-public-repro}"
EXPERIMENT_SEED="${EXPERIMENT_SEED:-20260723}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-16}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-10000}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-16}"
LEARNING_RATE="${LEARNING_RATE:-1e-6}"
MAX_TURNS="${MAX_TURNS:-15}"
ROLLOUT_N="${ROLLOUT_N:-16}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
SAVE_FREQ="${SAVE_FREQ:-6}"
TEST_FREQ="${TEST_FREQ:-3}"
RESUME_MODE="${RESUME_MODE:-disable}"
REPRO_PYTHON="${REPRO_PYTHON:-python3}"
DRY_RUN="${DRY_RUN:-0}"

TRAIN_FILES="${TRAIN_FILES:-${DATA_ROOT}/train.parquet}"
VAL_FILES="${VAL_FILES:-${DATA_ROOT}/val.parquet}"
TOOL_CONFIG_PATH="${TOOL_CONFIG_PATH:-${RL_ROOT}/my_script/tool_config.yaml}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${RUN_DIR}/checkpoints}"
VALIDATION_DIR="${VALIDATION_DIR:-${RUN_DIR}/validation}"

if [[ "${MODEL_PATH,,}" == *"agenticqwen"* && "${ALLOW_TRAINED_START:-0}" != "1" ]]; then
  echo "Refusing MODEL_PATH=${MODEL_PATH}: baseline must start from Qwen/Qwen3-8B." >&2
  echo "Set ALLOW_TRAINED_START=1 only for post-training evaluation." >&2
  exit 2
fi

for required in "${TRAIN_FILES}" "${VAL_FILES}" "${TOOL_CONFIG_PATH}"; do
  if [[ ! -f "${required}" ]]; then
    echo "Missing required file: ${required}" >&2
    exit 2
  fi
done

if [[ "${REPRO_MODE}" == "merge" ]]; then
  latest_file="${CHECKPOINT_DIR}/latest_checkpointed_iteration.txt"
  if [[ ! -f "${latest_file}" ]]; then
    echo "No latest checkpoint marker: ${latest_file}" >&2
    exit 2
  fi
  latest_step="$(<"${latest_file}")"
  exec "${REPRO_PYTHON}" -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${CHECKPOINT_DIR}/global_step_${latest_step}/actor" \
    --target_dir "${CHECKPOINT_DIR}/merge"
fi

if [[ "${REPRO_MODE}" != "eval" && "${REPRO_MODE}" != "train" ]]; then
  echo "REPRO_MODE must be eval, train, or merge; got ${REPRO_MODE}" >&2
  exit 2
fi

mkdir -p "${RUN_DIR}" "${VALIDATION_DIR}" "${CHECKPOINT_DIR}"
COMMAND_FILE="${RUN_DIR}/command.txt"

command=(
  "${REPRO_PYTHON}" -m verl.trainer.main_ppo
  "algorithm.adv_estimator=grpo"
  "algorithm.use_kl_in_reward=False"
  "data.train_batch_size=${TRAIN_BATCH_SIZE}"
  "data.val_batch_size=${VAL_BATCH_SIZE}"
  "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
  "data.max_response_length=${MAX_RESPONSE_LENGTH}"
  "data.filter_overlong_prompts=True"
  "data.truncation=error"
  "data.return_raw_chat=True"
  "data.shuffle=True"
  "data.validation_shuffle=False"
  "data.seed=${EXPERIMENT_SEED}"
  "data.train_files=${TRAIN_FILES}"
  "data.val_files=${VAL_FILES}"
  "actor_rollout_ref.model.path=${MODEL_PATH}"
  "actor_rollout_ref.actor.optim.lr=${LEARNING_RATE}"
  "actor_rollout_ref.model.use_remove_padding=True"
  "actor_rollout_ref.model.enable_gradient_checkpointing=True"
  "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
  "actor_rollout_ref.actor.use_dynamic_bsz=True"
  "actor_rollout_ref.actor.use_kl_loss=True"
  "actor_rollout_ref.actor.kl_loss_coef=0.0"
  "actor_rollout_ref.actor.kl_loss_type=low_var_kl"
  "actor_rollout_ref.actor.entropy_coeff=0"
  "actor_rollout_ref.actor.clip_ratio_low=0.2"
  "actor_rollout_ref.actor.clip_ratio_high=0.28"
  "actor_rollout_ref.actor.clip_ratio_c=10.0"
  "actor_rollout_ref.actor.fsdp_config.param_offload=False"
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=${TENSOR_PARALLEL_SIZE}"
  "actor_rollout_ref.rollout.name=sglang"
  "actor_rollout_ref.rollout.mode=async"
  "actor_rollout_ref.rollout.multi_turn.format=my_custom_hermes"
  "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
  "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
  "actor_rollout_ref.rollout.val_kwargs.n=1"
  "actor_rollout_ref.rollout.val_kwargs.temperature=0"
  "actor_rollout_ref.rollout.val_kwargs.do_sample=False"
  "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16"
  "actor_rollout_ref.ref.fsdp_config.param_offload=True"
  "actor_rollout_ref.rollout.multi_turn.enable=True"
  "actor_rollout_ref.rollout.multi_turn.max_tool_response_length=4096"
  "actor_rollout_ref.rollout.multi_turn.max_user_turns=${MAX_TURNS}"
  "actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${MAX_TURNS}"
  "actor_rollout_ref.rollout.multi_turn.tool_config_path=${TOOL_CONFIG_PATH}"
  "trainer.critic_warmup=0"
  "trainer.logger=['console']"
  "trainer.project_name=${PROJECT_NAME}"
  "trainer.experiment_name=${RUN_LABEL}"
  "trainer.default_local_dir=${CHECKPOINT_DIR}"
  "trainer.validation_data_dir=${VALIDATION_DIR}"
  "trainer.n_gpus_per_node=${N_GPUS_PER_NODE}"
  "trainer.nnodes=1"
  "trainer.save_freq=${SAVE_FREQ}"
  "trainer.test_freq=${TEST_FREQ}"
  "trainer.total_epochs=${TOTAL_EPOCHS}"
  "trainer.resume_mode=${RESUME_MODE}"
  "reward_model.reward_manager=dapo"
  "custom_reward_function.path=my_script/reward_function.py"
  "custom_reward_function.name=compute_score_virtual_tool_completion"
)

if [[ "${REPRO_MODE}" == "eval" ]]; then
  command+=("trainer.val_before_train=True" "trainer.val_only=True")
else
  command+=("trainer.val_before_train=True" "trainer.val_only=False")
fi

printf '%q ' "${command[@]}" > "${COMMAND_FILE}"
printf '\n' >> "${COMMAND_FILE}"
cat "${COMMAND_FILE}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "Dry run only; command was not executed."
  exit 0
fi

"${REPRO_PYTHON}" "${REPO_ROOT}/repro/scripts/capture_run_manifest.py" \
  --output "${RUN_DIR}/run_manifest.json" \
  --stage "${REPRO_MODE}" \
  --model "${MODEL_PATH}" \
  --train-file "${TRAIN_FILES}" \
  --val-file "${VAL_FILES}" \
  --command-file "${COMMAND_FILE}"

ulimit -n 65535 || true
exec "${command[@]}"
