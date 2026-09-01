#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
SLIME_DIR="${SLIME_DIR:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}"
SLIME_TRAIN_ASYNC_PATH="${SLIME_TRAIN_ASYNC_PATH:-${SLIME_DIR}/train_async.py}"
: "${MEGATRON_LM_PATH:?set MEGATRON_LM_PATH to the Megatron-LM checkout}"
MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-${SLIME_DIR}/scripts/models/qwen3.5-27B.sh}"
BRO_EXPERIMENT_NAME="${BRO_EXPERIMENT_NAME:-tb21_train_$(date +%Y%m%d_%H%M%S)}"
BRO_EXPERIMENT_DIR="${BRO_EXPERIMENT_DIR:-${SLIME_DIR}/outputs/${BRO_EXPERIMENT_NAME}}"
mkdir -p "${BRO_EXPERIMENT_DIR}/logs" "${BRO_EXPERIMENT_DIR}/dump" "${BRO_EXPERIMENT_DIR}/tensorboard" "${BRO_EXPERIMENT_DIR}/checkpoints"
: "${HF_CHECKPOINT:?set HF_CHECKPOINT to the Hugging Face model checkpoint}"
: "${REF_LOAD:?set REF_LOAD to the Megatron reference checkpoint}"
: "${BRO_ROLL_ADDRS:?set BRO_ROLL_ADDRS to the ROLL server URL}"
export HF_CHECKPOINT REF_LOAD BRO_ROLL_ADDRS

log() { echo "[$(date +'%F %T')] $*"; }
require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "[ERROR] missing env: ${name}" >&2
    exit 2
  fi
}

require_env BRO_ROLL_ADDRS

if [[ ! -f "${MODEL_ARGS_SCRIPT}" ]]; then
  echo "[ERROR] MODEL_ARGS_SCRIPT not found: ${MODEL_ARGS_SCRIPT}" >&2
  exit 2
fi
if [[ ! -f "${SLIME_TRAIN_ASYNC_PATH}" ]]; then
  echo "[ERROR] train_async.py not found: ${SLIME_TRAIN_ASYNC_PATH}" >&2
  exit 2
fi
if [[ ! -d "${MEGATRON_LM_PATH}" ]]; then
  echo "[ERROR] MEGATRON_LM_PATH not found: ${MEGATRON_LM_PATH}" >&2
  exit 2
fi

export SLIME_DIR
export SLIME_TRAIN_ASYNC_PATH
export MEGATRON_LM_PATH
export BRO_EXPERIMENT_NAME
export BRO_EXPERIMENT_DIR
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export PYTHONPATH="${SLIME_DIR}:${MEGATRON_LM_PATH}:${PYTHONPATH:-}"

source "${MODEL_ARGS_SCRIPT}"
export SAVE_PATH="${SAVE_PATH:-${BRO_EXPERIMENT_DIR}/checkpoints}"

export NUM_NODES="${NUM_NODES:-6}"
export NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-8}"
export ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-4}"
export ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE:-8}"
export ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-16}"
export TP_SIZE="${TP_SIZE:-4}"
export PP_SIZE="${PP_SIZE:-2}"
export CP_SIZE="${CP_SIZE:-2}"
export EP_SIZE="${EP_SIZE:-1}"
export ETP_SIZE="${ETP_SIZE:-1}"
export ROLLOUT_NUM_GPUS_PER_ENGINE="${ROLLOUT_NUM_GPUS_PER_ENGINE:-8}"

export BRO_CONNECTIVITY_MODE="${BRO_CONNECTIVITY_MODE:-direct}"
if [[ -z "${BRO_ROLL_AGENT_ACCESS_MODE:-}" ]]; then
  if [[ "${BRO_CONNECTIVITY_MODE}" == "relay" ]]; then
    export BRO_ROLL_AGENT_ACCESS_MODE=relay_proxy
  else
    export BRO_ROLL_AGENT_ACCESS_MODE=direct_proxy
  fi
fi
export BRO_TUNNEL_B_FETCH_URL="${BRO_TUNNEL_B_FETCH_URL:-}"
export BRO_CALLBACK_RELAY_BASE_URL="${BRO_CALLBACK_RELAY_BASE_URL:-}"
export BRO_CALLBACK_RELAY_REGISTER_URL="${BRO_CALLBACK_RELAY_REGISTER_URL:-}"
export BRO_CALLBACK_RELAY_CLOSE_URL="${BRO_CALLBACK_RELAY_CLOSE_URL:-}"
if [[ -n "${BRO_CALLBACK_RELAY_BASE_URL}" ]]; then
  export BRO_CALLBACK_RELAY_REGISTER_URL="${BRO_CALLBACK_RELAY_REGISTER_URL:-${BRO_CALLBACK_RELAY_BASE_URL}/v1/session/register}"
  export BRO_CALLBACK_RELAY_CLOSE_URL="${BRO_CALLBACK_RELAY_CLOSE_URL:-${BRO_CALLBACK_RELAY_BASE_URL}/v1/session/close}"
fi
export BRO_ROLL_CONTROL_AUTH="${BRO_ROLL_CONTROL_AUTH:-}"
export BRO_MODEL="${BRO_MODEL:-${HF_CHECKPOINT}}"
export BRO_MAX_CONTEXT_TOKENS="${BRO_MAX_CONTEXT_TOKENS:-49152}"
export BRO_ROLLOUT_TIMEOUT_S="${BRO_ROLLOUT_TIMEOUT_S:-3600}"
export BRO_RELAY_MARGIN_S="${BRO_RELAY_MARGIN_S:-5}"
export BRO_MIN_REMOTE_TIMEOUT_S="${BRO_MIN_REMOTE_TIMEOUT_S:-10}"
export BRO_FETCH_TRANSPORT_TIMEOUT_S="${BRO_FETCH_TRANSPORT_TIMEOUT_S:-30}"
export BRO_TUNNEL_FETCH_MAX_RETRIES="${BRO_TUNNEL_FETCH_MAX_RETRIES:-3}"
export BRO_TUNNEL_FETCH_RETRY_BASE_S="${BRO_TUNNEL_FETCH_RETRY_BASE_S:-0.5}"
export BRO_TUNNEL_FETCH_RETRY_MAX_S="${BRO_TUNNEL_FETCH_RETRY_MAX_S:-5}"
export BRO_TUNNEL_FETCH_MAX_BODY_BYTES="${BRO_TUNNEL_FETCH_MAX_BODY_BYTES:-8388608}"
export BRO_ACTIVE_SESSION_TTL_S="${BRO_ACTIVE_SESSION_TTL_S:-4200}"
export BRO_CALLBACK_RELAY_TTL_S="${BRO_CALLBACK_RELAY_TTL_S:-4500}"
export BRO_CALLBACK_RELAY_COMPLETE_TTL_S="${BRO_CALLBACK_RELAY_COMPLETE_TTL_S:-1800}"
export BRO_SESSION_TTL_MARGIN_S="${BRO_SESSION_TTL_MARGIN_S:-300}"
export BRO_CALLBACK_RELAY_TTL_MARGIN_S="${BRO_CALLBACK_RELAY_TTL_MARGIN_S:-300}"
export BRO_CALLBACK_REGISTER_MAX_RETRIES="${BRO_CALLBACK_REGISTER_MAX_RETRIES:-3}"
export BRO_CALLBACK_REGISTER_RETRY_BASE_S="${BRO_CALLBACK_REGISTER_RETRY_BASE_S:-0.5}"
export BRO_CALLBACK_CLOSE_MAX_RETRIES="${BRO_CALLBACK_CLOSE_MAX_RETRIES:-3}"
export BRO_MAX_CONCURRENT_ROLLOUTS="${BRO_MAX_CONCURRENT_ROLLOUTS:-0}"
export BRO_CONCURRENCY_BACKEND="${BRO_CONCURRENCY_BACKEND:-none}"
export BRO_CONCURRENCY_FAIL_OPEN="${BRO_CONCURRENCY_FAIL_OPEN:-0}"
export BRO_EXPORT_STYLE="${BRO_EXPORT_STYLE:-per_turn}"
export BRO_DISCOUNT_FACTOR="${BRO_DISCOUNT_FACTOR:-1.0}"
export BRO_REWARD_POST_MODE="${BRO_REWARD_POST_MODE:-harbor_terminus2}"
export BRO_PROXY_PORT="${BRO_PROXY_PORT:-0}"
export BRO_ROLLOUT_MAX_TURNS="${BRO_ROLLOUT_MAX_TURNS:-40}"
export BRO_CHAT_TEMPLATE_ENABLE_THINKING="${BRO_CHAT_TEMPLATE_ENABLE_THINKING:-0}"
export BRO_TB_DYNAMIC_TIMEOUTS="${BRO_TB_DYNAMIC_TIMEOUTS:-1}"
export BRO_TB_AGENT_TIMEOUT_POLICY="${BRO_TB_AGENT_TIMEOUT_POLICY:-abort}"
export BRO_TB_AGENT_TIMEOUT_CAP_S="${BRO_TB_AGENT_TIMEOUT_CAP_S:-3600}"
export BRO_TB_DEFAULT_AGENT_TIMEOUT_S="${BRO_TB_DEFAULT_AGENT_TIMEOUT_S:-3600}"
export BRO_TB_DEFAULT_VERIFIER_TIMEOUT_S="${BRO_TB_DEFAULT_VERIFIER_TIMEOUT_S:-600}"
export BRO_TB_DEFAULT_BUILD_TIMEOUT_S="${BRO_TB_DEFAULT_BUILD_TIMEOUT_S:-600}"
export BRO_TB_TIMEOUT_OVERHEAD_S="${BRO_TB_TIMEOUT_OVERHEAD_S:-600}"
export BRO_TB_TIMEOUT_TOTAL_MAX_S="${BRO_TB_TIMEOUT_TOTAL_MAX_S:-0}"

export TB21_PROMPT_DATA="${TB21_PROMPT_DATA:-}"
export TB21_HARBOR_AGENT="${TB21_HARBOR_AGENT:-terminus-2}"
export TB21_HARBOR_MODEL="${TB21_HARBOR_MODEL:-openai/qwen3.5-27b}"
export TB21_HARBOR_ENVIRONMENT_TYPE="${TB21_HARBOR_ENVIRONMENT_TYPE:-docker}"
export TB21_MODEL_MAX_INPUT_TOKENS="${TB21_MODEL_MAX_INPUT_TOKENS:-39936}"
export TB21_MODEL_MAX_OUTPUT_TOKENS="${TB21_MODEL_MAX_OUTPUT_TOKENS:-8192}"
export TB21_PROACTIVE_SUMMARIZATION_THRESHOLD="${TB21_PROACTIVE_SUMMARIZATION_THRESHOLD:-4096}"

export TB2_DATASET="${TB2_DATASET:-terminal-bench-2.1}"
export TB2_HARBOR_AGENT="${TB21_HARBOR_AGENT}"
export TB2_HARBOR_MODEL="${TB21_HARBOR_MODEL}"
export TB2_HARBOR_ENVIRONMENT_TYPE="${TB21_HARBOR_ENVIRONMENT_TYPE}"
export TB2_HARBOR_OUTPUT_DIR="${TB2_HARBOR_OUTPUT_DIR:-${TB21_HARBOR_OUTPUT_DIR:-}}"
export TB2_MODEL_MAX_INPUT_TOKENS="${TB21_MODEL_MAX_INPUT_TOKENS}"
export TB2_MODEL_MAX_OUTPUT_TOKENS="${TB21_MODEL_MAX_OUTPUT_TOKENS}"
export TB2_PROACTIVE_SUMMARIZATION_THRESHOLD="${TB21_PROACTIVE_SUMMARIZATION_THRESHOLD}"

if [[ "${BRO_CONNECTIVITY_MODE}" == "relay" ]]; then
  require_env BRO_TUNNEL_B_FETCH_URL
fi
if [[ "${BRO_ROLL_AGENT_ACCESS_MODE}" == "relay_proxy" ]]; then
  require_env BRO_CALLBACK_RELAY_BASE_URL
  require_env BRO_CALLBACK_RELAY_REGISTER_URL
fi
require_env BRO_ROLL_ADDRS
require_env TB21_PROMPT_DATA
if [[ ! -f "${TB21_PROMPT_DATA}" ]]; then
  echo "[ERROR] prompt data not found: ${TB21_PROMPT_DATA}" >&2
  exit 2
fi

ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"
NUM_STEPS_PER_ROLLOUT="${NUM_STEPS_PER_ROLLOUT:-1}"
if (( ROLLOUT_BATCH_SIZE <= 0 || N_SAMPLES_PER_PROMPT <= 0 || NUM_STEPS_PER_ROLLOUT <= 0 )); then
  echo "[ERROR] ROLLOUT_BATCH_SIZE, N_SAMPLES_PER_PROMPT, and NUM_STEPS_PER_ROLLOUT must be positive" >&2
  exit 2
fi
if (( ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT % NUM_STEPS_PER_ROLLOUT != 0 )); then
  echo "[ERROR] rollout_batch_size * n_samples_per_prompt must be divisible by num_steps_per_rollout" >&2
  exit 2
fi
EXPECTED_GLOBAL_BATCH_SIZE="$(( ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT / NUM_STEPS_PER_ROLLOUT ))"
if [[ -n "${GLOBAL_BATCH_SIZE:-}" && "${GLOBAL_BATCH_SIZE}" != "${EXPECTED_GLOBAL_BATCH_SIZE}" ]]; then
  echo "[ERROR] GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE}, expected=${EXPECTED_GLOBAL_BATCH_SIZE}" >&2
  exit 2
fi
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-${EXPECTED_GLOBAL_BATCH_SIZE}}"

MODEL_TAG="${MODEL_TAG:-qwen3_5_27b_tb21_train}"
RAY_DASHBOARD_URL="${RAY_DASHBOARD_URL:-${RAY_JOB_ADDRESS:-http://127.0.0.1:8265}}"
SUBMISSION_ID="${RAY_JOB_SUBMISSION_ID:-brorl_tb21_train_${MODEL_TAG}_$(date +%Y%m%d_%H%M%S)}"
DUMP_DETAILS_DIR="${DUMP_DETAILS_DIR:-${BRO_EXPERIMENT_DIR}/dump/${MODEL_TAG}}"
TENSORBOARD_DIR="${TENSORBOARD_DIR:-${BRO_EXPERIMENT_DIR}/tensorboard/${MODEL_TAG}}"
export DUMP_DETAILS_DIR
export TENSORBOARD_DIR

CKPT_ARGS=(
  --hf-checkpoint "${HF_CHECKPOINT}"
  --ref-load "${REF_LOAD}"
  --load "${LOAD_PATH:-${SAVE_PATH}}"
  --save "${SAVE_PATH}"
  --save-interval "${SAVE_INTERVAL:-20}"
)

ROLLOUT_ARGS=(
  --custom-generate-function-path examples.BroRL.terminal_bench_generate.generate
  --custom-reward-post-process-path examples.BroRL.reward_post.grpo_normalize_by_group_index
  --custom-rollout-log-function-path examples.BroRL.rollout_logging.log_rollout
  --prompt-data "${TB21_PROMPT_DATA}"
  --input-key prompt
  --label-key label
  --metadata-key metadata
  --apply-chat-template
  --num-rollout "${NUM_ROLLOUT:-500}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
  --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
  --rollout-max-context-len "${BRO_MAX_CONTEXT_TOKENS}"
  --rollout-max-response-len "${TB21_MODEL_MAX_OUTPUT_TOKENS}"
  --rollout-temperature "${ROLLOUT_TEMPERATURE:-1.0}"
  --num-steps-per-rollout "${NUM_STEPS_PER_ROLLOUT}"
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --micro-batch-size "${MICRO_BATCH_SIZE:-1}"
  --balance-data
  --log-multi-turn
)
if [[ -n "${START_ROLLOUT_ID:-}" ]]; then
  if [[ ! "${START_ROLLOUT_ID}" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] START_ROLLOUT_ID must be a non-negative integer, got: ${START_ROLLOUT_ID}" >&2
    exit 2
  fi
  ROLLOUT_ARGS+=(--start-rollout-id "${START_ROLLOUT_ID}")
fi
if [[ "${ROLLOUT_SHUFFLE:-1}" == "1" ]]; then
  ROLLOUT_ARGS+=(--rollout-shuffle)
fi

KL_LOSS_COEF="${KL_LOSS_COEF:-0.00}"
USE_KL_LOSS="${USE_KL_LOSS:-0}"
GRPO_ARGS=(
  --advantage-estimator grpo
  --kl-loss-coef "${KL_LOSS_COEF}"
  --kl-loss-type low_var_kl
  --entropy-coef "${ENTROPY_COEF:-0.00}"
  --eps-clip "${EPS_CLIP:-0.2}"
  --eps-clip-high "${EPS_CLIP_HIGH:-0.28}"
)
if [[ "${USE_KL_LOSS}" == "1" ]]; then
  GRPO_ARGS+=(--use-kl-loss)
fi

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr "${LR:-3e-6}"
  --lr-decay-style constant
  --weight-decay "${WEIGHT_DECAY:-0.1}"
  --adam-beta1 0.9
  --adam-beta2 0.98
  --optimizer-cpu-offload
  --overlap-cpu-optimizer-d2h-h2d
  --use-precision-aware-optimizer
)

PERF_ARGS=(
  --tensor-model-parallel-size "${TP_SIZE}"
  --sequence-parallel
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
  --expert-model-parallel-size "${EP_SIZE}"
  --expert-tensor-parallel-size "${ETP_SIZE}"
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-25600}"
  --log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE:-1024}"
)

SGLANG_ARGS=(
  --router-policy consistent_hashing
  --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE}"
  --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.70}"
  --sglang-cuda-graph-bs 1 2 4 8 16 24 32 40 48 56 64
)

MISC_ARGS=(
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend "${ATTENTION_BACKEND:-flash}"
)

ASYNC_CLUSTER_ARGS=(
  --actor-num-nodes "${ACTOR_NUM_NODES}"
  --actor-num-gpus-per-node "${ACTOR_NUM_GPUS_PER_NODE}"
  --rollout-num-gpus "${ROLLOUT_NUM_GPUS}"
  --num-gpus-per-node "${NUM_GPUS_PER_NODE}"
)

DUMP_ARGS=(--dump-details "${DUMP_DETAILS_DIR}")

WANDB_ARGS=()
if [[ "${USE_WANDB:-0}" == "1" ]]; then
  WANDB_ARGS=(--use-wandb --wandb-project "${WANDB_PROJECT:-BroRL-TB2.1}" --wandb-group "${WANDB_GROUP:-qwen3.5-27b-async-3a3r}")
fi

TENSORBOARD_ARGS=()
if [[ "${USE_TENSORBOARD:-1}" == "1" ]]; then
  TENSORBOARD_ARGS=(
    --use-tensorboard
    --tb-project-name "${TB_PROJECT_NAME:-BroRL-TB2.1}"
    --tb-experiment-name "${TB_EXPERIMENT_NAME:-${MODEL_TAG}}"
  )
fi

build_runtime_env_json() {
  python3 - <<'PY'
import json
import os

keys = [
    "SLIME_DIR", "SLIME_TRAIN_ASYNC_PATH", "MEGATRON_LM_PATH", "BRO_EXPERIMENT_NAME",
    "BRO_EXPERIMENT_DIR", "PYTHONPATH",
    "PYTHONUNBUFFERED", "PYTHONFAULTHANDLER", "CUDA_DEVICE_MAX_CONNECTIONS",
    "NCCL_NVLS_ENABLE", "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "RAY_DEDUP_LOGS",
    "PYTORCH_CUDA_ALLOC_CONF", "HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE",
    "HF_ENDPOINT", "BRO_SGLANG_URL", "BRO_MODEL", "BRO_MAX_CONTEXT_TOKENS",
    "BRO_CONNECTIVITY_MODE", "BRO_ROLL_ADDRS", "BRO_ROLL_CONTROL_AUTH", "BRO_PROXY_HOST", "BRO_PROXY_PORT",
    "BRO_PROXY_ADVERTISE_HOST", "BRO_ROLL_AGENT_ACCESS_MODE", "BRO_ROLLOUT_TIMEOUT_S",
    "BRO_RELAY_MARGIN_S", "BRO_MIN_REMOTE_TIMEOUT_S", "BRO_FETCH_TRANSPORT_TIMEOUT_S",
    "BRO_TUNNEL_FETCH_MAX_RETRIES", "BRO_TUNNEL_FETCH_RETRY_BASE_S",
    "BRO_TUNNEL_FETCH_RETRY_MAX_S", "BRO_TUNNEL_FETCH_MAX_BODY_BYTES",
    "BRO_ACTIVE_SESSION_TTL_S", "BRO_EXPORT_STYLE", "BRO_DISCOUNT_FACTOR",
    "BRO_REWARD_POST_MODE", "BRO_TUNNEL_B_FETCH_URL", "BRO_TUNNEL_RELAY_AUTH",
    "BRO_CALLBACK_RELAY_BASE_URL", "BRO_CALLBACK_RELAY_REGISTER_URL",
    "BRO_CALLBACK_RELAY_CLOSE_URL", "BRO_CALLBACK_RELAY_AUTH",
    "BRO_CALLBACK_RELAY_TTL_S", "BRO_CALLBACK_RELAY_COMPLETE_TTL_S",
    "BRO_SESSION_TTL_MARGIN_S", "BRO_CALLBACK_RELAY_TTL_MARGIN_S",
    "BRO_CALLBACK_REGISTER_MAX_RETRIES", "BRO_CALLBACK_REGISTER_RETRY_BASE_S",
    "BRO_CALLBACK_CLOSE_MAX_RETRIES", "BRO_RELAY_LOOPBACK_OK", "BRO_TOOL_PARSER",
    "BRO_REASONING_PARSER", "BRO_CHAT_TEMPLATE_ENABLE_THINKING",
    "BRO_MAX_CONCURRENT_ROLLOUTS", "BRO_CONCURRENCY_BACKEND",
    "BRO_CONCURRENCY_FAIL_OPEN", "BRO_ROLLOUT_MAX_TURNS", "TB21_PROMPT_DATA",
    "BRO_TB_DYNAMIC_TIMEOUTS", "BRO_TB_AGENT_TIMEOUT_POLICY", "BRO_TB_AGENT_TIMEOUT_CAP_S",
    "BRO_TB_DEFAULT_AGENT_TIMEOUT_S", "BRO_TB_DEFAULT_VERIFIER_TIMEOUT_S",
    "BRO_TB_DEFAULT_BUILD_TIMEOUT_S", "BRO_TB_TIMEOUT_OVERHEAD_S",
    "BRO_TB_TIMEOUT_TOTAL_MAX_S",
    "TB21_HARBOR_AGENT", "TB21_HARBOR_MODEL", "TB21_HARBOR_ENVIRONMENT_TYPE",
    "TB21_HARBOR_OUTPUT_DIR", "TB21_MODEL_MAX_INPUT_TOKENS",
    "TB21_MODEL_MAX_OUTPUT_TOKENS", "TB21_PROACTIVE_SUMMARIZATION_THRESHOLD",
    "TB2_DATASET", "TB2_HARBOR_AGENT", "TB2_HARBOR_MODEL", "TB2_HARBOR_ENVIRONMENT_TYPE",
    "TB2_HARBOR_OUTPUT_DIR", "TB2_MODEL_MAX_INPUT_TOKENS", "TB2_MODEL_MAX_OUTPUT_TOKENS",
    "TB2_PROACTIVE_SUMMARIZATION_THRESHOLD", "DUMP_DETAILS_DIR", "TENSORBOARD_DIR",
    "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "no_proxy",
    "ALL_PROXY", "all_proxy",
]

env_vars = {"CUDA_DEVICE_MAX_CONNECTIONS": os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "1")}
for key in keys:
    value = os.environ.get(key)
    if value is not None:
        env_vars[key] = value
print(json.dumps({"env_vars": env_vars}, ensure_ascii=False))
PY
}

cd "${SLIME_DIR}"

if [[ "${START_RAY_HEAD:-0}" == "1" ]]; then
  ray start --head \
    --node-ip-address "${MASTER_ADDR:-127.0.0.1}" \
    --num-gpus "${RAY_HEAD_NUM_GPUS:-8}" \
    --disable-usage-stats \
    --dashboard-host=0.0.0.0 \
    --dashboard-port="${RAY_DASHBOARD_PORT:-8265}"
fi

RUNTIME_ENV_JSON="${RUNTIME_ENV_JSON:-$(build_runtime_env_json)}"

log "submit TB2.1 train_async ray job to ${RAY_DASHBOARD_URL}"
log "prompt_data=${TB21_PROMPT_DATA} num_rollout=${NUM_ROLLOUT:-500} start_rollout_id=${START_ROLLOUT_ID:-auto} batch=${ROLLOUT_BATCH_SIZE} n=${N_SAMPLES_PER_PROMPT} steps=${NUM_STEPS_PER_ROLLOUT} gbs=${GLOBAL_BATCH_SIZE}"
log "checkpoint_load=${LOAD_PATH:-${SAVE_PATH}} checkpoint_save=${SAVE_PATH}"
log "actor=${ACTOR_NUM_NODES}x${ACTOR_NUM_GPUS_PER_NODE} rollout_gpus=${ROLLOUT_NUM_GPUS} rollout_engine_gpus=${ROLLOUT_NUM_GPUS_PER_ENGINE}"
log "agent_timeout_policy=${BRO_TB_AGENT_TIMEOUT_POLICY}"

if [[ "${USE_RAY_JOB:-1}" == "1" ]]; then
  ray job submit --address="${RAY_DASHBOARD_URL}" \
    --submission-id "${SUBMISSION_ID}" \
    --no-wait \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -u "${SLIME_TRAIN_ASYNC_PATH}" \
    "${ASYNC_CLUSTER_ARGS[@]}" \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${GRPO_ARGS[@]}" \
    "${WANDB_ARGS[@]}" \
    "${TENSORBOARD_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${MISC_ARGS[@]}" \
    "${DUMP_ARGS[@]}" \
    ${EXTRA_SLIME_ARGS:-}

  log "submitted: ${SUBMISSION_ID}. Following live logs..."
  set +e
  ray job logs --address="${RAY_DASHBOARD_URL}" "${SUBMISSION_ID}" -f --log-style=record
  ray_status="$(ray job status --address="${RAY_DASHBOARD_URL}" "${SUBMISSION_ID}" --log-style=record 2>&1)"
  echo "${ray_status}"
  set -e

  if grep -Eiq "SUCCEEDED|succeeded" <<< "${ray_status}"; then
    exit 0
  fi
  echo "[ERROR] Ray job failed or did not finish successfully: ${SUBMISSION_ID}" >&2
  exit 1
else
  python3 -u "${SLIME_TRAIN_ASYNC_PATH}" \
    "${ASYNC_CLUSTER_ARGS[@]}" \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${GRPO_ARGS[@]}" \
    "${WANDB_ARGS[@]}" \
    "${TENSORBOARD_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${MISC_ARGS[@]}" \
    "${DUMP_ARGS[@]}" \
    ${EXTRA_SLIME_ARGS:-}
fi
