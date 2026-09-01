#!/usr/bin/env bash
set -euo pipefail

# TMax-1.5K Qwen3-14B dynamic-sampling GRPO launcher.
# The existing TB2.1 chain owns Ray submission and Megatron arguments; this
# wrapper makes all model, batch, topology, timeout, and sampling overrides
# explicit before entering that chain.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"

if (( $# > 0 )); then
  echo "[ERROR] this launcher accepts environment overrides only (got: $*)" >&2
  exit 2
fi

export SLIME_DIR="${SLIME_DIR:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}"
: "${HF_CHECKPOINT:?set HF_CHECKPOINT to the Qwen3-14B Hugging Face checkpoint}"
export HF_CHECKPOINT
export REF_LOAD="${REF_LOAD:-${SLIME_DIR}/weights/qwen3-14b-megatron}"
: "${MEGATRON_LM_PATH:?set MEGATRON_LM_PATH to the Megatron-LM checkout}"
export MEGATRON_LM_PATH
export MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-${SLIME_DIR}/scripts/models/qwen3-14B.sh}"
export BRO_MODEL="${BRO_MODEL:-${HF_CHECKPOINT}}"
export RAY_DASHBOARD_URL="${RAY_DASHBOARD_URL:-http://127.0.0.1:8265}"

reject_qwen35_path() {
  local name="$1"
  local value="$2"
  local lowered="${value,,}"
  if [[ "${lowered}" == *qwen3.5* || "${lowered}" == *qwen3_5* ]]; then
    echo "[ERROR] ${name} points to a Qwen3.5 asset: ${value}" >&2
    exit 2
  fi
}

reject_qwen35_path HF_CHECKPOINT "${HF_CHECKPOINT}"
reject_qwen35_path REF_LOAD "${REF_LOAD}"
reject_qwen35_path BRO_MODEL "${BRO_MODEL}"
if [[ -n "${LOAD_PATH:-}" ]]; then
  reject_qwen35_path LOAD_PATH "${LOAD_PATH}"
fi
if [[ -n "${SAVE_PATH:-}" ]]; then
  reject_qwen35_path SAVE_PATH "${SAVE_PATH}"
fi
if [[ -n "${BRO_EXPERIMENT_DIR:-}" ]]; then
  reject_qwen35_path BRO_EXPERIMENT_DIR "${BRO_EXPERIMENT_DIR}"
fi

if [[ -n "${START_ROLLOUT_ID:-}" ]]; then
  if [[ ! "${START_ROLLOUT_ID}" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] START_ROLLOUT_ID must be a non-negative integer, got: ${START_ROLLOUT_ID}" >&2
    exit 2
  fi
  if [[ -z "${LOAD_PATH:-}" ]]; then
    echo "[ERROR] START_ROLLOUT_ID requires LOAD_PATH to an existing training checkpoint" >&2
    exit 2
  fi
  latest_file="${LOAD_PATH}/latest_checkpointed_iteration.txt"
  if [[ ! -f "${latest_file}" ]]; then
    echo "[ERROR] resume checkpoint marker not found: ${latest_file}" >&2
    exit 2
  fi
  latest_iteration="$(tr -d '[:space:]' < "${latest_file}")"
  if [[ ! "${latest_iteration}" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] invalid checkpoint iteration in ${latest_file}: ${latest_iteration}" >&2
    exit 2
  fi
  expected_start="$(( latest_iteration + 1 ))"
  if (( START_ROLLOUT_ID != expected_start )); then
    echo "[ERROR] START_ROLLOUT_ID=${START_ROLLOUT_ID}, expected ${expected_start} from checkpoint iteration ${latest_iteration}" >&2
    exit 2
  fi
  if [[ -n "${SAVE_PATH:-}" && "${SAVE_PATH}" == "${LOAD_PATH}" ]]; then
    echo "[ERROR] resume SAVE_PATH must differ from LOAD_PATH; keep the previous checkpoint immutable" >&2
    exit 2
  fi
  dataset_state="${LOAD_PATH}/rollout/global_dataset_state_dict_${latest_iteration}.pt"
  if [[ ! -f "${dataset_state}" ]]; then
    echo "[ERROR] rollout dataset state not found for exact resume: ${dataset_state}" >&2
    exit 2
  fi
  echo "[INFO] resume validated: checkpoint_iteration=${latest_iteration} start_rollout_id=${START_ROLLOUT_ID}"
fi

if [[ "$(basename -- "${MODEL_ARGS_SCRIPT}")" != "qwen3-14B.sh" ]]; then
  echo "[ERROR] MODEL_ARGS_SCRIPT must be qwen3-14B.sh, got: ${MODEL_ARGS_SCRIPT}" >&2
  exit 2
fi

VALIDATOR="${SLIME_DIR}/examples/BroRL/tb2.1_rl/validate_qwen3_14b_assets.py"
if [[ ! -f "${VALIDATOR}" ]]; then
  echo "[ERROR] Qwen3-14B validator not found: ${VALIDATOR}" >&2
  exit 2
fi
python3 "${VALIDATOR}" \
  --hf-checkpoint "${HF_CHECKPOINT}" \
  --model-args-script "${MODEL_ARGS_SCRIPT}" \
  --ref-load "${REF_LOAD}"

: "${TB21_PROMPT_DATA:?set TB21_PROMPT_DATA to the prepared TMax prompt JSONL}"
export TB21_PROMPT_DATA
export TB2_DATASET="${TB2_DATASET:-tmax-harbor}"
export TB21_HARBOR_AGENT="${TB21_HARBOR_AGENT:-terminus-2}"
export TB21_HARBOR_MODEL="${TB21_HARBOR_MODEL:-openai/qwen3-14b}"
export TB21_HARBOR_ENVIRONMENT_TYPE="${TB21_HARBOR_ENVIRONMENT_TYPE:-docker}"

if [[ "${TB21_HARBOR_MODEL}" != "openai/qwen3-14b" ]]; then
  echo "[ERROR] TB21_HARBOR_MODEL must be openai/qwen3-14b, got: ${TB21_HARBOR_MODEL}" >&2
  exit 2
fi

: "${BRO_ROLL_ADDRS:?set BRO_ROLL_ADDRS to the ROLL server URL}"
export BRO_ROLL_ADDRS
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
export BRO_TUNNEL_RELAY_AUTH="${BRO_TUNNEL_RELAY_AUTH:-}"
export BRO_CALLBACK_RELAY_AUTH="${BRO_CALLBACK_RELAY_AUTH:-}"
export BRO_ROLL_CONTROL_AUTH="${BRO_ROLL_CONTROL_AUTH:-}"

export BRO_MAX_CONTEXT_TOKENS="${BRO_MAX_CONTEXT_TOKENS:-40960}"
export BRO_ROLLOUT_MAX_TURNS="${BRO_ROLLOUT_MAX_TURNS:-40}"
export TB21_MODEL_MAX_INPUT_TOKENS="${TB21_MODEL_MAX_INPUT_TOKENS:-31744}"
export TB21_MODEL_MAX_OUTPUT_TOKENS="${TB21_MODEL_MAX_OUTPUT_TOKENS:-8192}"
export TB21_PROACTIVE_SUMMARIZATION_THRESHOLD="${TB21_PROACTIVE_SUMMARIZATION_THRESHOLD:-4096}"
export BRO_CHAT_TEMPLATE_ENABLE_THINKING="${BRO_CHAT_TEMPLATE_ENABLE_THINKING:-0}"

for context_value in BRO_MAX_CONTEXT_TOKENS TB21_MODEL_MAX_INPUT_TOKENS TB21_MODEL_MAX_OUTPUT_TOKENS; do
  if [[ ! "${!context_value}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] ${context_value} must be a positive integer, got: ${!context_value}" >&2
    exit 2
  fi
done
if (( BRO_MAX_CONTEXT_TOKENS > 40960 )); then
  echo "[ERROR] Qwen3-14B context cannot exceed 40960, got: ${BRO_MAX_CONTEXT_TOKENS}" >&2
  exit 2
fi
if (( TB21_MODEL_MAX_INPUT_TOKENS + TB21_MODEL_MAX_OUTPUT_TOKENS > BRO_MAX_CONTEXT_TOKENS )); then
  echo "[ERROR] input + output tokens exceed BRO_MAX_CONTEXT_TOKENS" >&2
  exit 2
fi

export BRO_ROLLOUT_TIMEOUT_S="${BRO_ROLLOUT_TIMEOUT_S:-7200}"
export BRO_TB_DYNAMIC_TIMEOUTS="${BRO_TB_DYNAMIC_TIMEOUTS:-1}"
export BRO_TB_AGENT_TIMEOUT_POLICY="${BRO_TB_AGENT_TIMEOUT_POLICY:-zero_reward}"
export BRO_TB_AGENT_TIMEOUT_CAP_S="${BRO_TB_AGENT_TIMEOUT_CAP_S:-3600}"
export BRO_TB_DEFAULT_AGENT_TIMEOUT_S="${BRO_TB_DEFAULT_AGENT_TIMEOUT_S:-3600}"
export BRO_TB_DEFAULT_VERIFIER_TIMEOUT_S="${BRO_TB_DEFAULT_VERIFIER_TIMEOUT_S:-600}"
export BRO_TB_DEFAULT_BUILD_TIMEOUT_S="${BRO_TB_DEFAULT_BUILD_TIMEOUT_S:-600}"
export BRO_TB_TIMEOUT_OVERHEAD_S="${BRO_TB_TIMEOUT_OVERHEAD_S:-600}"
export BRO_TB_TIMEOUT_TOTAL_MAX_S="${BRO_TB_TIMEOUT_TOTAL_MAX_S:-0}"
export BRO_SESSION_TTL_MARGIN_S="${BRO_SESSION_TTL_MARGIN_S:-300}"
export BRO_CALLBACK_RELAY_TTL_MARGIN_S="${BRO_CALLBACK_RELAY_TTL_MARGIN_S:-300}"
export BRO_CALLBACK_RELAY_COMPLETE_TTL_S="${BRO_CALLBACK_RELAY_COMPLETE_TTL_S:-1800}"

export BRO_CONCURRENCY_BACKEND="${BRO_CONCURRENCY_BACKEND:-ray}"
export BRO_CONCURRENCY_FAIL_OPEN="${BRO_CONCURRENCY_FAIL_OPEN:-0}"
export BRO_MAX_CONCURRENT_ROLLOUTS="${BRO_MAX_CONCURRENT_ROLLOUTS:-32}"

export NUM_NODES="${NUM_NODES:-4}"
export NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-8}"
export ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-2}"
export ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE:-8}"
export ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-16}"
export TP_SIZE="${TP_SIZE:-4}"
export PP_SIZE="${PP_SIZE:-2}"
export CP_SIZE="${CP_SIZE:-2}"
export ROLLOUT_NUM_GPUS_PER_ENGINE="${ROLLOUT_NUM_GPUS_PER_ENGINE:-4}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-25600}"

export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-16}"
export N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"
export NUM_STEPS_PER_ROLLOUT="${NUM_STEPS_PER_ROLLOUT:-1}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-500}"
export OVER_SAMPLING_BATCH_SIZE="${OVER_SAMPLING_BATCH_SIZE:-24}"
export DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS="${DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS:-48}"
unset GLOBAL_BATCH_SIZE

export LR="${LR:-1e-6}"
export MODEL_TAG="${MODEL_TAG:-qwen3_14b_tmax_1p5k_dynsample_b16_cap48_4node_8xh100_gate32}"
export BRO_EXPERIMENT_NAME="${BRO_EXPERIMENT_NAME:-tmax_1p5k_qwen3_14b_dynsample_b16_cap48_gate32_$(date +%Y%m%d_%H%M%S)}"

exec bash "${SCRIPT_DIR}/run_train_async_tb21_qwen3_5_27b_dynsample_4node_8xh100.sh"
