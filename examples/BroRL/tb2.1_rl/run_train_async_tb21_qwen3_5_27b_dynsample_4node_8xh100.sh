#!/usr/bin/env bash
set -euo pipefail

# Dynamic-sampling GRPO wrapper (TB2.1 training, 4-node 8xH100, background).
# Same injections and concurrency-gate default as
# run_train_async_tb21_qwen3_5_27b_dynsample.sh. The exec target is a nohup
# background launcher that does NOT forward CLI args to the base script — all
# DS injections travel via exported env (EXTRA_SLIME_ARGS), which nohup
# preserves; CLI args are rejected here instead of being dropped silently.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"

if (( $# > 0 )); then
  echo "[ERROR] run_train_async_tb21_qwen3_5_27b_4node_8xh100.sh does not forward CLI args; use env overrides (got: $*)" >&2
  exit 2
fi

RB="${ROLLOUT_BATCH_SIZE:-8}"
N="${N_SAMPLES_PER_PROMPT:-8}"
if (( N <= 1 )); then
  echo "[ERROR] dynamic sampling requires n_samples_per_prompt > 1 (GRPO only), got ${N}" >&2
  exit 2
fi
for tok in ${EXTRA_SLIME_ARGS:-}; do
  case "${tok}" in
    --over-sampling-batch-size|--over-sampling-batch-size=*|\
    --dynamic-sampling-filter-path|--dynamic-sampling-filter-path=*|\
    --dynamic-sampling-max-candidate-groups|--dynamic-sampling-max-candidate-groups=*|\
    --rollout-all-samples-process-path|--rollout-all-samples-process-path=*)
      echo "[ERROR] dynamic sampling args already present (${tok}); use the env overrides of this wrapper instead" >&2
      exit 2
      ;;
  esac
done

OVER_SAMPLING_BATCH_SIZE="${OVER_SAMPLING_BATCH_SIZE:-$(( RB * 3 / 2 ))}"
if (( OVER_SAMPLING_BATCH_SIZE < RB )); then
  echo "[ERROR] OVER_SAMPLING_BATCH_SIZE=${OVER_SAMPLING_BATCH_SIZE} must be >= ROLLOUT_BATCH_SIZE=${RB}" >&2
  exit 2
fi

DYNAMIC_SAMPLING_CAP_IS_SET=0
if [[ -n "${DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS+x}" ]]; then
  if [[ ! "${DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS must be a positive integer when set" >&2
    exit 2
  fi
  if (( DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS < RB )); then
    echo "[ERROR] DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS=${DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS} must be >= ROLLOUT_BATCH_SIZE=${RB}" >&2
    exit 2
  fi
  DYNAMIC_SAMPLING_CAP_IS_SET=1
fi

export BRO_MAX_CONCURRENT_ROLLOUTS="${BRO_MAX_CONCURRENT_ROLLOUTS:-$(( RB * N ))}"

DS_SLIME_ARGS=(
  --over-sampling-batch-size "${OVER_SAMPLING_BATCH_SIZE}"
  --dynamic-sampling-filter-path "${DYNAMIC_SAMPLING_FILTER_PATH:-examples.BroRL.dynamic_sampling_filter.check_trajectory_reward_nonzero_std}"
  --rollout-all-samples-process-path examples.BroRL.rollout_logging.process_all_samples
)
if (( DYNAMIC_SAMPLING_CAP_IS_SET )); then
  DS_SLIME_ARGS+=(--dynamic-sampling-max-candidate-groups "${DYNAMIC_SAMPLING_MAX_CANDIDATE_GROUPS}")
fi
for arg in "${DS_SLIME_ARGS[@]}"; do
  if [[ "${arg}" == *[[:space:]]* || "${arg}" == *"*"* || "${arg}" == *"?"* || "${arg}" == *"["* ]]; then
    echo "[ERROR] dynamic sampling arguments cannot contain whitespace or glob characters: ${arg}" >&2
    exit 2
  fi
done
printf -v DS_SLIME_ARGS_STRING ' %q' "${DS_SLIME_ARGS[@]}"
export EXTRA_SLIME_ARGS="${EXTRA_SLIME_ARGS:-}${DS_SLIME_ARGS_STRING}"

exec bash "${SCRIPT_DIR}/run_train_async_tb21_qwen3_5_27b_4node_8xh100.sh"
