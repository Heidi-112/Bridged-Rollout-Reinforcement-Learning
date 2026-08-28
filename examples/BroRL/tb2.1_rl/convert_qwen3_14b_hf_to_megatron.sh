#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
SLIME_DIR="${SLIME_DIR:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}"
: "${MEGATRON_LM_PATH:?set MEGATRON_LM_PATH to the Megatron-LM checkout}"
: "${HF_CHECKPOINT:?set HF_CHECKPOINT to the Qwen3-14B Hugging Face checkpoint}"
SAVE_DIR="${SAVE_DIR:-${SLIME_DIR}/weights/qwen3-14b-megatron}"
MODEL_ARGS_SCRIPT="${MODEL_ARGS_SCRIPT:-${SLIME_DIR}/scripts/models/qwen3-14B.sh}"
VALIDATOR="${SLIME_DIR}/examples/BroRL/tb2.1_rl/validate_qwen3_14b_assets.py"

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29577}"
MIN_FREE_BYTES="${MIN_FREE_BYTES:-85899345920}"
ALLOW_BUSY_GPUS="${ALLOW_BUSY_GPUS:-0}"
WRITE_SHA256_MANIFEST="${WRITE_SHA256_MANIFEST:-1}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"

log() {
  echo "[$(date +'%F %T')] $*"
}

require_path() {
  local path="$1"
  local label="$2"
  if [[ ! -e "${path}" ]]; then
    echo "[ERROR] ${label} not found: ${path}" >&2
    exit 2
  fi
}

require_path "${SLIME_DIR}" "SLIME_DIR"
require_path "${MEGATRON_LM_PATH}" "MEGATRON_LM_PATH"
require_path "${HF_CHECKPOINT}" "HF_CHECKPOINT"
require_path "${MODEL_ARGS_SCRIPT}" "MODEL_ARGS_SCRIPT"
require_path "${VALIDATOR}" "Qwen3-14B validator"

if [[ "$(basename -- "${MODEL_ARGS_SCRIPT}")" != "qwen3-14B.sh" ]]; then
  echo "[ERROR] MODEL_ARGS_SCRIPT must be qwen3-14B.sh, got: ${MODEL_ARGS_SCRIPT}" >&2
  exit 2
fi

python3 "${VALIDATOR}" \
  --hf-checkpoint "${HF_CHECKPOINT}" \
  --model-args-script "${MODEL_ARGS_SCRIPT}"

save_parent="$(dirname -- "${SAVE_DIR}")"
mkdir -p "${save_parent}"
available_bytes="$(df -PB1 "${save_parent}" | awk 'NR == 2 {print $4}')"
if [[ ! "${available_bytes}" =~ ^[0-9]+$ ]] || (( available_bytes < MIN_FREE_BYTES )); then
  echo "[ERROR] insufficient free space for conversion: available=${available_bytes:-unknown}, required=${MIN_FREE_BYTES}" >&2
  exit 2
fi

if [[ -f "${SAVE_DIR}/latest_checkpointed_iteration.txt" && -d "${SAVE_DIR}/release" ]]; then
  echo "[ERROR] complete SAVE_DIR already exists; refusing to overwrite: ${SAVE_DIR}" >&2
  echo "        Use the existing checkpoint or choose a new SAVE_DIR." >&2
  exit 2
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  busy_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  if [[ -n "${busy_pids}" && "${ALLOW_BUSY_GPUS}" != "1" ]]; then
    echo "[ERROR] GPU compute processes are running; stop training before conversion." >&2
    echo "${busy_pids}" >&2
    echo "Set ALLOW_BUSY_GPUS=1 only after confirming the listed processes are harmless." >&2
    exit 2
  fi
fi

if ! command -v "${TORCHRUN_BIN}" >/dev/null 2>&1; then
  echo "[ERROR] torchrun executable not found: ${TORCHRUN_BIN}" >&2
  exit 2
fi

if [[ -e "${SAVE_DIR}" ]]; then
  partial_backup="${SAVE_DIR}.partial.$(date +%Y%m%d_%H%M%S)"
  log "Moving incomplete SAVE_DIR to ${partial_backup}"
  mv -- "${SAVE_DIR}" "${partial_backup}"
fi

cd "${SLIME_DIR}"
# shellcheck disable=SC1090
source "${MODEL_ARGS_SCRIPT}"

export PYTHONPATH="${SLIME_DIR}:${MEGATRON_LM_PATH}:${PYTHONPATH:-}"
export MASTER_ADDR
export MASTER_PORT
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

log "Starting Qwen3-14B HF -> Megatron torch_dist conversion"
log "HF_CHECKPOINT=${HF_CHECKPOINT}"
log "SAVE_DIR=${SAVE_DIR}"
log "NPROC_PER_NODE=${NPROC_PER_NODE}"

"${TORCHRUN_BIN}" \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "${HF_CHECKPOINT}" \
  --save "${SAVE_DIR}" \
  ${EXTRA_CONVERT_ARGS:-}

python3 "${VALIDATOR}" \
  --hf-checkpoint "${HF_CHECKPOINT}" \
  --model-args-script "${MODEL_ARGS_SCRIPT}" \
  --ref-load "${SAVE_DIR}"

find "${SAVE_DIR}/release" -type f -printf '%P\t%s\n' | LC_ALL=C sort > "${SAVE_DIR}/conversion_file_manifest.tsv"
if [[ "${WRITE_SHA256_MANIFEST}" == "1" ]]; then
  find "${SAVE_DIR}/release" -type f -print0 \
    | LC_ALL=C sort -z \
    | xargs -0 sha256sum > "${SAVE_DIR}/conversion_sha256.txt"
fi

log "Conversion finished and validated."
log "REF_LOAD=${SAVE_DIR}"
