#!/usr/bin/env bash
set -euo pipefail

# 4-node 8xH100 topology: two nodes train (16 GPUs, TP4*PP2*CP2 = one model
# replica, DP=1), two nodes run rollout (16 GPUs, two 8-GPU sglang engines).
# The per-GPU training config equals the proven 6-node default (base script:
# ACTOR 4x8 with the same TP4/PP2/CP2) — only DP drops from 2 to 1, so one
# optimizer step accumulates more gradients but training semantics are
# unchanged. Dynamic-batching bin cap = MAX_TOKENS_PER_GPU*CP = 25600*2 =
# 51200 >= the 49152 context window, and PP2 splits the ~324GB CPU-offloaded
# optimizer state across the two training hosts (~half each; ensure >= ~200GB
# free per host). Prefer this over the 2-node layout for real training: there
# CP=1 leaves the bin cap below the context window and one host carries the
# whole optimizer offload (the analogous webagent 2-node run OOMed).
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"

export NUM_NODES="${NUM_NODES:-4}"
export NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-8}"
export ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-2}"
export ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE:-8}"
export ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-16}"

export TP_SIZE="${TP_SIZE:-4}"
export PP_SIZE="${PP_SIZE:-2}"
export CP_SIZE="${CP_SIZE:-2}"
export EP_SIZE="${EP_SIZE:-1}"
export ETP_SIZE="${ETP_SIZE:-1}"
export ROLLOUT_NUM_GPUS_PER_ENGINE="${ROLLOUT_NUM_GPUS_PER_ENGINE:-8}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-25600}"

export BRO_MAX_CONTEXT_TOKENS="${BRO_MAX_CONTEXT_TOKENS:-49152}"
export BRO_ROLLOUT_MAX_TURNS="${BRO_ROLLOUT_MAX_TURNS:-40}"
export TB21_MODEL_MAX_INPUT_TOKENS="${TB21_MODEL_MAX_INPUT_TOKENS:-39936}"
export TB21_MODEL_MAX_OUTPUT_TOKENS="${TB21_MODEL_MAX_OUTPUT_TOKENS:-8192}"
export TB21_PROACTIVE_SUMMARIZATION_THRESHOLD="${TB21_PROACTIVE_SUMMARIZATION_THRESHOLD:-4096}"
export BRO_CHAT_TEMPLATE_ENABLE_THINKING="${BRO_CHAT_TEMPLATE_ENABLE_THINKING:-0}"

export MODEL_TAG="${MODEL_TAG:-qwen3_5_27b_tb21_train_4node_8xh100}"
export BRO_EXPERIMENT_NAME="${BRO_EXPERIMENT_NAME:-tb21_train_4node_8xh100_$(date +%Y%m%d_%H%M%S)}"

LOG_FILE="${TB21_TRAIN_LOG_FILE:-}"
PID_FILE="${TB21_TRAIN_PID_FILE:-}"

SLIME_DIR="${SLIME_DIR:-$(cd -- "${SCRIPT_DIR}/../../.." && pwd)}"
BRO_EXPERIMENT_DIR="${BRO_EXPERIMENT_DIR:-${SLIME_DIR}/outputs/${BRO_EXPERIMENT_NAME}}"
mkdir -p "${BRO_EXPERIMENT_DIR}/logs"
LOG_FILE="${LOG_FILE:-${BRO_EXPERIMENT_DIR}/logs/${MODEL_TAG}.log}"
PID_FILE="${PID_FILE:-${BRO_EXPERIMENT_DIR}/logs/${MODEL_TAG}.pid}"
export SLIME_DIR
export BRO_EXPERIMENT_DIR

nohup bash "${SCRIPT_DIR}/run_train_async_tb21_qwen3_5_27b.sh" > "${LOG_FILE}" 2>&1 &
pid="$!"
echo "${pid}" > "${PID_FILE}"

echo "BroRL TB2.1 qwen3.5-27B train 4node 8xH100 submitted in background."
echo "experiment_name=${BRO_EXPERIMENT_NAME}"
echo "experiment_dir=${BRO_EXPERIMENT_DIR}"
echo "pid=${pid}"
echo "log=${LOG_FILE}"
echo "pid_file=${PID_FILE}"
echo "ray_submission_id=${RAY_JOB_SUBMISSION_ID:-auto-generated-by-train-script}"
