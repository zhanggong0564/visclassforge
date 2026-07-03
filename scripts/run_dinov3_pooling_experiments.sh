#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BIN="/home/zhanggong/miniconda3/bin/conda"
ENV_NAME="mmAiVision"
LOG_DIR="${REPO_ROOT}/work_dirs/_job_logs"

mkdir -p "${LOG_DIR}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

run_train() {
  local name="$1"
  local config="$2"
  local log_file="${LOG_DIR}/${name}_$(date +%Y%m%d_%H%M%S).log"

  echo "[$(date '+%F %T')] START ${name}: ${config}" | tee -a "${log_file}"
  "${CONDA_BIN}" run -n "${ENV_NAME}" \
    python tools/train.py "${config}" --amp 2>&1 | tee -a "${log_file}"
  local status="${PIPESTATUS[0]}"
  echo "[$(date '+%F %T')] END ${name}: status=${status}" | tee -a "${log_file}"
  return "${status}"
}

run_train dinov3_patchmean configs/triplet_alldata_dinov3_patchmean_config.py
run_train dinov3_fusion configs/triplet_alldata_dinov3_fusion_config.py
