#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_BIN="/home/zhanggong/miniconda3/bin/conda"
cd "$REPO_DIR" || exit 1
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p work_dirs/_job_logs
JOB_LOG="${1:-work_dirs/_job_logs/run_control_experiments_$(date +%Y%m%d_%H%M%S).log}"

run_exp() {
  local name="$1"
  local config="$2"

  echo "[$(date '+%F %T')] START ${name}: ${config}"
  "$CONDA_BIN" run -n mmAiVision python tools/train.py "$config"
  local status=$?
  echo "[$(date '+%F %T')] END ${name}: status=${status}"
  return "$status"
}

{
  echo "[$(date '+%F %T')] QUEUE START"
  run_exp shortlr configs/triplet_alldata_shortlr_config.py
  shortlr_status=$?
  run_exp dynmargin configs/triplet_alldata_dynmargin_config.py
  dynmargin_status=$?
  echo "[$(date '+%F %T')] QUEUE END shortlr=${shortlr_status} dynmargin=${dynmargin_status}"
  if [[ "$shortlr_status" -ne 0 ]]; then
    exit "$shortlr_status"
  fi
  exit "$dynmargin_status"
} >> "$JOB_LOG" 2>&1
