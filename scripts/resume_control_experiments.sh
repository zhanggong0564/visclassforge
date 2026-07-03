#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_BIN="/home/zhanggong/miniconda3/bin/conda"
cd "$REPO_DIR" || exit 1
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p work_dirs/_job_logs
JOB_LOG="${1:-work_dirs/_job_logs/resume_control_experiments_$(date +%Y%m%d_%H%M%S).log}"

ensure_last_checkpoint() {
  local work_dir="$1"
  local fallback="$2"

  if [[ -f "${work_dir}/last_checkpoint" ]]; then
    return 0
  fi
  if [[ -f "$fallback" ]]; then
    readlink -f "$fallback" > "${work_dir}/last_checkpoint"
    echo "[$(date '+%F %T')] Created ${work_dir}/last_checkpoint -> $(cat "${work_dir}/last_checkpoint")"
    return 0
  fi
  echo "[$(date '+%F %T')] ERROR missing last_checkpoint and fallback: ${work_dir}, ${fallback}"
  return 1
}

resume_exp() {
  local name="$1"
  local config="$2"

  echo "[$(date '+%F %T')] RESUME ${name}: ${config}"
  "$CONDA_BIN" run -n mmAiVision python tools/train.py "$config" --resume
  local status=$?
  echo "[$(date '+%F %T')] END ${name}: status=${status}"
  return "$status"
}

{
  echo "[$(date '+%F %T')] RESUME QUEUE START"

  resume_exp shortlr configs/triplet_alldata_shortlr_config.py
  shortlr_status=$?

  ensure_last_checkpoint \
    work_dirs/triplet_alldata_dynmargin \
    work_dirs/triplet_alldata_dynmargin/best_overall_epoch_2.pth
  dynmargin_checkpoint_status=$?

  if [[ "$dynmargin_checkpoint_status" -eq 0 ]]; then
    resume_exp dynmargin configs/triplet_alldata_dynmargin_config.py
    dynmargin_status=$?
  else
    dynmargin_status="$dynmargin_checkpoint_status"
  fi

  echo "[$(date '+%F %T')] RESUME QUEUE END shortlr=${shortlr_status} dynmargin=${dynmargin_status}"
  if [[ "$shortlr_status" -ne 0 ]]; then
    exit "$shortlr_status"
  fi
  exit "$dynmargin_status"
} >> "$JOB_LOG" 2>&1
