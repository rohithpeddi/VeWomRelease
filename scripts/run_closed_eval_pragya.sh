#!/usr/bin/env bash
# =============================================================================
# Distribute closed-source perception evaluation (evaluation.run_tools) across
# the 8 GPUs of a single compute node (e.g. gpu-node on the cluster).
# =============================================================================
# Runs the full run_tools pipeline (perception phases 1-4; phase 5 paired pixel
# metrics is skipped — no --original-videos-root) for every closed generation
# combo present in ClosedVideoExtend:
#     settings : zero_shot, detection        (textual_anticipation not generated)
#     models   : wan2.7, pixverse
#     datasets : oops (~512/combo), captaincook (~66/combo)
#
# Load balancing: each large oops combo is split into OOPS_SHARDS shards and
# each small captaincook combo into CC_SHARDS; the resulting tasks are
# round-robined across NGPU GPUs. With the defaults (oops/8, cc/2) every GPU
# gets 4 oops shards + 1 cc shard == ~289 videos. Resumable: run_tools skips
# videos whose cache already exists, so re-running after a walltime kill is safe.
#
# Run ON the compute node (activates vewom_eval itself):
#     ssh <cluster_host> 'ssh gpu-node "cd ~/CODE/VideoWorldModelsOOD && \
#         setsid nohup bash scripts/run_closed_eval_pragya.sh > ~/closed_eval.log 2>&1 < /dev/null &"'
#
# Multi-node / partial-GPU example — detection only, on a second node's GPUs 2-7:
#     SETTINGS="detection" GPU_LIST="2 3 4 5 6 7" OOPS_SHARDS=6 CC_SHARDS=6 \
#         LOGDIR=~/closed_eval_logs_det bash scripts/run_closed_eval_pragya.sh
#
# Tunables via env: CFG, SETTINGS, GPU_LIST (physical ids) or NGPU, OOPS_SHARDS,
# CC_SHARDS, LOGDIR, OMP_NUM_THREADS.
# Per-task logs: $LOGDIR/<setting>_<model>_<dataset>_shard<i>of<n>.log
# =============================================================================
set -uo pipefail

CFG="${CFG:-configs/closed/closed_evaluation_pragya.yaml}"
SETTINGS="${SETTINGS:-zero_shot detection}"   # space-separated; e.g. SETTINGS="detection"
# GPU set: explicit physical ids via GPU_LIST (e.g. "2 3 4 5 6 7") override the
# default 0..NGPU-1 (leave GPUs for other processes on a shared node). NGPU is
# derived from whichever is used.
if [ -n "${GPU_LIST:-}" ]; then
  read -ra GPUS <<< "$GPU_LIST"
else
  GPUS=(); for ((g=0; g<${NGPU:-8}; g++)); do GPUS+=("$g"); done
fi
NGPU=${#GPUS[@]}
OOPS_SHARDS="${OOPS_SHARDS:-8}"     # split large oops combos across GPUs
CC_SHARDS="${CC_SHARDS:-2}"         # captaincook combos are small
LOGDIR="${LOGDIR:-$HOME/closed_eval_logs}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-passive}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# CUDA toolkit for the VLM/vLLM step — Cluster compute nodes have no default
# /usr/local/cuda symlink (see the eval-env setup notes).
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"

# cd to repo root (this script lives in scripts/)
cd "$(dirname "$0")/.." || { echo "cannot cd to repo root"; exit 1; }
mkdir -p "$LOGDIR"

# --- activate the evaluation env ---
# cluster conda base is /apps/anaconda3/2025.06 (~/.conda holds only envs, no
# profile.d), so source that explicitly; fall back to whatever conda is on PATH.
# shellcheck disable=SC1090,SC1091
source /apps/anaconda3/2025.06/etc/profile.d/conda.sh 2>/dev/null \
  || source ~/.conda/etc/profile.d/conda.sh 2>/dev/null \
  || source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate vewom_eval || { echo "conda activate vewom_eval failed"; exit 1; }

# --- build task list: "setting model dataset shard_i shard_n" ---
tasks=()
for s in $SETTINGS; do
  for m in wan2.7 pixverse; do
    for ((i=0; i<OOPS_SHARDS; i++)); do tasks+=("$s $m oops $i $OOPS_SHARDS"); done
    for ((i=0; i<CC_SHARDS;   i++)); do tasks+=("$s $m captaincook $i $CC_SHARDS"); done
  done
done
total=${#tasks[@]}

echo "$(date '+%F %T') host=$(hostname)  tasks=$total  gpus=$NGPU  OMP=$OMP_NUM_THREADS"
echo "  config=$CFG"
echo "  logdir=$LOGDIR"

# --- distribute task indices round-robin across GPU slots ---
declare -a slot_idxs
for ((slot=0; slot<NGPU; slot++)); do slot_idxs[$slot]=""; done
for ((i=0; i<total; i++)); do
  slot=$((i % NGPU))
  slot_idxs[$slot]+="$i "
done

# --- one sequential worker per GPU ---
worker() {
  local gpu=$1; shift
  local idx
  for idx in "$@"; do
    # shellcheck disable=SC2206
    local t=(${tasks[$idx]})
    local s=${t[0]} m=${t[1]} d=${t[2]} si=${t[3]} sn=${t[4]}
    local log="$LOGDIR/${s}_${m}_${d}_shard${si}of${sn}.log"
    echo "$(date '+%T') GPU$gpu START ${s}/${m}/${d} shard ${si}/${sn}"
    CUDA_VISIBLE_DEVICES="$gpu" python -u -m evaluation.run_tools \
      --config "$CFG" --dataset "$d" \
      --generation-setting "$s" --generation-model "$m" \
      --shard "${si}/${sn}" > "$log" 2>&1
    echo "$(date '+%T') GPU$gpu DONE  ${s}/${m}/${d} shard ${si}/${sn} rc=$?"
  done
  echo "$(date '+%T') GPU$gpu WORKER FINISHED"
}

for ((slot=0; slot<NGPU; slot++)); do
  # shellcheck disable=SC2086
  worker "${GPUS[$slot]}" ${slot_idxs[$slot]} &
done
wait
echo "$(date '+%F %T') ALL TASKS COMPLETE"
