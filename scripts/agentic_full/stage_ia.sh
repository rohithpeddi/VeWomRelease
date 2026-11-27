#!/bin/bash
# instance_appearance staging only (CPU), for a job with too little time left for GPU work.
#   cd ~/CODE/agentic_snapshot9/VideoWorldModelsOOD
#   END='2026-11-23 10:01' [TAGS=oa_B,gen_B] bash scripts/agentic_full/stage_ia.sh
# One worker per CPU; each stops claiming 5 min before END. A chunk cut off by the walltime goes back
# to the queue (outputs are written atomically, and finished videos are skipped on the next attempt).
set -uo pipefail
SELF=$(dirname "$(readlink -f "$0")")
source "$SELF/config.sh"
activate_eval || exit 1
cd "$CODE" || exit 1
HOST=$(hostname -s); JOB=${PBS_JOBID:-nojob}; JOB=${JOB%%.*}; TAG="${HOST}_${JOB}"
[ -n "${END:-}" ] || { echo "FATAL: set END='YYYY-mm-dd HH:MM' (this job's expiry)"; exit 1; }
END_EPOCH=$(date -d "$END" +%s) || exit 1
NIA=${NIA:-${NCPUS:-16}}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$RUN/logs/workers"
extra=(); [ -n "${TAGS:-}" ] && extra=(--tags "$TAGS")
pids=()
trap 'kill "${pids[@]}" 2>/dev/null; exit 130' INT TERM
for k in $(seq 1 "$NIA"); do
    CUDA_VISIBLE_DEVICES="" python scripts/agentic_full/scheduler.py --run "$RUN" --end "$END_EPOCH" ia-worker \
        --wid "${TAG}_ias$k" ${extra[@]+"${extra[@]}"} >> "$RUN/logs/workers/${TAG}_ias$k.log" 2>&1 &
    pids+=($!)
done
echo "== $TAG: $NIA staging workers (${TAGS:-all tags}) from $(date '+%T'); no new chunk after $(date -d "@$((END_EPOCH - 300))" '+%T')"
wait
echo "== $TAG staging done $(date '+%F %T')"
