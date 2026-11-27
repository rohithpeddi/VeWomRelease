#!/usr/bin/env bash
# One runner process: claims tasks of one stage until none is left, against one vLLM server.
#   usage: worker.sh <agenda|score> <worker-id> <server-url>
# A task is claimed with an atomic mkdir under $RUN/claims/<stage>/, so any number of workers on
# any number of nodes can share one task file. A finished task leaves $RUN/done/<stage>/<tid>; a
# failed one leaves claims/<stage>/<tid>/failed and is not retried until reset_failed.sh clears it.
set -uo pipefail
STAGE=${1:?usage: worker.sh <agenda|score> <worker-id> <server-url>}
WID=${2:?worker id}
URL=${3:?server url}
source "$(dirname "$(readlink -f "$0")")/config.sh"
activate_eval || exit 1
cd "$CODE" || { echo "FATAL: no $CODE"; exit 1; }
export OMP_NUM_THREADS=$OMP_PER_WORKER MKL_NUM_THREADS=$OMP_PER_WORKER CUDA_VISIBLE_DEVICES=""

TASKS=$RUN/tasks/$STAGE.tsv
CL=$RUN/claims/$STAGE; DONE=$RUN/done/$STAGE; LOGS=$RUN/logs/$STAGE; OUT=$RUN/shards/$STAGE
mkdir -p "$CL" "$DONE" "$LOGS" "$OUT"
n=0
while IFS=$'\t' read -r tid cell ds setting generator gen_fps gen_cache gen_videos ids_file shard; do
    [ -z "${tid:-}" ] && continue
    case "$tid" in \#*) continue;; esac
    [ -e "$DONE/$tid" ] && continue
    mkdir "$CL/$tid" 2>/dev/null || continue
    echo "$WID $(hostname) $URL $(date -Is)" > "$CL/$tid/owner"
    n=$((n + 1))
    args=(--config configs/evaluation/evaluation_pragya.yaml
          --model-key qwen38_27b --model-backend server --server-url "$URL" --served-model-name "$SERVED"
          --original-cache "$C/$ds" --calibration-cache "$RUN/cal/$ds" --calibration-videos "$RUN/calvids/$ds"
          --segments-root "$FRAMES/$ds" --video-root "$SEGS/$ds"
          --descriptions "$RUN/inputs/descriptions.json" --cache-root "$RUN/agendas/$ds"
          --video-ids-file "$ids_file" --shard "$shard" --rng-per-segment
          --max-refine-rounds 0 --inquiry --output "$OUT/$tid.json")
    if [ "$STAGE" = agenda ]; then
        args+=(--agenda-only)
    else
        args+=(--generated-cache "$gen_cache" --generated-videos "$gen_videos"
               --generator "$generator" --setting "$setting" --gen-fps "$gen_fps" --require-frozen)
    fi
    t0=$(date +%s)
    python -m evaluation.run_agentic_scoring "${args[@]}" > "$LOGS/$tid.log" 2>&1
    rc=$?
    if [ "$rc" = 0 ] && [ -s "$OUT/$tid.json" ]; then
        touch "$DONE/$tid"
        echo "w$WID [$n] $tid ok $(( $(date +%s) - t0 ))s"
    else
        echo "rc=$rc $(date -Is)" > "$CL/$tid/failed"
        echo "w$WID [$n] $tid FAILED rc=$rc after $(( $(date +%s) - t0 ))s (log: $LOGS/$tid.log)"
    fi
done < "$TASKS"
echo "w$WID $STAGE: no task left after $n claimed ($(date -Is))"
