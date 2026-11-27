#!/bin/bash
# Validation gate against an already running server (node_driver.sh starts it on the coordinator):
# the r4.1 pilot (5 segments x 4 closed cells) through the server path, compared with run17 (HF,
# sequential). Writes $RUN/gates/VALIDATE_OK when eligibility is the same and every run17 candidate
# was scored again with no failed process, VALIDATE_BAD otherwise. Verdicts on borderline checks may
# move (sampling is unseeded on both paths), so read compare_r17.txt in either case.
#   bash scripts/agentic_full/validate_on.sh http://127.0.0.1:PORT
set -uo pipefail
URL=${1:?usage: validate_on.sh <server url>}
source "$(dirname "$(readlink -f "$0")")/config.sh"
activate_eval || exit 1
cd "$CODE" || exit 1
VAL=$HOME/OUTPUTS/agentic_full_val
A=$HOME/tmp/agentic5
mkdir -p "$VAL/out" "$VAL/logs" "$RUN/gates"
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
echo "== validate start $(date -Is) on $(hostname) against $URL"

common () {   # <ds>
    echo --config configs/evaluation/evaluation_pragya.yaml --model-key qwen38_27b \
        --model-backend server --server-url "$URL" --served-model-name "$SERVED" \
        --original-cache "$V/VideoWorldOODCache/$1" --calibration-cache "$A/cal/$1" \
        --calibration-videos "$A/calvids/$1" --segments-root "$FRAMES/$1" --video-root "$SEGS/$1" \
        --descriptions "$A/descriptions.json" --cache-root "$VAL/agendas/$1" --rng-per-segment \
        --max-refine-rounds 0 --inquiry
}
ids () { python3 -c "import json;print(' '.join(s['stem'] for s in json.load(open('$A/selection.json'))['sample'] if s['dataset']=='$1'))"; }
# the agenda and scoring versions must agree, or Phase B finds no agenda and compares nothing
va=$(python -m evaluation.run_agentic_scoring $(common oops) --agenda-only --gen-fps 30 --output /dev/null --dry-run 2>/dev/null | sed -n 's/^evaluator_version: //p')
vs=$(python -m evaluation.run_agentic_scoring $(common oops) --require-frozen --generated-cache "$V/ClosedVideoWorldOODCache_fs3/zero_shot/wan2.7/oops" \
     --generator wan2.7 --setting zero_shot --gen-fps 30 --output /dev/null --dry-run 2>/dev/null | sed -n 's/^evaluator_version: //p')
echo "== evaluator version: agendas ${va:-?}, scoring ${vs:-?}"
if [ -z "$va" ] || [ "$va" != "$vs" ]; then
    echo "agenda version ${va:-?} != scoring version ${vs:-?}" > "$RUN/gates/VALIDATE_BAD"; echo "VALIDATE_BAD: version mismatch"; exit 1
fi

fails=0
t0=$(date +%s)
pids=()
for ds in oops captaincook; do      # Phase A, one process per dataset (one agenda writer per root)
    # --gen-fps as in Phase B: gen_fps is part of the evaluator version that keys the agenda directory
    python -m evaluation.run_agentic_scoring $(common $ds) --agenda-only --gen-fps 30 --video-ids $(ids $ds) \
        --output "$VAL/out/agenda_$ds.json" > "$VAL/logs/agenda_$ds.log" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || fails=$((fails + 1)); done
t1=$(date +%s); echo "== phase A $(( t1 - t0 ))s, failed processes so far: $fails"
pids=()
for ds in oops captaincook; do      # Phase B, all eight cells at once
    for cell in zero_shot/wan2.7 zero_shot/pixverse detection/wan2.7 detection/pixverse; do
        s=${cell%/*}; m=${cell#*/}
        python -m evaluation.run_agentic_scoring $(common $ds) --require-frozen --video-ids $(ids $ds) \
            --generated-cache "$V/ClosedVideoWorldOODCache_fs3/$s/$m/$ds" --generated-videos "$A/genvids/$s/$m/$ds" \
            --generator "$m" --setting "$s" --gen-fps 30 \
            --output "$VAL/out/${ds}_${s}_${m}.json" > "$VAL/logs/${ds}_${s}_${m}.log" 2>&1 &
        pids+=($!)
    done
done
for p in "${pids[@]}"; do wait "$p" || fails=$((fails + 1)); done
t2=$(date +%s); echo "== phase B $(( t2 - t1 ))s (8 processes in parallel), failed processes: $fails"
python scripts/agentic_full/compare_r17.py --new "$VAL/out" --old "$A/out17" > "$VAL/compare_r17.txt" 2>&1
cat "$VAL/compare_r17.txt"
read -r old new cmp <<< "$(sed -n 's/^candidates: old \([0-9]*\), new \([0-9]*\), compared \([0-9]*\).*/\1 \2 \3/p' "$VAL/compare_r17.txt")"
same=$(grep -c -- '-> SAME' "$VAL/compare_r17.txt")
summary="phase A $(( t1 - t0 ))s, phase B $(( t2 - t1 ))s, failed processes $fails, candidates old ${old:-?} new ${new:-?} compared ${cmp:-?}, eligibility same=$same"
if [ "$fails" = 0 ] && [ "$same" -ge 1 ] && [ -n "${old:-}" ] && [ "${old:-0}" -gt 0 ] && [ "$old" = "$new" ] && [ "$old" = "$cmp" ]; then
    echo "$summary" > "$RUN/gates/VALIDATE_OK"; echo "VALIDATE_OK: $summary"
else
    echo "$summary" > "$RUN/gates/VALIDATE_BAD"; echo "VALIDATE_BAD: $summary"
fi
