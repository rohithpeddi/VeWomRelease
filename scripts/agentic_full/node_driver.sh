#!/bin/bash
# Run the full frozen-agenda evaluation on THIS job (an interactive qsub -I shell or a batch job).
# Every job of the run executes the same script; they share $RUN through atomic claims (scheduler.py).
#
#   cd ~/CODE/agentic_snapshot9/VideoWorldModelsOOD
#   COORD=1 bash scripts/agentic_full/node_driver.sh     # exactly ONE job: the one with the most walltime
#   bash scripts/agentic_full/node_driver.sh             # every other job, any GPU count, any time
#
# What it does: one vLLM server per allocated GPU; instance_appearance workers on the spare CPUs
# (nice 19, they yield to the runners); WORKERS_PER_GPU runner workers per server that take
# agenda_A -> score_A -> agenda_B -> score_B tasks as their gates open. The coordinator (COORD=1)
# plans the run once, builds the PP floors, runs the validation gate and keeps the gates.
# END (the job's expiry, e.g. END='2026-11-23 10:02') is read from qstat when unset; workers stop
# claiming new work 15-30 min before it. Ctrl-C stops everything this script started.
set -uo pipefail
SELF=$(dirname "$(readlink -f "$0")")
source "$SELF/config.sh"
activate_eval || exit 1
cd "$CODE" || exit 1
HOST=$(hostname -s)
JOBID=${PBS_JOBID:-}; JOB=${JOBID%%.*}
[ -n "$JOB" ] || { echo "FATAL: not inside a PBS job (no PBS_JOBID)"; exit 1; }
if [ -z "${END:-}" ]; then
    Q=$(command -v qstat || ls /opt/pbs/bin/qstat /opt/pbs/default/bin/qstat 2>/dev/null | head -1)
    if [ -n "$Q" ]; then
        info=$("$Q" -f "$JOBID" 2>/dev/null)
        st=$(echo "$info" | sed -n 's/^ *stime = //p' | head -1)
        wt=$(echo "$info" | sed -n 's/^ *Resource_List.walltime = //p' | head -1)
        if [ -n "$st" ] && [ -n "$wt" ]; then
            IFS=: read -r wh wm ws <<< "$wt"
            END=$(date -d "@$(( $(date -d "$st" +%s) + 10#$wh * 3600 + 10#$wm * 60 + 10#$ws ))" '+%F %T')
        fi
    fi
fi
[ -n "${END:-}" ] || { echo "FATAL: set END='YYYY-mm-dd HH:MM' (this job's expiry)"; exit 1; }
END_EPOCH=$(date -d "$END" +%s) || exit 1
NCPU=${NCPUS:-16}            # PBS sets NCPUS; nproc may report the whole node
TAG="${HOST}_${JOB}"
mkdir -p "$RUN/logs/nodes" "$RUN/logs/servers" "$RUN/logs/workers" "$RUN/gates"
S=(python scripts/agentic_full/scheduler.py --run "$RUN" --end "$END_EPOCH")
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
BASE=$(( 20000 + (JOB % 1000) * 16 ))
echo "== $TAG start $(date '+%F %T'), expiry $(date -d "@$END_EPOCH" '+%F %T'), ncpu=$NCPU, gpus=${#GPUS[@]}, coord=${COORD:-0}"

spids=(); ipids=(); wpids=(); cpid=""; vpid=""; tpid=""
cleanup () {
    echo "== $TAG stopping $(date '+%F %T')"
    kill "${wpids[@]}" "${ipids[@]}" $vpid $cpid $tpid 2>/dev/null
    sleep 5
    kill "${spids[@]}" 2>/dev/null
}
trap 'cleanup; exit 130' INT TERM

# -- 1. servers (they load while the CPUs stage) -------------------------------------------------
# a restart right after Ctrl-C: give the previous servers up to 3 min to free their GPUs
for _ in $(seq 1 18); do
    busy=0
    for g in "${GPUS[@]}"; do
        [ -n "$g" ] || continue
        m=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
        [ -n "$m" ] && [ "$m" -gt 2000 ] && busy=1
    done
    [ "$busy" = 0 ] && break
    sleep 10
done
for i in "${!GPUS[@]}"; do
    [ -n "${GPUS[$i]}" ] || continue
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} vllm serve "$MODEL_DIR" --served-model-name "$SERVED" \
        --host 127.0.0.1 --port $((BASE + i)) --dtype bfloat16 --trust-remote-code \
        --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" --limit-mm-per-prompt '{"image": 1}' \
        > "$RUN/logs/servers/${TAG}_gpu$i.log" 2>&1 &
    spids+=($!)
done

# -- 2. plan + coordinator ------------------------------------------------------------------------
if [ "${COORD:-0}" = 1 ]; then
    "${S[@]}" plan >> "$RUN/logs/nodes/plan.log" 2>&1
    tail -n 12 "$RUN/logs/nodes/plan.log"
    if [ ! -s "$RUN/stage/ia_jobs.tsv" ] || [ ! -s "$RUN/tasks/agenda_A.tsv" ]; then
        echo "FATAL: plan failed (see $RUN/logs/nodes/plan.log)"; cleanup; exit 1
    fi
    "${S[@]}" coordinator >> "$RUN/logs/coordinator.log" 2>&1 &
    cpid=$!
fi

# -- 3. instance_appearance workers ---------------------------------------------------------------
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
NIA=${NIA:-$(( NCPU > 4 ? NCPU - 2 : 2 ))}
for k in $(seq 1 "$NIA"); do
    CUDA_VISIBLE_DEVICES="" "${S[@]}" ia-worker --wid "${TAG}_ia$k" >> "$RUN/logs/workers/${TAG}_ia$k.log" 2>&1 &
    ipids+=($!)
done
echo "== $NIA instance_appearance workers started $(date '+%F %T')"

# -- 4. servers ready -> validation (coordinator, once) -> runner workers --------------------------
urls=()
for i in "${!GPUS[@]}"; do
    url="http://127.0.0.1:$((BASE + i))"
    ok=0
    for _ in $(seq 1 40); do     # up to ~40 min, but give up as soon as the server process has died
        if python -m models.vlms.qwen36_server --wait "$url" --timeout 60 --smoke >> "$RUN/logs/nodes/${TAG}_smoke.log" 2>&1; then
            ok=1; break
        fi
        kill -0 "${spids[$i]}" 2>/dev/null || break
    done
    if [ "$ok" = 1 ]; then
        urls+=("$url")
    else
        echo "server gpu$i did not come up: $RUN/logs/servers/${TAG}_gpu$i.log"
    fi
done
echo "== ${#urls[@]}/${#GPUS[@]} servers ready $(date '+%F %T')"
if [ "${COORD:-0}" = 1 ] && [ "${#urls[@]}" -gt 0 ] && [ ! -e "$RUN/gates/VALIDATE_OK" ] && [ ! -e "$RUN/gates/VALIDATE_BAD" ]; then
    bash scripts/agentic_full/validate_on.sh "${urls[0]}" > "$RUN/logs/validate.log" 2>&1 &
    vpid=$!
    echo "== validation started on ${urls[0]} (log: $RUN/logs/validate.log)"
fi
for i in "${!urls[@]}"; do
    for k in $(seq 1 "$WORKERS_PER_GPU"); do
        "${S[@]}" gpu-worker --wid "${TAG}_g${i}w$k" --url "${urls[$i]}" >> "$RUN/logs/workers/${TAG}_g${i}w$k.log" 2>&1 &
        wpids+=($!)
        sleep 1
    done
done
echo "== ${#wpids[@]} runner workers on ${#urls[@]} servers $(date '+%F %T')"

# one status line every 10 minutes (the coordinator writes stage/status.txt)
( while sleep 600; do echo "-- $(date '+%H:%M') $(tr '\n' ' ' < "$RUN/stage/status.txt" 2>/dev/null | cut -c1-400)"; done ) &
tpid=$!

[ "${#wpids[@]}" -gt 0 ] && wait "${wpids[@]}"
echo "== runner workers finished $(date '+%F %T')"
wait "${ipids[@]}"
echo "== instance_appearance workers finished $(date '+%F %T')"
[ -n "$vpid" ] && wait "$vpid"
kill "${spids[@]}" 2>/dev/null
[ -n "$cpid" ] && wait "$cpid"
kill $tpid 2>/dev/null
echo "== $TAG done $(date '+%F %T')"
