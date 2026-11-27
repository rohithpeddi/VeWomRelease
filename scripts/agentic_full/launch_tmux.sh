#!/bin/bash
# Start or resume the full frozen-agenda run in every idle interactive-job pane of your tmux server.
# Run it on the login node that hosts tmux (login-node):
#     bash ~/tmp/agfull_launch.sh            # DRY=1 bash ... only shows what it would do
#
# For each running job of yours it finds the tmux pane whose title names the job's node, whose
# foreground command is qsub (an interactive job) and that sits at a shell prompt, reads the job's
# expiry from qstat, and types one command into it:
#   >= 90 min left   node_driver.sh: vLLM servers, runner workers and CPU staging. The job with the
#                    most time left coordinates, unless a coordinator is alive elsewhere
#                    (stage/status.txt rewritten less than 10 min ago).
#   10-90 min left   stage_ia.sh: instance_appearance staging only (CPU).
# Busy panes are left alone. Every run resumes from $RUN: finished agendas (per segment), score
# shards (per task) and instance_appearance (per video) are kept; abandoned claims are taken over.
CODE_DIR=${CODE_DIR:-$HOME/CODE/agentic_snapshot9/VideoWorldModelsOOD}
RUN_DIR=${RUN_DIR:-$HOME/OUTPUTS/agentic_full}
MIN_GPU=${MIN_GPU:-5400}
MIN_CPU=${MIN_CPU:-600}
command -v qstat >/dev/null || { echo "FATAL: qstat not on PATH (run from a login shell)"; exit 1; }
command -v tmux >/dev/null && tmux list-sessions >/dev/null 2>&1 || { echo "FATAL: no tmux server here (run on login-node)"; exit 1; }
mkdir -p "$RUN_DIR/logs/nodes"
now=$(date +%s)

ids=$(qstat -u "$USER" 2>/dev/null | awk '$10 == "R" {sub(/\..*/, "", $1); print $1}')
[ -n "$ids" ] || { echo "no running jobs"; exit 0; }
# job end_epoch node, one line per running job
jobs=$(qstat -f $ids 2>/dev/null | awk '
    function flush() { if (id != "") print id "|" st "|" wt "|" host }
    /^Job Id:/ { flush(); id = $3; sub(/\..*/, "", id); st = wt = host = "" }
    /^ *stime = / { s = $0; sub(/^ *stime = /, "", s); st = s }
    /^ *Resource_List.walltime = / { wt = $3 }
    /^ *exec_host = / { h = $3; sub(/\/.*/, "", h); host = h }
    END { flush() }')
panes=$(tmux list-panes -a -F '#{session_name}:#{window_index}.#{pane_index}|#{pane_title}|#{pane_current_command}')

coord_alive=0
if [ -z "${FORCE_COORD:-}" ] && [ -e "$RUN_DIR/stage/status.txt" ] && [ $(( now - $(stat -c %Y "$RUN_DIR/stage/status.txt") )) -lt 600 ]; then
    coord_alive=1          # FORCE_COORD=1 after stopping every driver yourself
fi

plan=""
while IFS='|' read -r job st wt node; do
    [ -n "$job" ] || continue
    if [ -z "$st" ] || [ -z "$wt" ] || [ -z "$node" ]; then echo "SKIP job $job: no stime/walltime/host in qstat"; continue; fi
    IFS=: read -r wh wm ws <<< "$wt"
    end_s=$(( $(date -d "$st" +%s) + 10#$wh * 3600 + 10#$wm * 60 + 10#${ws:-0} ))
    left=$(( end_s - now ))
    end=$(date -d "@$end_s" '+%F %T')
    pane=""; why="no pane titled $node running qsub"
    while IFS='|' read -r p title cmd; do
        case "$title" in "$node"|"$node":*|"$node "*|*"@$node"*|*" $node:"*) ;; *) continue;; esac
        [ "$cmd" = qsub ] || { why="pane $p ($node) runs $cmd, not an interactive job"; continue; }
        last=$(tmux capture-pane -t "$p" -p | grep -v '^\s*$' | tail -1)
        if echo "$last" | grep -qE '\$\s*$'; then pane=$p; break; fi
        why="pane $p ($node) is busy: '${last:0:80}'"
    done <<< "$panes"
    if [ -z "$pane" ]; then echo "SKIP job $job ($node, ends $end): $why"; continue; fi
    if [ "$left" -ge "$MIN_GPU" ]; then mode=gpu
    elif [ "$left" -ge "$MIN_CPU" ]; then mode=cpu
    else echo "SKIP job $job ($node): ends $end, too soon"; continue; fi
    plan+="$end_s|$job|$node|$pane|$mode|$end"$'\n'
done <<< "$jobs"
[ -n "$plan" ] || { echo "nothing to start"; exit 0; }

first_gpu=1
while IFS='|' read -r end_s job node pane mode end; do
    [ -n "$job" ] || continue
    log="$RUN_DIR/logs/nodes/drv_$node.log"
    if [ "$mode" = gpu ]; then
        coord=0
        if [ "$first_gpu" = 1 ] && [ "$coord_alive" = 0 ]; then coord=1; fi
        first_gpu=0
        cmd="cd $CODE_DIR && END='$end' COORD=$coord bash scripts/agentic_full/node_driver.sh 2>&1 | tee -a $log"
    else
        coord=-
        cmd="cd $CODE_DIR && END='$end' bash scripts/agentic_full/stage_ia.sh 2>&1 | tee -a $RUN_DIR/logs/nodes/ia_$node.log"
    fi
    if [ -n "${DRY:-}" ]; then echo "DRY  $pane $node job=$job END=$end mode=$mode COORD=$coord"; continue; fi
    tmux send-keys -t "$pane" "$cmd" Enter
    echo "SENT $pane $node job=$job END=$end mode=$mode COORD=$coord"
    [ "$coord" = 1 ] && sleep 20
done <<< "$(echo -n "$plan" | sort -t'|' -k1,1nr)"
[ "$coord_alive" = 1 ] && echo "(a coordinator is already running: stage/status.txt is fresh)"
exit 0
