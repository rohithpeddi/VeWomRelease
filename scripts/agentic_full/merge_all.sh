#!/usr/bin/env bash
# Merge the score shards into result files and print progress. Light (JSON only); fine on a login node.
#   phase layout (scheduler.py): $RUN/cells/<cell>__<ds>__A.json   Group A stems only (the Group A table)
#                                $RUN/cells/<cell>__<ds>.json      every stem scored so far (A + B-only)
#   old layout (tasks/score.tsv): $RUN/cells/<cell>__<ds>.json
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/config.sh"
activate_eval >/dev/null || exit 1
cd "$CODE" || exit 1
mkdir -p "$RUN/cells"
[ -s "$RUN/stage/status.txt" ] && { echo "== coordinator status"; cat "$RUN/stage/status.txt"; }

merge () {   # <out> <label> <n_all> <files...>
    local out=$1 label=$2 n_all=$3; shift 3
    [ "$#" -gt 0 ] || { echo "$label: no shard yet"; return; }
    local flag=""; [ "$#" -lt "$n_all" ] && flag=" (PARTIAL $#/$n_all shards)"
    python scripts/agentic_full/merge_shards.py --output "$out" "$@" | sed "s|^|$label$flag: |"
}

if ls "$RUN"/tasks/score_*.tsv >/dev/null 2>&1; then
    all=$(cat "$RUN"/tasks/score_*.tsv | grep -v '^#' | cut -f1)
    for key in $(echo "$all" | sed -E 's/__[A-Z]_s[0-9]+of[0-9]+$//' | sort -u); do
        for g in A B; do
            n=$(echo "$all" | grep -c -E "^${key}__${g}_s" || true)
            [ "$n" -gt 0 ] || continue
            [ "$g" = A ] && merge "$RUN/cells/${key}__A.json" "$key [A]" "$n" $(ls "$RUN/shards/score/${key}__A_s"*.json 2>/dev/null)
        done
        n=$(echo "$all" | grep -c -E "^${key}__[A-Z]_s" || true)
        merge "$RUN/cells/${key}.json" "$key [all]" "$n" $(ls "$RUN/shards/score/${key}__"[A-Z]_s*.json 2>/dev/null)
    done
else
    for stage in agenda score; do
        total=$(grep -vc '^#' "$RUN/tasks/$stage.tsv")
        done_n=$(ls "$RUN/done/$stage" 2>/dev/null | wc -l)
        failed=$(ls -d "$RUN/claims/$stage"/*/failed 2>/dev/null | wc -l)
        echo "$stage: $done_n / $total tasks done, $failed failed"
    done
    for key in $(grep -v '^#' "$RUN/tasks/score.tsv" | cut -f1 | sed -E 's/__s[0-9]+of[0-9]+$//' | sort -u); do
        n=$(grep -c -E "^${key}__s" "$RUN/tasks/score.tsv")
        merge "$RUN/cells/$key.json" "$key" "$n" $(ls "$RUN/shards/score/${key}__s"*.json 2>/dev/null)
    done
fi
