#!/usr/bin/env bash
# Release claims so the next job retries those tasks.
#   reset_failed.sh <agenda|score> --failed   tasks whose last attempt failed (read their logs first)
#   reset_failed.sh <agenda|score> --stale    every claim without a done marker: ONLY when no job of
#                                             this stage is running (a timed-out job leaves these)
set -u
STAGE=${1:?usage: reset_failed.sh <agenda|score> --failed|--stale}
MODE=${2:?--failed or --stale}
source "$(dirname "$(readlink -f "$0")")/config.sh"
CL=$RUN/claims/$STAGE; DONE=$RUN/done/$STAGE
n=0
for d in "$CL"/*/; do
    [ -d "$d" ] || continue
    t=$(basename "$d")
    [ -e "$DONE/$t" ] && continue
    case "$MODE" in
        --failed) [ -e "$d/failed" ] || continue ;;
        --stale)  ;;
        *) echo "unknown mode $MODE"; exit 2 ;;
    esac
    rm -rf "$d"; n=$((n + 1))
done
echo "released $n $STAGE claims ($MODE)"
