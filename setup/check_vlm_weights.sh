#!/usr/bin/env bash
# =============================================================================
# check_vlm_weights.sh — verify (and optionally repair) VLM weight folders
# =============================================================================
# The anticipation / evaluation pipelines resolve each model to
# `<model_dir>/<key>` where <key> == the perception.yaml local_dir (== the model
# key by convention). If the weights were downloaded with size/version suffixes
# (e.g. `internvl35_8b` instead of `internvl35`), every run fails at
# validate_model_path. This script detects that and, with --apply, creates the
# fixing symlinks — but ONLY when there is exactly one unambiguous candidate.
#
# Usage:
#   MODEL_DIR=~/WEIGHTS bash setup/check_vlm_weights.sh            # report only
#   MODEL_DIR=~/WEIGHTS bash setup/check_vlm_weights.sh --apply    # create links
#   MODEL_DIR=~/WEIGHTS KEYS="internvl35 ovis" bash setup/check_vlm_weights.sh
#
# Defaults: MODEL_DIR=$MODEL_DIR or ~/WEIGHTS; KEYS = the 8 anticipation models.
# =============================================================================
set -u

MODEL_DIR="${MODEL_DIR:-$HOME/WEIGHTS}"
APPLY=false
[ "${1:-}" = "--apply" ] && APPLY=true

# Anticipation vlm_models (config_pragya.yaml). Override with KEYS="...".
KEYS="${KEYS:-qwen25_vl_7b qwen3vl_30b_a3b keyevl internvl35 internvl llava_ov ovis kimikvl_a3b}"

# Known aliases: key -> preferred folder (deterministic for these models).
alias_for() {
  case "$1" in
    qwen25_vl_7b)    echo "qwen25vl_7b qwen25-vl-7b" ;;
    keyevl)          echo "keyevl15_8b" ;;
    internvl35)      echo "internvl35_8b" ;;
    internvl)        echo "internvl25_8b" ;;
    llava_ov)        echo "llava_ov_7b" ;;
    ovis)            echo "ovis25_9b" ;;
    *)               echo "" ;;
  esac
}

echo "MODEL_DIR = $MODEL_DIR    (apply=$APPLY)"
echo "----------------------------------------------------------------------"
missing=0; fixed=0; ambiguous=0

for key in $KEYS; do
  if [ -e "$MODEL_DIR/$key/config.json" ]; then
    tgt=$(readlink -f "$MODEL_DIR/$key" 2>/dev/null | sed "s#$MODEL_DIR/##")
    printf "OK        %-16s -> %s\n" "$key" "$tgt"
    continue
  fi

  # Build candidate list: known aliases that exist, else fuzzy substring match.
  cands=""
  for a in $(alias_for "$key"); do
    [ -e "$MODEL_DIR/$a/config.json" ] && cands="$cands $a"
  done
  if [ -z "$cands" ]; then
    stem=$(echo "$key" | sed -E 's/[_-]?(vl|[0-9]+b|a3b)$//g; s/[_-]//g')
    for d in "$MODEL_DIR"/*/; do
      d=$(basename "$d")
      norm=$(echo "$d" | sed -E 's/[_-]//g')
      case "$norm" in *"$stem"*) [ -e "$MODEL_DIR/$d/config.json" ] && cands="$cands $d" ;; esac
    done
  fi
  cands=$(echo "$cands" | xargs -n1 2>/dev/null | sort -u | xargs)

  n=$(echo "$cands" | wc -w)
  if [ "$n" -eq 0 ]; then
    printf "MISSING   %-16s (no candidate found — download it)\n" "$key"
    missing=$((missing+1))
  elif [ "$n" -eq 1 ]; then
    if $APPLY; then
      ( cd "$MODEL_DIR" && ln -s "$cands" "$key" ) && \
        printf "LINKED    %-16s -> %s\n" "$key" "$cands" && fixed=$((fixed+1))
    else
      printf "FIXABLE   %-16s -> %s   (run with --apply)\n" "$key" "$cands"
      missing=$((missing+1))
    fi
  else
    printf "AMBIGUOUS %-16s candidates: %s   (pick one, link manually)\n" "$key" "$cands"
    ambiguous=$((ambiguous+1))
  fi
done

echo "----------------------------------------------------------------------"
echo "unresolved=$((missing)) ambiguous=$ambiguous linked=$fixed"
[ $((missing+ambiguous)) -eq 0 ] && echo "All keys resolve." || \
  echo "Resolve the above before launching runs."
