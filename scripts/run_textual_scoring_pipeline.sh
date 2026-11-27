#!/bin/bash
# =============================================================================
# Textual-Anticipation scoring pipeline (Cluster).
#
# One script → all 8 result settings:
#   {zero_shot, agent} × {qwen3vl, gemini31pro GT} × {direct, dtw}
#
# Steps:
#   1. Build the sentence-embedding cache once (GPU).
#   2. Score every {direct,dtw} × {qwen3vl,gemini31pro} combo from the cache
#      (CPU) — each summary holds both zero_shot and agent rows.
#   3. Split each combo summary by method → the 8 per-method tables.
#
# Run on a GPU compute node (step 1 needs a GPU; steps 2-3 are CPU):
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_textual_scoring_pipeline.sh
#
# Options:
#   --skip-build     reuse the existing embedding cache (no GPU needed)
#   --no-clean       keep existing Scores (default wipes Scores first)
#   --gpu N          GPU index for the build (default: $CUDA_VISIBLE_DEVICES or 0)
#
# Any path can be overridden by exporting it before running (REPO, ENV, MODEL,
# PRED, GT, EMB, SCORES).
# =============================================================================
set -euo pipefail

# ── Config (Cluster defaults; override via env) ──────────────────────────────
REPO="${REPO:-/path/to/VideoWorldModelsOOD}"
ENV="${ENV:-/path/to/conda/envs/vewom_ltx/bin/python}"
MODEL="${MODEL:-/path/to/weights/qwen3-embedding-4b}"
PRED="${PRED:-/path/to/OUTPUTS/VideoWorldOODAnticipation/TextualAnticipations/Predictions}"
GT="${GT:-/path/to/DATASETS/VideoWorldOOD/TextualAnticipation/GroundTruth}"
EMB="${EMB:-/path/to/DATASETS/VideoWorldOOD/TextualAnticipation/_embeddings}"
SCORES="${SCORES:-/path/to/DATASETS/VideoWorldOOD/TextualAnticipation/Scores}"

SKIP_BUILD=0
CLEAN="--clean"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
# Safeguards ON for official scoring (override by exporting EVAL_FLAGS).
EVAL_FLAGS="${EVAL_FLAGS:---gate 0.5 --penalize-missing --strict-cache}"

while [ $# -gt 0 ]; do
  case "$1" in
    --skip-build) SKIP_BUILD=1 ;;
    --no-clean)   CLEAN="" ;;
    --gpu)        shift; GPU="${1:?--gpu needs an index}" ;;
    -h|--help)    sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1 (see --help)"; exit 1 ;;
  esac
  shift
done

cd "$REPO"
echo "================================================================"
echo "  Textual-Anticipation scoring pipeline"
echo "================================================================"
echo "  host        : $(hostname)"
echo "  repo        : $REPO"
echo "  python      : $ENV"
echo "  model       : $MODEL"
echo "  predictions : $PRED"
echo "  groundtruth : $GT"
echo "  cache       : $EMB"
echo "  scores      : $SCORES"
echo "  build GPU   : $GPU   skip-build=$SKIP_BUILD   clean='${CLEAN:-off}'"
echo "================================================================"

# ── Sanity checks ───────────────────────────────────────────────────────────
[ -x "$ENV" ] || { echo "ERROR: python not found: $ENV"; exit 1; }
for p in "$PRED" "$GT"; do
  [ -d "$p" ] || { echo "ERROR: directory not found: $p"; exit 1; }
done

# ── 1) Build embedding cache (GPU) ──────────────────────────────────────────
if [ "$SKIP_BUILD" -eq 0 ]; then
  echo ""
  echo "── [1/3] Building embedding cache on GPU $GPU ──"
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$GPU" TOKENIZERS_PARALLELISM=false \
    "$ENV" scripts/build_embedding_cache.py \
      --pred-root "$PRED" --gt-root "$GT" --out "$EMB" \
      --st-model "$MODEL" --device cuda:0
else
  echo ""
  echo "── [1/3] Skipping build — reusing cache at $EMB ──"
  [ -d "$EMB" ] || { echo "ERROR: --skip-build but no cache at $EMB"; exit 1; }
fi

# ── 2) Score all 8 settings (CPU) ───────────────────────────────────────────
echo ""
echo "── [2/3] Scoring {direct,dtw} × {qwen3vl,gemini31pro} ──"
# shellcheck disable=SC2086
echo "  eval flags  : $EVAL_FLAGS"
"$ENV" scripts/evaluate_textual_anticipation.py \
  --pred-root "$PRED" --gt-root "$GT" --out-root "$SCORES" \
  --embedding-cache "$EMB" --eval-setting both $EVAL_FLAGS $CLEAN

# ── 3) Split each combo summary into per-method tables → 8 tables ───────────
echo ""
echo "── [3/3] Splitting summaries by method ──"
for f in "$SCORES"/direct/qwen3vl/summary.csv \
         "$SCORES"/direct/gemini31pro/summary.csv \
         "$SCORES"/dtw/qwen3vl/summary.csv \
         "$SCORES"/dtw/gemini31pro/summary.csv; do
  [ -f "$f" ] || { echo "  WARN: missing $f"; continue; }
  d=$(dirname "$f")
  for m in zero_shot cascaded agent re_agent ReZeroShot ReCascaded ReAgent; do
    # Only emit a table for methods actually present in this summary.
    if grep -q "^${m}," "$f"; then
      head -1 "$f" > "$d/summary_${m}.csv"
      grep "^${m}," "$f" >> "$d/summary_${m}.csv"
    fi
  done
done

echo ""
echo "================================================================"
echo "  8 result tables"
echo "================================================================"
find "$SCORES" -name "summary_*.csv" | sort | while read -r x; do
  echo "  ${x#"$SCORES"/}  ($(( $(wc -l < "$x") - 1 )) rows)"
done
echo ""
echo "Done. Combined (both-method) summaries: $SCORES/{direct,dtw}/{qwen3vl,gemini31pro}/summary.csv"
