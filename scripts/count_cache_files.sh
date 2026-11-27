#!/bin/bash
# ===========================================================================
# count_cache_files.sh — Count files in every leaf folder of VideoWorldOODCache
#
# This script enumerates all output directories produced by the generation
# and evaluation pipelines, and prints a summary table showing the number
# of files in each (method × model × dataset) combination.
#
# Restricted to:
#   Prompt Styles : baseline, anticipated
#   Datasets      : oops, captaincook
#   Methods       : ltx23 (LTX 2.3), wan22_vace (Wan 2.2 VACE)
#
# Usage:
#   bash scripts/count_cache_files.sh /path/to/VideoWorldOODCache
#   bash scripts/count_cache_files.sh                                 # auto-detects
#
# The script auto-detects the cache root from known config paths if no
# argument is supplied.
# ===========================================================================

set -euo pipefail

# ── Resolve cache root ─────────────────────────────────────────────────
if [[ $# -ge 1 ]]; then
    CACHE_ROOT="$1"
else
    # Auto-detect from common config locations
    for candidate in \
        "/path/to/OUTPUTS/VideoWorldOODCache" \
        "/path/to/VideoWorldOODCache" \
        "/path/to/VideoWorldOODCache"; do
        if [[ -d "$candidate" ]]; then
            CACHE_ROOT="$candidate"
            break
        fi
    done
    if [[ -z "${CACHE_ROOT:-}" ]]; then
        echo "ERROR: No cache root found. Pass the path as an argument."
        echo "  Usage: $0 /path/to/VideoWorldOODCache"
        exit 1
    fi
fi

if [[ ! -d "$CACHE_ROOT" ]]; then
    echo "ERROR: Directory not found: $CACHE_ROOT"
    exit 1
fi

echo "============================================================================"
echo "  VideoWorldOODCache — File Count Report"
echo "  Root: $CACHE_ROOT"
echo "============================================================================"
echo ""

# ── Helper: count files (non-directory) in a directory (non-recursive) ─
count_files() {
    local dir="$1"
    if [[ -d "$dir" ]]; then
        find "$dir" -maxdepth 1 -type f 2>/dev/null | wc -l
    else
        echo "0"
    fi
}

count_files_recursive() {
    local dir="$1"
    if [[ -d "$dir" ]]; then
        find "$dir" -type f 2>/dev/null | wc -l
    else
        echo "0"
    fi
}

# ── Restricted enumerations ────────────────────────────────────────────
DATASETS=(oops captaincook)
# "cinematic" is the pre-rename spelling of "baseline" (configs/setting_aliases.py);
# trees written before the rename still use it.
PROMPT_STYLES=(baseline cinematic anticipated)
V2V_MODELS=(ltx23 ltx25 wan22_vace cosmos3_super)
I2V_MODELS=(ltx23 ltx25 wan22)
ANT_MODELS=(ltx23)

# ── Section separator ──────────────────────────────────────────────────
separator() {
    echo "────────────────────────────────────────────────────────────────────────"
}

# ===========================================================================
# PART 1: Generation Outputs (output_dir)
#
# Structure:
#   i2v/{model}/{dataset}/*.mp4
#   v2v/{prompt_style}/{model}/{dataset}/*.mp4
#   anticipation/{prompt_style}/{model}/{dataset}/*.mp4
#   anticipation/state/{dataset}/*_state.json, *_keyframes.json
#   anticipation/textual/{dataset}/*_anticipation.json
# ===========================================================================

echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║                    GENERATION OUTPUTS                              ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo ""

# ── I2V: i2v/{model}/{dataset} ────────────────────────────────────────
I2V_DIR="$CACHE_ROOT/i2v"
if [[ -d "$I2V_DIR" ]]; then
    echo "┌─────────────────────────────────────────────────────────────────┐"
    echo "│  I2V Generation (run_generation.py)                            │"
    echo "│  Path: i2v/{model}/{dataset}/*.mp4                             │"
    echo "└─────────────────────────────────────────────────────────────────┘"
    printf "  %-16s" "Model \ Dataset"
    for ds in "${DATASETS[@]}"; do
        printf "  %-14s" "$ds"
    done
    printf "  %-10s\n" "TOTAL"
    separator

    for model in "${I2V_MODELS[@]}"; do
        model_dir="$I2V_DIR/$model"
        printf "  %-16s" "$model"
        model_total=0
        for ds in "${DATASETS[@]}"; do
            n=$(count_files "$model_dir/$ds")
            model_total=$((model_total + n))
            printf "  %-14s" "$n"
        done
        printf "  %-10s\n" "$model_total"
    done
    echo ""
else
    echo "  [i2v] — not found"
    echo ""
fi

# ── V2V: v2v/{prompt_style}/{model}/{dataset} ─────────────────────────
V2V_DIR="$CACHE_ROOT/v2v"
if [[ -d "$V2V_DIR" ]]; then
    echo "┌─────────────────────────────────────────────────────────────────┐"
    echo "│  V2V Generation (run_generation_v2v.py)                        │"
    echo "│  Path: v2v/{prompt_style}/{model}/{dataset}/*.mp4              │"
    echo "└─────────────────────────────────────────────────────────────────┘"

    for style in "${PROMPT_STYLES[@]}"; do
        style_dir="$V2V_DIR/$style"
        echo ""
        echo "  Prompt Style: $style"
        printf "    %-16s" "Model \ Dataset"
        for ds in "${DATASETS[@]}"; do
            printf "  %-14s" "$ds"
        done
        printf "  %-10s\n" "TOTAL"
        separator

        for model in "${V2V_MODELS[@]}"; do
            model_dir="$style_dir/$model"
            printf "    %-16s" "$model"
            model_total=0
            for ds in "${DATASETS[@]}"; do
                n=$(count_files "$model_dir/$ds")
                model_total=$((model_total + n))
                printf "  %-14s" "$n"
            done
            printf "  %-10s\n" "$model_total"
        done
    done
    echo ""
else
    echo "  [v2v] — not found"
    echo ""
fi

# ── Anticipation Video: anticipation/{prompt_style}/{model}/{dataset} ──
ANT_DIR="$CACHE_ROOT/anticipation"
if [[ -d "$ANT_DIR" ]]; then
    echo "┌─────────────────────────────────────────────────────────────────┐"
    echo "│  Anticipation Video Generation (run_generation_anticipation.py) │"
    echo "│  Path: anticipation/{prompt_style}/{model}/{dataset}/*.mp4     │"
    echo "└─────────────────────────────────────────────────────────────────┘"

    for style in "${PROMPT_STYLES[@]}"; do
        style_dir="$ANT_DIR/$style"
        # Skip styles that map to non-video subdirs
        [[ "$style" == "state" || "$style" == "textual" ]] && continue

        echo ""
        echo "  Prompt Style: $style"
        printf "    %-16s" "Model \ Dataset"
        for ds in "${DATASETS[@]}"; do
            printf "  %-14s" "$ds"
        done
        printf "  %-10s\n" "TOTAL"
        separator

        for model in "${ANT_MODELS[@]}"; do
            model_dir="$style_dir/$model"
            printf "    %-16s" "$model"
            model_total=0
            for ds in "${DATASETS[@]}"; do
                n=$(count_files "$model_dir/$ds")
                model_total=$((model_total + n))
                printf "  %-14s" "$n"
            done
            printf "  %-10s\n" "$model_total"
        done
    done
    echo ""

    # ── Anticipation State: anticipation/state/{dataset} ───────────────
    STATE_DIR="$ANT_DIR/state"
    if [[ -d "$STATE_DIR" ]]; then
        echo "┌─────────────────────────────────────────────────────────────────┐"
        echo "│  Context Compression (run_context_compression.py)              │"
        echo "│  Path: anticipation/state/{dataset}/*_{state,keyframes}.json   │"
        echo "└─────────────────────────────────────────────────────────────────┘"
        printf "  %-20s  %-14s  %-14s  %-10s\n" "Dataset" "State JSONs" "KF JSONs" "Total"
        separator
        for ds in "${DATASETS[@]}"; do
            ds_dir="$STATE_DIR/$ds"
            if [[ -d "$ds_dir" ]]; then
                n_state=$(find "$ds_dir" -maxdepth 1 -name "*_state.json" 2>/dev/null | wc -l)
                n_kf=$(find "$ds_dir" -maxdepth 1 -name "*_keyframes.json" 2>/dev/null | wc -l)
                n_total=$((n_state + n_kf))
            else
                n_state=0; n_kf=0; n_total=0
            fi
            printf "  %-20s  %-14s  %-14s  %-10s\n" "$ds" "$n_state" "$n_kf" "$n_total"
        done
        echo ""
    fi

    # ── Textual Anticipation: anticipation/textual/{dataset} ───────────
    TEXT_DIR="$ANT_DIR/textual"
    if [[ -d "$TEXT_DIR" ]]; then
        echo "┌─────────────────────────────────────────────────────────────────┐"
        echo "│  Textual Anticipation (run_textual_anticipation.py)            │"
        echo "│  Path: anticipation/textual/{dataset}/*_anticipation.json      │"
        echo "└─────────────────────────────────────────────────────────────────┘"
        printf "  %-20s  %-14s\n" "Dataset" "Files"
        separator
        for ds in "${DATASETS[@]}"; do
            ds_dir="$TEXT_DIR/$ds"
            if [[ -d "$ds_dir" ]]; then
                n=$(count_files "$ds_dir")
            else
                n=0
            fi
            printf "  %-20s  %-14s\n" "$ds" "$n"
        done
        echo ""
    fi
else
    echo "  [anticipation] — not found"
    echo ""
fi

# ===========================================================================
# PART 2: Evaluation Cache (cache_dir)
#
# Structure:
#   {dataset}/{video_id}/{tool}.json
#   {dataset}/{video_id}/depth_maps/*.npy
#   {dataset}/{video_id}/viz/{tool}/*.png
#
# The evaluation cache can be under the same root or a separate root.
# We check if the root has dataset dirs containing video_id subdirs with
# tool JSONs (evaluation pattern).
# ===========================================================================

# Tool steps that produce cache files
EVAL_TOOLS=(
    "vlm_discovery"
    "object_detector"
    "object_tracker"
    "depth_estimator"
    "boxer_3d_obbs"
    "vitpose_poses"
    "motion_estimator"
    "spatial_relation"
    "contact_detector"
    "scene_graph_builder"
    "material_classifier"
    "point_tracker"
    "optical_flow_estimator"
    "scene_flow_estimator"
    "clip_extractor"
    "scene_graph_builder_vlm"
    "frame_captioner"
    "video_captioner"
)

# Check if this cache root also contains evaluation data
has_eval_data=false
for ds in "${DATASETS[@]}"; do
    ds_dir="$CACHE_ROOT/$ds"
    if [[ -d "$ds_dir" ]]; then
        # Check for at least one video subdir with a tool JSON
        for vid_dir in "$ds_dir"/*/; do
            [[ -d "$vid_dir" ]] || continue
            if ls "$vid_dir"/*.json 1>/dev/null 2>&1; then
                has_eval_data=true
                break 2
            fi
        done
    fi
done

if $has_eval_data; then
    echo "╔══════════════════════════════════════════════════════════════════════╗"
    echo "║                    EVALUATION CACHE                                ║"
    echo "╚══════════════════════════════════════════════════════════════════════╝"
    echo ""
    echo "┌─────────────────────────────────────────────────────────────────┐"
    echo "│  Perception Pipeline (run_tools.py)                            │"
    echo "│  Path: {dataset}/{video_id}/{tool}.json                        │"
    echo "└─────────────────────────────────────────────────────────────────┘"
    echo ""

    # Count total video dirs per dataset
    printf "  %-20s  %-14s\n" "Dataset" "Video Dirs"
    separator
    for ds in "${DATASETS[@]}"; do
        ds_dir="$CACHE_ROOT/$ds"
        if [[ -d "$ds_dir" ]]; then
            n_vids=$(find "$ds_dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)
        else
            n_vids=0
        fi
        printf "  %-20s  %-14s\n" "$ds" "$n_vids"
    done
    echo ""

    # Per-tool completion counts
    echo "  Per-Tool Completion:"
    printf "    %-28s" "Tool \ Dataset"
    for ds in "${DATASETS[@]}"; do
        printf "  %-14s" "$ds"
    done
    printf "  %-10s\n" "TOTAL"
    separator

    for tool in "${EVAL_TOOLS[@]}"; do
        printf "    %-28s" "$tool"
        tool_total=0
        for ds in "${DATASETS[@]}"; do
            ds_dir="$CACHE_ROOT/$ds"
            if [[ -d "$ds_dir" ]]; then
                n=$(find "$ds_dir" -mindepth 2 -maxdepth 2 -name "${tool}.json" 2>/dev/null | wc -l)
            else
                n=0
            fi
            tool_total=$((tool_total + n))
            printf "  %-14s" "$n"
        done
        printf "  %-10s\n" "$tool_total"
    done
    echo ""
fi

# ===========================================================================
# PART 3: Manifests & other top-level files
# ===========================================================================
echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║                    MANIFEST & TOP-LEVEL FILES                      ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo ""

for f in "$CACHE_ROOT"/*.json; do
    [[ -f "$f" ]] || continue
    fname=$(basename "$f")
    n_entries="N/A"
    # Try to count array entries if it's a JSON array
    if command -v python3 &>/dev/null; then
        n_entries=$(python3 -c "
import json, sys
try:
    with open('$f') as fh:
        d = json.load(fh)
    if isinstance(d, list):
        print(len(d))
    else:
        print('(object)')
except:
    print('(error)')
" 2>/dev/null || echo "N/A")
    fi
    printf "  %-40s  entries: %s\n" "$fname" "$n_entries"
done
echo ""

# ===========================================================================
# PART 4: Overall recursive leaf directory scan
# ===========================================================================
echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║           ALL LEAF DIRECTORIES (no subdirectories)                 ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo ""
printf "  %-70s  %s\n" "LEAF DIRECTORY (relative to root)" "FILES"
separator

# A leaf directory is one that has no subdirectories
# Skip .chunks_* dirs (temporary intermediates from ongoing generation)
find "$CACHE_ROOT" -type d -not -name '.chunks_*' | while read -r dir; do
    # Skip if any ancestor is a .chunks_* directory
    case "$dir" in
        */.chunks_*) continue ;;
    esac
    # Check if this directory has any subdirectories (excluding .chunks_*)
    n_subdirs=$(find "$dir" -mindepth 1 -maxdepth 1 -type d -not -name '.chunks_*' 2>/dev/null | wc -l)
    if [[ "$n_subdirs" -eq 0 ]]; then
        n_files=$(find "$dir" -maxdepth 1 -type f 2>/dev/null | wc -l)
        if [[ "$n_files" -gt 0 ]]; then
            rel_path="${dir#$CACHE_ROOT/}"
            printf "  %-70s  %s\n" "$rel_path" "$n_files"
        fi
    fi
done

echo ""
echo "============================================================================"
echo "  Report complete."
echo "============================================================================"
