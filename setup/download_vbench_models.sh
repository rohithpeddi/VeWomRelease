#!/bin/bash
# =============================================================================
# Download VBench Model Weights
# =============================================================================
# Downloads the VBench-specific model weights (steps 15–19) that are NOT
# already covered by download_perception_models.sh's base steps 1–14.
#
# This script reads model_dir from the active config so weights land in the
# same directory used by all backends.
#
# Models downloaded:
#   1. DINOv2-base           → <MODEL_DIR>/dinov2            (~350 MB)
#   2. CLIP ViT-L/14         → <MODEL_DIR>/clip-vit-l-14     (~1.7 GB)
#   3. LAION aesthetic head   → <MODEL_DIR>/aesthetic/        (~3 MB)
#   4. ViCLIP (InternVideo)  → <MODEL_DIR>/viclip            (~1 GB)
#   5. pyiqa (MUSIQ)         → installed via pip (auto-caches weights)
#
# Usage:
#   bash setup/download_vbench_models.sh                       # uses config model_dir
#   bash setup/download_vbench_models.sh /path/to/weights  # explicit path
#
# Prerequisites:
#   - conda activate vewom_eval
#   - pip install pyiqa  (if not already installed)
#   - huggingface-cli login  (if ViCLIP requires auth)
# =============================================================================

set -e

# ── Resolve MODEL_DIR ───────────────────────────────────────────────────────
# Priority: $1 arg > $MODEL_DIR env var > config model_dir > ./models
if [ -n "${1:-}" ]; then
    MODEL_DIR="$1"
elif [ -z "${MODEL_DIR:-}" ]; then
    # Try to read model_dir from the config
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

    # Check common config files in priority order
    for cfg in "$PROJECT_ROOT/configs/evaluation/evaluation_utd.yaml" \
               "$PROJECT_ROOT/configs/evaluation/evaluation_pragya.yaml" \
               "$PROJECT_ROOT/configs/generation/generation_utd.yaml" \
               "$PROJECT_ROOT/configs/generation/generation.yaml"; do
        if [ -f "$cfg" ]; then
            # Extract model_dir from YAML (handles quoted and unquoted values)
            PARSED_DIR=$(grep -m1 '^model_dir:' "$cfg" | sed 's/^model_dir:[[:space:]]*//' | tr -d '"' | tr -d "'")
            if [ -n "$PARSED_DIR" ]; then
                MODEL_DIR="$PARSED_DIR"
                echo "Resolved model_dir from $cfg: $MODEL_DIR"
                break
            fi
        fi
    done

    # Final fallback
    if [ -z "${MODEL_DIR:-}" ]; then
        MODEL_DIR="./models"
    fi
fi

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  Downloading VBench Model Weights"
echo "  Target: $MODEL_DIR"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# ── Helper: check if hf CLI is available ────────────────────────────────────
if ! command -v hf &> /dev/null; then
    echo "[ERROR] 'hf' CLI not found."
    echo "Install with: pip install huggingface_hub[cli]"
    exit 1
fi

# ── 1. DINOv2-base (~350 MB) ───────────────────────────────────────────────
echo "=== [1/5] DINOv2-base (subject consistency, ~350 MB) ==="
TARGET="$MODEL_DIR/dinov2"
if [ -f "$TARGET/config.json" ]; then
    echo "  Already present at $TARGET — skipping."
else
    hf download facebook/dinov2-base \
        --local-dir "$TARGET"
fi
echo ""

# ── 2. CLIP ViT-L/14 (~1.7 GB) ────────────────────────────────────────────
echo "=== [2/5] CLIP ViT-L/14 (aesthetic quality backbone, ~1.7 GB) ==="
TARGET="$MODEL_DIR/clip-vit-l-14"
if [ -f "$TARGET/config.json" ]; then
    echo "  Already present at $TARGET — skipping."
else
    hf download openai/clip-vit-large-patch14 \
        --local-dir "$TARGET" \
        --exclude "flax_model.msgpack" \
        --exclude "tf_model.h5" || {
        echo "  [!] CLIP ViT-L/14 download failed. Try manually:"
        echo "      hf download openai/clip-vit-large-patch14 --local-dir $TARGET"
    }
fi
echo ""

# ── 3. LAION Aesthetic Head (~3 MB) ────────────────────────────────────────
echo "=== [3/5] LAION Aesthetic Head (sac+logos+ava1-l14-linearMSE.pth, ~3 MB) ==="
mkdir -p "$MODEL_DIR/aesthetic"
AES_CKPT="$MODEL_DIR/aesthetic/sac+logos+ava1-l14-linearMSE.pth"
if [ -f "$AES_CKPT" ]; then
    echo "  Already present at $AES_CKPT — skipping."
else
    wget -q --show-progress -O "$AES_CKPT" \
        "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac+logos+ava1-l14-linearMSE.pth"
    echo "  Downloaded → $AES_CKPT"
fi
echo ""

# ── 4. ViCLIP (InternVideo, ~1 GB) ────────────────────────────────────────
echo "=== [4/5] ViCLIP — InternVideo (video-text alignment, ~1 GB) ==="
VICLIP_DIR="$MODEL_DIR/viclip"
mkdir -p "$VICLIP_DIR"

# Step A: Get the ViCLIP Python loader (get_viclip / get_tokenizer)
# from VBench's vendored third_party copy.
if [ -f "$VICLIP_DIR/viclip.py" ] || [ -f "$VICLIP_DIR/__init__.py" ]; then
    echo "  ViCLIP loader module already present — skipping clone."
else
    echo "  Cloning VBench repo to extract ViCLIP loader..."
    VBENCH_TMP="/tmp/vbench_$$"
    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/Vchitect/VBench.git "$VBENCH_TMP" 2>/dev/null || \
        git clone --depth 1 https://github.com/Vchitect/VBench.git "$VBENCH_TMP"
    (cd "$VBENCH_TMP" && git sparse-checkout set vbench/third_party/ViCLIP 2>/dev/null || true)

    if [ -d "$VBENCH_TMP/vbench/third_party/ViCLIP" ]; then
        cp -r "$VBENCH_TMP/vbench/third_party/ViCLIP/"* "$VICLIP_DIR/"
        echo "  Copied ViCLIP loader → $VICLIP_DIR"
    else
        echo "  [!] Could not find vbench/third_party/ViCLIP in the cloned repo."
        echo "      Copying the entire repo and extracting manually..."
        if [ -d "$VBENCH_TMP/vbench" ]; then
            find "$VBENCH_TMP" -path "*/ViCLIP/*.py" -exec cp {} "$VICLIP_DIR/" \;
        fi
    fi
    rm -rf "$VBENCH_TMP"
fi

# Step B: Download the ViCLIP-L checkpoint (~1 GB).
# The checkpoint is in the ungated OpenGVLab/VBench_Used_Models repo.
VICLIP_CKPT="$VICLIP_DIR/ViCLIP-L_InternVid-FLT-10M.pth"
if [ -f "$VICLIP_CKPT" ]; then
    echo "  ViCLIP checkpoint already present — skipping download."
else
    echo "  Downloading ViCLIP-L checkpoint (~1 GB)..."
    wget -q --show-progress -O "$VICLIP_CKPT" \
        "https://huggingface.co/OpenGVLab/ViCLIP/resolve/main/ViCLIP-L_InternVid-FLT-10M.pth" 2>/dev/null || \
    wget -q --show-progress -O "$VICLIP_CKPT" \
        "https://huggingface.co/OpenGVLab/VBench_Used_Models/resolve/main/ViCLIP-L_InternVid-FLT-10M.pth" 2>/dev/null || {
        echo "  [!] ViCLIP checkpoint download failed."
        echo "      Download manually from:"
        echo "        https://huggingface.co/OpenGVLab/ViCLIP"
        echo "      and place at: $VICLIP_CKPT"
        rm -f "$VICLIP_CKPT"  # remove partial
    }
    if [ -f "$VICLIP_CKPT" ]; then
        echo "  Downloaded → $VICLIP_CKPT"
    fi
fi
echo ""

# ── 5. MUSIQ via pyiqa ────────────────────────────────────────────────────
echo "=== [5/5] MUSIQ (imaging quality via pyiqa) ==="
if python -c "import pyiqa" 2>/dev/null; then
    echo "  pyiqa already installed."
    echo "  (MUSIQ weights auto-download to ~/.cache on first use)"
else
    echo "  Installing pyiqa..."
    pip install pyiqa>=0.1.10
fi
echo ""

# ── Summary ────────────────────────────────────────────────────────────────
echo "═══════════════════════════════════════════════════════════════"
echo "  VBench Model Download Summary"
echo "═══════════════════════════════════════════════════════════════"
echo ""

_check() {
    if [ -e "$1" ]; then
        echo "  ✅ $2"
    else
        echo "  ❌ $2  (missing: $1)"
    fi
}

_check "$MODEL_DIR/dinov2/config.json"                              "DINOv2-base"
_check "$MODEL_DIR/clip-vit-l-14/config.json"                      "CLIP ViT-L/14"
_check "$MODEL_DIR/aesthetic/sac+logos+ava1-l14-linearMSE.pth"     "LAION Aesthetic Head"
_check "$MODEL_DIR/viclip"                                          "ViCLIP directory"
python -c "import pyiqa" 2>/dev/null && echo "  ✅ pyiqa (MUSIQ)" || echo "  ❌ pyiqa (MUSIQ)"

echo ""
echo "  Notes:"
echo "  • MUSIQ weights auto-download to ~/.cache/pyiqa on first run."
echo "  • ViCLIP may require manual setup — see messages above."
echo "  • Run: python -m evaluation.run_tools --steps 15,16,17,18,19 --smoke-test"
echo "    to verify all VBench steps work end-to-end."
echo ""
echo "═══════════════════════════════════════════════════════════════"
