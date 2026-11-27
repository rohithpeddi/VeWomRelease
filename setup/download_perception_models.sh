#!/bin/bash
# =============================================================================
# Download Perception Tool Model Weights
# =============================================================================
# Downloads all perception model checkpoints.
#
# Most come from HuggingFace Hub; CoTracker3 from HF resolve, and ZeroMSF
# (scene flow) weights come from Google Drive (requires `pip install gdown`).
#
# Usage:
#   bash setup/download_perception_models.sh <MODEL_DIR>
#   bash setup/download_perception_models.sh /data/weights
#
# If MODEL_DIR is not provided, falls back to ./models.
# =============================================================================

set -e

# Priority: $1 arg > $MODEL_DIR env var > ./models
if [ -n "${1:-}" ]; then
    MODEL_DIR="$1"
elif [ -z "${MODEL_DIR:-}" ]; then
    MODEL_DIR="./models"
fi

echo "=== Downloading perception models to: $MODEL_DIR ==="
echo ""

echo "=== [1/9] Qwen2.5-VL-7B-Instruct (~14 GB) ==="
# Folder name matches the static VLM key 'qwen25_vl_7b' (see setup/download_vlms.sh).
hf download Qwen/Qwen2.5-VL-7B-Instruct \
    --local-dir "$MODEL_DIR/qwen25_vl_7b"
echo ""

echo "=== [2/9] SAM3 (~3 GB) ==="
hf download facebook/sam3 \
    --local-dir "$MODEL_DIR/sam3"
echo ""

echo "=== [3/9] DepthAnything V3 Metric-Large (~2 GB) ==="
hf download depth-anything/DA3METRIC-LARGE \
    --local-dir "$MODEL_DIR/da3metric-large"
echo ""

echo "=== [4/9] BoxerNet (~1 GB) ==="
hf download facebook/boxer \
    --local-dir "$MODEL_DIR/boxer"
# Normalize the checkpoint name to boxernet.ckpt
BOXER_PTH=$(find "$MODEL_DIR/boxer" -maxdepth 1 -name '*.ckpt' ! -name 'boxernet.ckpt' | head -1)
if [ -n "$BOXER_PTH" ]; then
    mv "$BOXER_PTH" "$MODEL_DIR/boxer/boxernet.ckpt"
    echo "  Renamed $(basename "$BOXER_PTH") → boxernet.ckpt"
fi
echo ""

echo "=== [5/9] VitPose-Plus-Huge (~1 GB) ==="
hf download usyd-community/vitpose-plus-huge \
    --local-dir "$MODEL_DIR/vitpose-plus-huge"
echo ""

echo "=== [6/9] MEMFOF-Tartan-T-TSKH (~600 MB) ==="
hf download egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH \
    --local-dir "$MODEL_DIR/memfof-tartan-t-tskh"
echo ""

echo "=== [7/9] CoTracker3 Offline (~200 MB) ==="
mkdir -p "$MODEL_DIR/cotracker3"
wget -O "$MODEL_DIR/cotracker3/scaled_offline.pth" \
    https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth
echo ""

echo "=== [8/9] CLIP ViT-L/14 (~1.7 GB) ==="
# Used by CLIPBackend (step 14) and LAIONAestheticBackend (step 16).
hf download openai/clip-vit-large-patch14 \
    --local-dir "$MODEL_DIR/clip-vit-l-14" \
    --exclude "flax_model.msgpack" \
    --exclude "tf_model.h5"
echo ""

echo "=== [9/10] V-JEPA 2 ViT-L (video embeddings, step 21, ~1.2 GB) ==="
# Used by VJEPA2Backend (step 21, phase 6) for windowed video-dynamics
# embeddings (scoring axis K + JEDi-style distribution metrics).
hf download facebook/vjepa2-vitl-fpc64-256 \
    --local-dir "$MODEL_DIR/vjepa2-vitl"
echo ""

echo "=== [10/10] ZeroMSF scene flow (repo + checkpoint, ~2 GB) ==="
# (a) Clone the (non-pip) zmsf repository with submodules.
if [ ! -d "$MODEL_DIR/zero-msf/.git" ]; then
    git clone --recurse-submodules https://github.com/NVlabs/zero-msf.git \
        "$MODEL_DIR/zero-msf"
fi
# (b) Download the Lightning checkpoint from Google Drive (needs `pip install gdown`).
mkdir -p "$MODEL_DIR/zero-msf/checkpoints"
ZMSF_CKPT="$MODEL_DIR/zero-msf/checkpoints/zmsf_shift+dynamicreplica+vkitti+kubric+pointodyssey+spring_adap_241106_last.ckpt"
if [ ! -f "$ZMSF_CKPT" ]; then
    echo "Downloading ZeroMSF checkpoint folder from Google Drive via gdown..."
    if ! command -v gdown &> /dev/null; then
        echo "  gdown not found — installing via pip..."
        pip install gdown>=5.0.0
    fi
    gdown --folder "https://drive.google.com/drive/folders/1hnTlB8WYgF5jWlvX1mXgXG1Y4f-9Q2E7" \
        -O "$MODEL_DIR/zero-msf/checkpoints" || \
        echo "  [!] gdown failed — download the checkpoint manually into $MODEL_DIR/zero-msf/checkpoints/"
fi
echo ""

echo "=== [VBench 1/3] DINOv2-base (subject consistency, ~350 MB) ==="
# Proxy backbone for VBench subject-consistency (D2: proxy only — DINOv2
# substitutes the original DINO ViT-B/16).
hf download facebook/dinov2-base \
    --local-dir "$MODEL_DIR/dinov2"
echo ""

echo "=== [VBench 2/3] CLIP ViT-L/14 + LAION aesthetic head (aesthetic quality, ~1.7 GB) ==="
# The LAION 'improved aesthetic predictor' MLP head runs on CLIP ViT-L/14
# (768-d) features — dimensionally distinct from our ViT-H/14 cache — so we
# fetch a dedicated ViT-L/14 plus the aesthetic head.
hf download openai/clip-vit-large-patch14 \
    --local-dir "$MODEL_DIR/clip-vit-l-14" \
    --exclude "flax_model.msgpack" \
    --exclude "tf_model.h5"
mkdir -p "$MODEL_DIR/aesthetic"
AES_CKPT="$MODEL_DIR/aesthetic/sac+logos+ava1-l14-linearMSE.pth"
if [ ! -f "$AES_CKPT" ]; then
    wget -O "$AES_CKPT" \
        https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac+logos+ava1-l14-linearMSE.pth || \
        echo "  [!] aesthetic head download failed — aesthetic_quality will be skipped until present at $AES_CKPT"
fi
echo ""

echo "=== [VBench 3/3] ViCLIP (temporal style / overall, REQUIRED for step 17) ==="
# ViCLIP needs two things: the Python loader module (get_viclip / get_tokenizer)
# and the ViCLIP-L checkpoint (~1 GB).
VICLIP_DIR="$MODEL_DIR/viclip"
mkdir -p "$VICLIP_DIR"

# Step A: Get the loader module from VBench's vendored third_party copy.
if [ -f "$VICLIP_DIR/viclip.py" ] || [ -f "$VICLIP_DIR/__init__.py" ]; then
    echo "  ViCLIP loader module already present — skipping."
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
        find "$VBENCH_TMP" -path "*/ViCLIP/*.py" -exec cp {} "$VICLIP_DIR/" \;
    fi
    rm -rf "$VBENCH_TMP"
fi

# Step B: Download the ViCLIP-L checkpoint.
VICLIP_CKPT="$VICLIP_DIR/ViCLIP-L_InternVid-FLT-10M.pth"
if [ -f "$VICLIP_CKPT" ]; then
    echo "  ViCLIP checkpoint already present — skipping."
else
    echo "  Downloading ViCLIP-L checkpoint (~1 GB)..."
    wget -q --show-progress -O "$VICLIP_CKPT" \
        "https://huggingface.co/OpenGVLab/ViCLIP/resolve/main/ViCLIP-L_InternVid-FLT-10M.pth" 2>/dev/null || \
    wget -q --show-progress -O "$VICLIP_CKPT" \
        "https://huggingface.co/OpenGVLab/VBench_Used_Models/resolve/main/ViCLIP-L_InternVid-FLT-10M.pth" 2>/dev/null || {
        echo "  [!] ViCLIP checkpoint download failed. Download manually from:"
        echo "        https://huggingface.co/OpenGVLab/ViCLIP"
        echo "      and place at: $VICLIP_CKPT"
        rm -f "$VICLIP_CKPT"
    }
fi
echo ""

echo "=== All perception models downloaded successfully! ==="
echo "Total: ~30 GB (incl. VBench backbones)"

