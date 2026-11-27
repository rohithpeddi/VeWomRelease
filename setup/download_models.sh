#!/bin/bash
# =============================================================================
# Download All Models
# =============================================================================
# Downloads all 10 models to a local directory.
# Requires: pip install huggingface_hub (provides the `hf` CLI)
#
# Usage:
#   bash setup/download_models.sh <MODEL_DIR>
#   bash setup/download_models.sh /data/weights
#
# If MODEL_DIR is not provided, reads from configs/generation/generation.yaml,
# then falls back to ./models.
#
# Set HF_TOKEN for gated models (FLUX.2-dev):
#   export HF_TOKEN="<your_hf_token>"
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Priority: $1 arg > $MODEL_DIR env var > configs/generation/generation.yaml > ./models
if [ -n "${1:-}" ]; then
    MODEL_DIR="$1"
elif [ -n "${MODEL_DIR:-}" ]; then
    MODEL_DIR="${MODEL_DIR}"
else
    MODEL_DIR="$(python3 -c "
import yaml, pathlib
p = pathlib.Path('${PROJECT_ROOT}/configs/generation/generation.yaml')
if p.exists():
    cfg = yaml.safe_load(p.read_text())
    print(cfg['model_dir'])
else:
    print('./models')
" 2>/dev/null || echo './models')"
fi

# Resolve relative paths against project root
if [[ "${MODEL_DIR}" != /* ]]; then
    MODEL_DIR="${PROJECT_ROOT}/${MODEL_DIR}"
fi

echo "============================================"
echo "  Downloading models to: ${MODEL_DIR}"
echo "============================================"

# Helper: skip download if local dir already has files
download_if_missing() {
    local label="$1"
    local local_dir="$2"
    shift 2
    if [ -d "${local_dir}" ] && [ "$(ls -A "${local_dir}" 2>/dev/null)" ]; then
        echo ""
        echo "${label} SKIPPED (already exists: ${local_dir})"
        return 0
    fi
    echo ""
    echo "${label}"
    "$@"
}

# --- 1. Qwen3.6-35B-A3B (Vision-Language MoE, ~70GB) ---
# Folder name matches the static key 'qwen36' (see setup/download_vlms.sh).
download_if_missing "[1/10] Downloading Qwen3.6-35B-A3B..." \
    "${MODEL_DIR}/qwen36" \
    hf download Qwen/Qwen3.6-35B-A3B \
        --local-dir "${MODEL_DIR}/qwen36"

# --- 2. Wan2.2-Distill-Loras (LoRA weights, ~500MB) ---
download_if_missing "[2/10] Downloading Wan2.2-Distill-Loras..." \
    "${MODEL_DIR}/Wan2.2-Distill-Loras" \
    hf download lightx2v/Wan2.2-Distill-Loras \
        --local-dir "${MODEL_DIR}/Wan2.2-Distill-Loras"

# --- 3. Wan2.2-I2V-A14B-Diffusers (Image-to-Video MoE, ~55GB) ---
download_if_missing "[3/10] Downloading Wan2.2-I2V-A14B-Diffusers..." \
    "${MODEL_DIR}/Wan2.2-I2V-A14B" \
    hf download Wan-AI/Wan2.2-I2V-A14B-Diffusers \
        --local-dir "${MODEL_DIR}/Wan2.2-I2V-A14B"

# --- 4. LTX-2.3 (Audio-Video DiT, ~44GB) ---
download_if_missing "[4/10] Downloading LTX-2.3..." \
    "${MODEL_DIR}/LTX-2.3" \
    hf download Lightricks/LTX-2.3 \
        --local-dir "${MODEL_DIR}/LTX-2.3"

# --- 5. LTX-2.3-GGUF (Quantized, ~6-12GB per quant) ---
download_if_missing "[5/10] Downloading LTX-2.3-GGUF (Q4_K_M)..." \
    "${MODEL_DIR}/LTX-2.3-GGUF" \
    hf download unsloth/LTX-2.3-GGUF \
        ltx-2.3-22b-dev-Q4_K_M.gguf \
        vae/ltx-2.3-22b-dev_video_vae.safetensors \
        vae/ltx-2.3-22b-dev_audio_vae.safetensors \
        text_encoders/ltx-2.3-22b-dev_embeddings_connectors.safetensors \
        --local-dir "${MODEL_DIR}/LTX-2.3-GGUF"

# Download the distilled LoRA from LTX-2.3 for the GGUF workflow
download_if_missing "[5b/10] Downloading LTX-2.3-extras..." \
    "${MODEL_DIR}/LTX-2.3-extras" \
    hf download Lightricks/LTX-2.3 \
        ltx-2.3-22b-distilled-lora-384.safetensors \
        ltx-2.3-spatial-upscaler-x2-1.0.safetensors \
        --local-dir "${MODEL_DIR}/LTX-2.3-extras"

# Download text encoder GGUF for the workflow
download_if_missing "[5c/10] Downloading gemma-3-12b-GGUF..." \
    "${MODEL_DIR}/gemma-3-12b-GGUF" \
    hf download unsloth/gemma-3-12b-it-qat-GGUF \
        gemma-3-12b-it-qat-UD-Q4_K_XL.gguf \
        mmproj-BF16.gguf \
        --local-dir "${MODEL_DIR}/gemma-3-12b-GGUF"

# --- 6. FLUX.2-dev (Image Gen/Edit, ~64GB) ---
echo ""
echo "[6/10] Downloading FLUX.2-dev..."
echo "  NOTE: Requires HF token and license acceptance."
echo "  Visit: https://huggingface.co/black-forest-labs/FLUX.2-dev"
if [ -d "${MODEL_DIR}/FLUX.2-dev" ] && [ "$(ls -A "${MODEL_DIR}/FLUX.2-dev" 2>/dev/null)" ]; then
    echo "  SKIPPED (already exists: ${MODEL_DIR}/FLUX.2-dev)"
elif [ -n "${HF_TOKEN:-}" ]; then
    hf download black-forest-labs/FLUX.2-dev \
        --local-dir "${MODEL_DIR}/FLUX.2-dev" \
        --token "${HF_TOKEN}"
else
    echo "  SKIPPED: Set HF_TOKEN to download. (export HF_TOKEN=<your_hf_token>)"
fi

# --- 7. Qwen-Image-Edit-2511 (Image Editing, ~28GB) ---
download_if_missing "[7/10] Downloading Qwen-Image-Edit-2511..." \
    "${MODEL_DIR}/Qwen-Image-Edit-2511" \
    hf download Qwen/Qwen-Image-Edit-2511 \
        --local-dir "${MODEL_DIR}/Qwen-Image-Edit-2511"

# --- 8. CogView4-6B (Text-to-Image, ~12GB) ---
download_if_missing "[8/10] Downloading CogView4-6B..." \
    "${MODEL_DIR}/CogView4-6B" \
    hf download zai-org/CogView4-6B \
        --local-dir "${MODEL_DIR}/CogView4-6B"

# --- 9. Kimi-K2.6 (Native Agentic MoE, 1T Params) ---
download_if_missing "[9/10] Downloading Kimi-K2.6..." \
    "${MODEL_DIR}/Kimi-K2.6" \
    hf download moonshotai/Kimi-K2.6 \
        --local-dir "${MODEL_DIR}/Kimi-K2.6"

# --- 9b. LTX-2.5 (Audio-Video DiT, dev pack, ~70GB, GATED) ---
# Selective download (~70.1 GB total: transformer ~44 GB + Gemma-4
# encoder ~24 GB + video/audio VAEs ~2 GB). Comfy/int8/NVFP4/
# distilled/lora variants are deliberately skipped. GATED (LTX-2
# Community License): accept on
# https://huggingface.co/Lightricks/LTX-2.5 then export HF_TOKEN —
# the hf CLI reads it from the ENVIRONMENT (never passed as an
# argument, keeping it out of process listings).
# Always reruns `hf download` (idempotent + resumes partial shards).
echo ""
echo "[9b/10] Downloading LTX-2.5 dev pack (~70GB, resumable)..."
if [ -z "${HF_TOKEN:-}" ]; then
    echo "  SKIPPED: LTX-2.5 is gated — accept the license and set"
    echo "  HF_TOKEN. (export HF_TOKEN=<your_hf_token>)"
else
    FREE_GB=$(df -Pk "${MODEL_DIR}" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
    if [ -n "${FREE_GB}" ] && [ "${FREE_GB}" -lt 80 ] && \
            [ ! -f "${MODEL_DIR}/ltx25/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors" ]; then
        echo "  SKIPPED: only ${FREE_GB} GB free (need ~80 GB for the"
        echo "  70 GB pack + partial-download/cache overhead)."
    else
        hf download Lightricks/LTX-2.5 \
            diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors \
            text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
            vae/ltx-2.5-video-vae-bf16.safetensors \
            vae/ltx-2.5-audio-vae-bf16.safetensors \
            --local-dir "${MODEL_DIR}/ltx25"
    fi
fi

# --- 10. Cosmos3-Super (Omnimodal World Model, ~133GB!) ---
# WARNING: very large download — needs ~140 GB free (incl. hf
# .incomplete overhead). Unlike the entries above, this ALWAYS reruns
# `hf download` (it is idempotent and resumes partial shards): the
# skip-if-nonempty guard would mark an interrupted 133 GB download as
# permanently complete.
# Folder name matches the static key 'cosmos3_super' (repo convention).
echo ""
echo "[10/10] Downloading Cosmos3-Super (~133GB, resumable)..."
FREE_GB=$(df -Pk "${MODEL_DIR}" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
if [ -n "${FREE_GB}" ] && [ "${FREE_GB}" -lt 140 ] && \
        [ ! -d "${MODEL_DIR}/cosmos3_super/transformer" ]; then
    echo "  SKIPPED: only ${FREE_GB} GB free (need ~140 GB)."
else
    hf download nvidia/Cosmos3-Super \
        --local-dir "${MODEL_DIR}/cosmos3_super"
fi

echo ""
echo "============================================"
echo "  All downloads complete!"
echo "  Models saved to: ${MODEL_DIR}"
echo "============================================"
echo ""
echo "Total disk space used:"
du -sh "${MODEL_DIR}" 2>/dev/null || echo "  (du not available)"
