# Generation Environment Setup (CUDA 12.6)

Installation guide for the **`vewom_gen`** conda environment — covers 6 models with Python wrappers
in `models/vid_gen/` and `models/vlms/`, plus optional workflows: LTX-2.3, LightX2V (Wan2.2-Distill-Loras),
vLLM-Omni (DiT serving), and ComfyUI (LTX-2.3-GGUF).

> **Alternative:** for the V2V pipelines you can instead use the two dedicated
> environments (`vewom_wan` / `vewom_ltx`) — see [INSTALL_GEN_SEPARATE.md](INSTALL_GEN_SEPARATE.md).

> **Target stack:** Python 3.12 · PyTorch 2.8.0 · CUDA 12.6 · transformers 4.51.3

---

## 1. Create Environment

```bash
# 1a. Create conda env
conda create -n vewom_gen python=3.12 pip -y
conda activate vewom_gen

# 1b. System libraries
conda install -c conda-forge ffmpeg=6.1 libsndfile -y

# 1c. PyTorch (CUDA 12.6)
# Pinned to 2.8.0 — maximum version satisfying LightX2V (<=2.8.0)
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu126

# 1d. TorchAO (quantization — must match torch version)
# torchao 0.10.0 = torch 2.8, provides Int4WeightOnlyConfig
# needed by diffusers/transformers
pip install torchao==0.10.0+cu126 --index-url https://download.pytorch.org/whl/cu126

# 1e. All pip dependencies (unified — covers all 6 models + LightX2V)
pip install -r setup/requirements_gen.txt

# 1f. Diffusers from source (REQUIRED for latest pipeline classes)
# --no-deps prevents it from upgrading huggingface-hub past the <1.0
# ceiling required by transformers==4.51.3
pip install git+https://github.com/huggingface/diffusers.git --no-deps
```

> **Why diffusers from source?** Pipeline classes `Flux2Pipeline`, `QwenImageEditPlusPipeline`,
> `CogView4Pipeline`, `WanImageToVideoPipeline`, and `WanVACEPipeline` (V2V) are not yet in a
> stable PyPI release.

> **Why PyTorch 2.8.0?** LightX2V requires `torch<=2.8.0`. The latest stable PyTorch is 2.11.0.
> Version 2.8.0 is the maximum satisfying all model constraints, and its matching
> `torchao==0.10.0` provides `Int4WeightOnlyConfig` needed by diffusers/transformers.

> **Why CUDA 12.6?** All 6 core models work with any CUDA 12.x. CUDA 12.6 was chosen because
> PyTorch 2.8.0 has official `cu126` wheels and LTX-2.3 (in its own venv) requires >12.7.
> vLLM-Omni installs cleanly via pip on any CUDA 12.x.

---

## 2. Configure Paths

Edit your generation config (e.g. `configs/generation/generation_pragya.yaml` or
`configs/generation/generation_utd.yaml`) to point to your local model weights directory:

```yaml
# configs/generation/<your_config>.yaml
model_dir: "/data/weights"      # ← set to your download directory
output_dir: "./outputs"
```

Every model wrapper resolves its checkpoint path from the active config via
`resolve_model_path()` (`model_dir` + the `local_dir` from
`configs/all_models/<key>.yaml`; when `local_dir` is unset, the model **key**
itself is the folder name). If `model_dir` is not set correctly, all models
will fail with `FileNotFoundError`.

> **Per-backbone environments:** For newer models with conflicting pins (Cosmos3-Super, LTX-2.5, Wan VACE, LTX-2.3), see **[INSTALL_GEN_SEPARATE.md](INSTALL_GEN_SEPARATE.md)** (`vewom_cosmos`, `vewom_ltx25`, `vewom_wan`, `vewom_ltx`).
>
> **Auto-detection:** When the `vewom_gen` conda env is active (or
> `VEWOM_ENV=generation` is set), the loader falls back to an optional user-created
> `configs/generation/generation.yaml` (not committed; the repository ships
> `configs/generation/generation_pragya.yaml` and `configs/generation/generation_utd.yaml`
> plus model-specific child configs). Most scripts take the config as a positional
> argument or `--config` flag
> (e.g. `python scripts/run_generation.py configs/generation/generation_pragya.yaml`).
> See `configs/__init__.py` for details.

---

## 3. Flash Attention

Prebuilt `flash-attn` wheels are compiled against a specific PyTorch ABI. If the wheel's
ABI doesn't match your environment, you get `undefined symbol` errors at import time.
**Building from source is the only reliable method.**

### Install (Build from Source)

```bash
conda activate vewom_gen

# Build dependencies
pip install packaging psutil ninja

# Build flash-attn against YOUR PyTorch (CUDA 12.6 + torch 2.8.0)
MAX_JOBS=4 pip install flash-attn --no-build-isolation
```

### Verify

```bash
python -c "import flash_attn; print(f'flash-attn {flash_attn.__version__} OK')"
```

---

## 4. FLUX.2-dev — Gated Model Setup

FLUX.2-dev is a **gated model**. Before downloading or running, you must:

1. **Accept the license** at https://huggingface.co/black-forest-labs/FLUX.2-dev
2. **Export your HuggingFace token:**
   ```bash
   export HF_TOKEN=<your_hf_token>
   ```

Without `HF_TOKEN`, the download script will **silently skip** FLUX.2-dev.

The wrapper uses `Flux2Pipeline` from diffusers (installed from source in Step 1).
An optional **4-bit quantized variant** (`diffusers/FLUX.2-dev-bnb-4bit`) is available
for consumer GPUs (RTX 4090/5090):

```python
from models import Flux2Model
model = Flux2Model(use_4bit=True)  # ~16 GB VRAM
```

> **Note:** The 4-bit variant requires `bitsandbytes`:
> ```bash
> pip install bitsandbytes
> ```

---

## 5. Wan2.2 Native Codebase (Optional — Multi-GPU FSDP)

The diffusers `Wan22I2VModel` wrapper works for single-GPU inference.
For **multi-GPU generation** with FSDP, clone the official Wan2.2 repo:

```bash
git clone https://github.com/Wan-Video/Wan2.2.git
```
Usage examples:
```bash
# Single GPU (with CPU offloading):
python Wan2.2/generate.py --task i2v-A14B --size 1280*720 \
    --ckpt_dir /data/weights/Wan2.2-I2V-A14B \
    --offload_model True --convert_model_dtype \
    --image /path/to/input.png --prompt "A cinematic scene"

# Multi-GPU (8× A100):
torchrun --nproc_per_node=8 Wan2.2/generate.py --task i2v-A14B \
    --size 1280*720 --ckpt_dir /data/weights/Wan2.2-I2V-A14B \
    --dit_fsdp --t5_fsdp --ulysses_size 8 \
    --image /path/to/input.png --prompt "A cinematic scene"
```

---

## 6. LTX-2.3 Native Pipeline (Optional — Separate venv)

LTX-2.3 uses its own `uv`-managed virtual environment because it requires
**CUDA > 12.7** and **PyTorch ~2.7** — incompatible with the `vewom_gen` env.

> **This is completely independent of `vewom_gen`.** LTX-2.3 is NOT in `requirements_gen.txt`.

**Prerequisite:** Install [uv](https://docs.astral.sh/uv/) (Rust-based package manager):
```bash
pip install uv
# or: curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone and sync:
```bash
git clone https://github.com/Lightricks/LTX-2.git
cd LTX-2 && uv sync && source .venv/bin/activate
```

> **Requirements:** Python ≥ 3.12, CUDA > 12.7, PyTorch ~= 2.7

**Download the Gemma 3 text encoder** (gated model — requires `HF_TOKEN`):

```bash
export HF_TOKEN=<your_hf_token>
hf download google/gemma-3-12b-it-qat-q4_0-unquantized \
    --local-dir /data/weights/gemma-3-12b-it-qat-q4_0-unquantized
```

Set paths and run:
```bash
export CKPT=/data/weights/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors
export LORA=/data/weights/LTX-2.3/ltx-2.3-22b-distilled-lora-384-1.1.safetensors
export UPSCALER=/data/weights/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors
export GEMMA=/data/weights/gemma-3-12b-it-qat-q4_0-unquantized

# Text-to-Video — Distilled (fastest, ~10 s on H100):
python -m ltx_pipelines.distilled \
    --distilled-checkpoint-path $CKPT \
    --spatial-upsampler-path $UPSCALER \
    --gemma-root $GEMMA \
    --prompt "A calm ocean scene at sunset" \
    --height 512 --width 768 --num-frames 97 --seed 42 \
    --output-path outputs/ltx23_ocean.mp4

# Image-to-Video (condition on a starting frame):
python -m ltx_pipelines.ti2vid_two_stages \
    --checkpoint-path $CKPT \
    --distilled-lora $LORA 0.8 \
    --spatial-upsampler-path $UPSCALER \
    --gemma-root $GEMMA \
    --prompt "Camera slowly zooms into the scene" \
    --image /path/to/input.png 0 1.0 \
    --height 512 --width 768 --num-frames 97 --seed 42 \
    --output-path outputs/ltx23_i2v.mp4
```

> **Tips:**
> - `num_frames` must be `8k + 1` (e.g. 9, 17, 25, …, 97, 161, 257).
> - Width and height must be divisible by 32; best quality under 720 × 1280.
> - Use `ltx_pipelines.distilled` for fast iteration.
> - Use `ltx_pipelines.ti2vid_two_stages` for production quality.
> - Add `--quantization fp8-cast` to halve VRAM usage.
> - Run `python -m ltx_pipelines.<module> --help` for all options.
>
> **Available pipeline modules:**
> | Module | Best for |
> |--------|----------|
> | `distilled` | Fastest inference (8 steps stage 1, 4 steps stage 2) |
> | `ti2vid_two_stages` | Production quality (recommended) |
> | `ti2vid_two_stages_hq` | Same as above, res_2s sampler |
> | `ti2vid_one_stage` | Quick prototyping (no upsampling) |
> | `ic_lora` | Video-to-video transformations |
> | `a2vid_two_stage` | Audio-driven video generation |

---

## 7. LightX2V — Wan2.2-Distill-Loras (Optional)

Distillation LoRAs that accelerate Wan2.2 inference via step reduction.

```bash
git clone https://github.com/ModelTC/LightX2V.git
cd LightX2V && pip install -e . && cd ..
```

> **No `pip install -r requirements.txt` needed** — all LightX2V core dependencies
> (`scipy`, `loguru`, `torchao`, `packaging`, `ninja`) are already in `requirements_gen.txt`.

---

## 8. ComfyUI — LTX-2.3-GGUF (Optional)

```bash
git clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI && pip install -r requirements.txt
cd custom_nodes
git clone https://github.com/city96/ComfyUI-GGUF.git
cd ComfyUI-GGUF && pip install -r requirements.txt && cd ..
git clone https://github.com/kijai/ComfyUI-KJNodes.git
cd ComfyUI-KJNodes && pip install -r requirements.txt && cd ../..
```

---

## 9. vLLM-Omni — DiT Serving (--no-deps Install)

[vLLM-Omni](https://github.com/vllm-project/vllm-omni) extends vLLM for diffusion
transformer serving with Cache-DiT acceleration.

> **Why `--no-deps`?** vLLM-Omni depends on `cache-dit`, which requires
> `transformers>=4.55.2`. This conflicts with our `transformers==4.51.3` pin
> (required by Wan2.2's `<=4.51.3` ceiling). Using `--no-deps` bypasses the
> resolver conflict. At runtime, `cache-dit` works fine with 4.51.3.

```bash
conda activate vewom_gen

# 1. Install vllm-omni and cache-dit without dependency resolution
pip install vllm-omni==0.18.0 --no-deps
pip install cache-dit==1.3.0 --no-deps

# 2. Install vllm-omni's safe transitive deps (not already in requirements_gen.txt)
pip install omegaconf==2.3.0 aenum==3.1.16 soundfile fa3-fwd==0.0.2 \
    onnxruntime prettytable pyzmq janus torchsde x-transformers \
    openai-whisper resampy librosa pydub gradio
```

Supported model configurations:

| HuggingFace ID | Task |
|---|---|
| `Wan-AI/Wan2.2-T2V-A14B-Diffusers` | Text-to-Video (14B MoE) |
| `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | Image-to-Video (14B MoE) |
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Unified T2V/I2V (5B) |
| `THUDM/CogView4-6B` | Text-to-Image (6B) |

> **Note:** Standard `vllm` (autoregressive LLMs) does **not** include diffusion
> pipeline support. Use `vllm-omni` specifically for DiT models.

---

## 10. Download Model Weights

```bash
# Downloads to ./models by default (or pass your weights directory explicitly)
bash setup/download_models.sh /data/weights
```

> **Prerequisite:** The `hf` CLI is provided by `huggingface_hub[cli]`
> (installed via `requirements_gen.txt` in Step 1).

| Subdirectory | Model | Approx Size |
|---|---|---|
| `Wan2.2-I2V-A14B/` | Wan2.2-I2V-A14B | ~55 GB |
| `Qwen-Image-Edit-2511/` | Qwen-Image-Edit-2511 | ~28 GB |
| `FLUX.2-dev/` | FLUX.2-dev (gated — needs `HF_TOKEN`) | ~64 GB |
| `CogView4-6B/` | CogView4-6B | ~12 GB |
| `Kimi-K2.6/` | Kimi-K2.6 | ~200 GB |
| `qwen36/` | Qwen3.6-35B-A3B | ~70 GB |
| `LTX-2.3/` | LTX-2.3 | ~44 GB |
| `Wan2.2-Distill-Loras/` | Wan2.2-Distill-Loras | ~500 MB |
| `LTX-2.3-GGUF/` | LTX-2.3-GGUF (Q4_K_M) | ~6–12 GB |
| `LTX-2.3-extras/` | Distilled LoRA + upscaler | ~1 GB |
| `gemma-3-12b-GGUF/` | Text encoder for GGUF workflow | ~6 GB |

**Total: ~490 GB** (without FLUX.2 if `HF_TOKEN` is not set: ~425 GB)

Two weights used by the pipelines are **not** in `download_models.sh` —
download them manually:

```bash
# Wan VACE (V2V pipeline — `wan22_vace` model key, ~55 GB)
hf download Wan-AI/Wan2.1-VACE-14B-diffusers \
    --local-dir $MODEL_DIR/Wan2.1-VACE-14B-diffusers

# Gemma 3 text encoder for the native LTX-2 pipeline (gated, ~24 GB — see §6)
export HF_TOKEN=<your_hf_token>
hf download google/gemma-3-12b-it-qat-q4_0-unquantized \
    --local-dir $MODEL_DIR/gemma-3-12b-it-qat-q4_0-unquantized
```

> **Local weights vs HuggingFace Hub:** By default, the model wrappers use `local_files_only=True`
> and resolve paths from the active generation config. Ensure weights are downloaded to the
> configured `model_dir` before running inference.

---

## 11. Hardware Requirements

| Model | Min GPU VRAM | Recommended | Notes |
|---|---|---|---|
| CogView4-6B | 16 GB | 24 GB | BF16/FP32 only (**no FP16!**) |
| Qwen-Image-Edit-2511 | 24 GB | 80 GB A100 | BF16 required |
| FLUX.2-dev | 24 GB | 80 GB A100 | 4-bit variant for RTX 4090/5090 |
| LTX-2.3 | 24 GB | 80 GB A100 | 22B DiT |
| LTX-2.3-GGUF | 12 GB | 24 GB | Q4_K_M quantized, ComfyUI |
| Qwen3.6-35B-A3B | 24 GB | 8× A100 80 GB | MoE, 3B active params |
| Wan2.2-I2V-A14B | 80 GB | 8× A100 80 GB | MoE DiT, 14B active |
| Wan2.2-Distill-Loras | 24 GB | 80 GB A100 | Requires base Wan2.2 model |
| Kimi-K2.6 | 80 GB | 8× A100 80 GB | 1T total / 32B active MoE |

---

## 12. CUDA 12.6 Reference

### Why CUDA 12.6?

| Factor | CUDA 12.4 | CUDA 12.6 | CUDA 12.9 |
|--------|:---------:|:---------:|:---------:|
| Core 6 models | ✅ | ✅ | ✅ |
| vLLM-Omni pip | ✅ | ✅ | ✅ |
| LTX-2.3 (own venv) | ❌ needs >12.7 | ❌ needs >12.7 | ✅ |
| flash-attn | ✅ | ✅ | ✅ |
| PyTorch 2.8.0 wheels | ✅ `cu124` | ✅ `cu126` | ❌ No wheels |

**CUDA 12.6 is the best balance** — all core models work, vLLM-Omni installs via pip,
and PyTorch 2.8.0 has official `cu126` wheels.

### Component Compatibility

| Component | CUDA 12.6 Status | PyTorch 2.8.0 Status |
|-----------|:---:|:---:|
| Wan2.2 | ✅ | ✅ (`>=2.4.0`) |
| Qwen-Image-Edit-2511 | ✅ | ✅ |
| FLUX.2-dev | ✅ | ✅ |
| CogView4-6B | ✅ | ✅ |
| Kimi-K2.6 | ✅ | ✅ |
| Qwen3.6-35B-A3B | ✅ | ✅ |
| LightX2V | ✅ | ✅ (`<=2.8.0` — boundary) |
| torchao 0.10.0 | ✅ (cu126 index) | ✅ (Int4WeightOnlyConfig ✅) |
| flash-attn | ✅ (build from src) | ✅ (rebuild required for 2.8) |
| diffusers (source) | ✅ | ✅ |
| transformers 4.51.3 | ✅ (pure Python) | ✅ |
| vLLM-Omni | ✅ (--no-deps) | ✅ |
| LTX-2.3 | Own venv (>12.7) | Own venv (~2.7) |

---

## 13. Verify Installation — Per-Model Tests

All smoke tests are implemented in [`scripts/test_all_models.py`](../scripts/test_all_models.py).
Each test loads the model via the `models/vid_gen/` (or `models/vlms/`) wrappers,
runs a minimal inference (low resolution, few steps), and saves output to
`outputs/test_results/`.

> **Prerequisites:** `conda activate vewom_gen`, weights downloaded (§10),
> config paths configured (§2).

### Test individual models

Model selection is **config-driven** — set `scripts.test_all_models.models`
in your config YAML (there are no CLI flags):

```yaml
scripts:
  test_all_models:
    models: ["cogview4"]                 # single model (fastest — start here)
    # models: ["flux2", "qwen-image-edit"]  # multiple models
    # models: ["all"]                    # all downloaded models
    # models: ["list"]                   # print available model keys and exit
```

```bash
conda activate vewom_gen
python scripts/test_all_models.py configs/generation/generation_pragya.yaml
```

### Available test keys

| Key | Model | What it tests | VRAM |
|-----|-------|---------------|------|
| `cogview4` | CogView4-6B | Text → image (512×512, 20 steps) | ~12 GB |
| `flux2` | FLUX.2-dev | Text → image (512×512, 15 steps) | ~64 GB |
| `qwen-image-edit` | Qwen-Image-Edit-2511 | Image editing (20 steps) | ~28 GB |
| `wan22-i2v` | Wan2.2-I2V-A14B | Image → video (17 frames, 10 steps) | ~80 GB |
| `qwen36` | Qwen3.6-35B-A3B | Text generation | multi-GPU |
| `ltx23` | LTX-2.3 | Text → video (9 frames, 10 steps) | ~24 GB |

> **⚠️ CogView4:** Does NOT support FP16 — the wrapper enforces `bfloat16`.
>
> **⚠️ FLUX.2-dev:** Gated model — requires `export HF_TOKEN=<your_hf_token>` before running.
>
> **⚠️ Qwen-Image-Edit:** Uses the CogView4 test output as input if available,
> otherwise generates a placeholder image.

### LTX-2.3 (separate venv)

LTX-2.3 runs in its own `uv`-managed environment (§6), not in `vewom_gen`:

```bash
cd LTX-2 && source .venv/bin/activate

export CKPT=/data/weights/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors
export UPSCALER=/data/weights/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors
export GEMMA=/data/weights/gemma-3-12b-it-qat-q4_0-unquantized

python -m ltx_pipelines.distilled \
    --distilled-checkpoint-path $CKPT \
    --spatial-upsampler-path $UPSCALER \
    --gemma-root $GEMMA \
    --prompt "A calm ocean at sunset, golden light reflecting on gentle waves" \
    --height 512 --width 768 --num-frames 9 --seed 42 \
    --output-path outputs/test_ltx23.mp4

echo "✓ LTX-2.3 test passed"
```
