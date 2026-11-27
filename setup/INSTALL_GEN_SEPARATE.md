# Separate Generation Environments — Wan 2.2, LTX 2.3 & Cosmos3-Super

Isolated conda environments for video-to-video generation with vLLM-Omni serving.
Each environment pairs **one V2V backbone** with a full vLLM-Omni stack.

| Environment | V2V Backbone | PyTorch | CUDA | transformers | vLLM-Omni |
|---|---|---|---|---|---|
| `vewom_wan` | Wan 2.2 I2V + Wan VACE (14B MoE; `wan22_vace` = Wan2.1-VACE-14B weights) | 2.8.0 | 12.6 | 4.51.3 | 0.20.0 (`--no-deps`) |
| `vewom_ltx` | LTX-2.3 (22B DiT) | 2.8.0 | 12.9 | 4.55.2 | 0.20.0 (`--no-deps`) |
| `vewom_cosmos` | Cosmos3-Super (64B MoT, `cosmos3_super` key) | resolved by vllm-omni | 12.x | 5.5.3 | 0.26.0 (with deps) |
| `vewom_ltx25` | LTX-2.5 (22B DiT split pack, `ltx25` key) | 2.8.0 | 12.9 | 5.14.1 (ltx-core needs >=5.8,<5.15) | — (native only) |

> **Why separate environments?** The backbones have incompatible dependency ceilings:
> Wan2.2 requires `transformers<=4.51.3`, LTX-2 needs `>=4.52`, and vLLM-Omni 0.26.0
> (the first stable release usable for Cosmos3) requires `transformers>=5.5.3` +
> `diffusers==0.38.0`. They also target different PyTorch and CUDA versions. Separate
> environments avoid resolver conflicts and ensure each pipeline runs with its
> native, tested stack.

---

## Environment 1 — `vewom_wan` (Wan 2.2 + vLLM-Omni)

> **Target stack:** Python 3.12 · PyTorch 2.8.0 · CUDA 12.6 · transformers 4.51.3

### 1.1 Create Environment & Install PyTorch

```bash
# Create conda env
conda create -n vewom_wan python=3.12 pip -y
conda activate vewom_wan

# System libraries
conda install -c conda-forge ffmpeg=6.1 libsndfile -y

# PyTorch (CUDA 12.6)
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu126
```

> **Why PyTorch 2.8.0?** Wan2.2 requires `torch>=2.4.0`. Version 2.8.0 is a stable
> release with official `cu126` wheels.

> **Why CUDA 12.6?** PyTorch 2.8.0 has official `cu126` wheels. vLLM-Omni installs
> cleanly on any CUDA 12.x.

### 1.2 Install Pip Dependencies

```bash
conda activate vewom_wan
pip install -r setup/requirements_wan.txt
```

This installs:
- **HuggingFace core:** `transformers==4.51.3`, `tokenizers`, `accelerate`, `safetensors`
- **Wan2.2 deps:** `opencv-python`, `imageio[ffmpeg]`, `easydict`, `ftfy`, `dashscope`, `numpy`
- **vLLM-Omni runtime deps:** `av`, `omegaconf`, `soundfile`, `torchsde`, `openai-whisper`,
  `x-transformers`, `einops`, `prettytable`, `aenum`, `pyzmq`, `janus`, `pydub`,
  `onnxruntime`, `fa3-fwd`
- **Utilities:** `pyyaml`, `pyparsing`, `Pillow`, `packaging`, `ninja`, `psutil`

### 1.3 Install Diffusers from Source

```bash
# --no-deps prevents upgrading huggingface-hub past the <1.0 ceiling
# required by transformers==4.51.3
pip install git+https://github.com/huggingface/diffusers.git --no-deps
```

> **Why from source?** `WanImageToVideoPipeline` (I2V) and `WanVACEPipeline`
> (V2V continuation) are not yet in a stable PyPI release of diffusers.
>
> **Plugin compatibility:** the inference-time V2V plugins (TeDiO, FreeLong,
> BachVid, RIFLEx) rely on `WanTransformer3DModel` internals
> (`set_attn_processor()` / `attn_processors`, `callback_on_step_end`).
> diffusers ≥ 0.33.0 is known-compatible — if you update diffusers, verify
> plugin behavior first (see `setup/requirements_wan.txt`).

### 1.4 Flash Attention

Flash-attn provides prebuilt wheels on GitHub matching specific PyTorch + CUDA combinations.
Install the **prebuilt wheel directly** (fastest, avoids build issues):

```bash
# Prebuilt wheel: flash-attn 2.8.3, cu12, torch 2.8, Python 3.12
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```

**Fallback — build from source** (if the prebuilt wheel doesn't match your setup):

```bash
# Set TMPDIR to same filesystem as pip cache to avoid cross-device link errors
mkdir -p $HOME/tmp
TMPDIR=$HOME/tmp MAX_JOBS=4 pip install flash-attn --no-build-isolation
```

> **Common error:** `[Errno 18] Invalid cross-device link` — this occurs on HPC/shared
> systems where `/tmp` and `$HOME` are on different filesystems. The build script tries
> to hard-link the wheel across mount points. Setting `TMPDIR=$HOME/tmp` fixes this.

Verify:
```bash
python -c "import flash_attn; print(f'flash-attn {flash_attn.__version__} OK')"
```

### 1.5 Install vLLM + vLLM-Omni

```bash
# vLLM base — use 0.21.0 (prebuilt wheels available)
# vLLM 0.20.0 has NO prebuilt wheel on PyPI (source-only, requires 30-60 min build)
pip install vllm==0.21.0 --only-binary=:all:

# vLLM-Omni — --no-deps required (two reasons):
#   1. cache-dit needs transformers>=4.55.2, conflicts with our 4.51.3 pin
#   2. vllm-omni internally pins vllm==0.20.0, conflicts with our 0.21.0
pip install vllm-omni==0.20.0 --no-deps

# cache-dit — --no-deps for the transformers conflict
pip install cache-dit==1.3.0 --no-deps
```

> **Why vLLM 0.21.0?** vLLM 0.20.0 exists on PyPI only as a source tarball (no
> prebuilt wheel), requiring CUDA compilation that takes 30-60 min. Version 0.21.0
> has prebuilt wheels and installs instantly.

> **Why `--no-deps` for vllm-omni?** Two conflicts: (1) `cache-dit` declares
> `transformers>=4.55.2` vs our 4.51.3 pin, and (2) `vllm-omni` internally pins
> `vllm==0.20.0` vs our 0.21.0. At runtime, both work fine with the slight mismatch
> since vllm-omni is a pure Python overlay.

### 1.6 Clone Wan2.2 Native Codebase (Optional — Multi-GPU FSDP)

The diffusers `WanImageToVideoPipeline` wrapper handles single-GPU inference.
For **multi-GPU generation** with FSDP, clone the official repo:

```bash
git clone https://github.com/Wan-Video/Wan2.2.git
```

Usage:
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

### 1.7 Download Wan Weights

```bash
# I2V — Wan2.2-I2V-A14B (~55 GB)
hf download Wan-AI/Wan2.2-I2V-A14B-Diffusers \
    --local-dir /data/weights/Wan2.2-I2V-A14B

# V2V — Wan VACE (~55 GB).  The `wan22_vace` model key loads these
# Wan2.1-VACE-14B weights (folder name must match configs/all_models/wan22_vace.yaml).
hf download Wan-AI/Wan2.1-VACE-14B-diffusers \
    --local-dir /data/weights/Wan2.1-VACE-14B-diffusers
```

> Neither is fetched automatically for V2V — `setup/download_models.sh` covers
> the I2V weights but **not** the VACE weights.

### 1.8 Configure Paths

```yaml
# configs/generation/<your_config>.yaml (e.g. generation_pragya.yaml)
model_dir: "/data/weights"      # ← set to your download directory
output_dir: "./outputs"
```

### 1.9 Verify Installation

```bash
conda activate vewom_wan

# PyTorch + CUDA
python -c "import torch; print(f'torch {torch.__version__}, CUDA {torch.version.cuda}')"

# transformers
python -c "import transformers; print(f'transformers {transformers.__version__}')"

# flash-attn
python -c "import flash_attn; print(f'flash-attn {flash_attn.__version__}')"

# diffusers (WanImageToVideoPipeline + WanVACEPipeline)
python -c "from diffusers import WanImageToVideoPipeline; print('WanImageToVideoPipeline OK')"
python -c "from diffusers import WanVACEPipeline; print('WanVACEPipeline OK')"

# vLLM-Omni
python -c "import vllm_omni; print(f'vllm-omni {vllm_omni.__version__}')"

# cache-dit
python -c "import cache_dit; print(f'cache-dit OK')"
```

---

## Environment 2 — `vewom_ltx` (LTX 2.3 + vLLM-Omni)

> **Target stack:** Python 3.12 · PyTorch 2.8.0 · CUDA 12.9 · transformers 4.55.2

### 2.1 Create Environment & Install PyTorch

```bash
# Create conda env
conda create -n vewom_ltx python=3.12 pip -y
conda activate vewom_ltx

# System libraries (openimageio required by ltx-pipelines)
conda install -c conda-forge ffmpeg=6.1 libsndfile openimageio -y

# PyTorch (CUDA 12.9)
# LTX-2 requires torch~=2.7 (>=2.7, <3.0) and CUDA > 12.7
# PyTorch 2.8.0 is the earliest version with cu129 wheels
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu129
```

> **Why PyTorch 2.8.0?** LTX-2 core pins `torch~=2.7` which means `>=2.7, <3.0`.
> PyTorch 2.8.0 is the **earliest version with `cu129` wheels** (2.7.x has no cu129 builds).

> **Why CUDA 12.9?** LTX-2 requires CUDA > 12.7. PyTorch 2.8.0 has official
> `cu129` wheels. CUDA 12.9 satisfies both constraints.

### 2.2 Install Pip Dependencies

```bash
conda activate vewom_ltx
pip install -r setup/requirements_ltx.txt
```

This installs:
- **HuggingFace core:** `transformers==4.55.2`, `tokenizers`, `accelerate`, `safetensors`
- **LTX-2 transitive deps:** `einops`, `numpy`, `scipy`, `tqdm`
- **LTX-2 pipeline deps:** `av`, `Pillow`
- **Diffusers:** `diffusers==0.38.0` (vLLM-Omni common pin)
- **vLLM-Omni runtime deps:** `omegaconf`, `soundfile`, `torchsde`, `openai-whisper`,
  `x-transformers`, `prettytable`, `aenum`, `pyzmq`, `janus`, `pydub`,
  `onnxruntime`, `fa3-fwd`
- **Utilities:** `pyyaml`, `pyparsing`, `packaging`, `opencv-python`, `imageio[ffmpeg]`

### 2.3 Clone & Install LTX-2 from Source

```bash
git clone https://github.com/Lightricks/LTX-2.git
cd LTX-2

# Install the two workspace packages in editable mode
pip install -e packages/ltx-core
pip install -e packages/ltx-pipelines

cd ..
```

> **Why from source?** LTX-2 uses a workspace-based monorepo (`ltx-core` + `ltx-pipelines`).
> The native pipeline classes (`TI2VidOneStagePipeline`, etc.) are not available via PyPI.

### 2.4 Install vLLM + vLLM-Omni

```bash
# vLLM base — use 0.21.0 (prebuilt wheels available)
# vLLM 0.20.0 has NO prebuilt wheel on PyPI (source-only, requires 30-60 min build)
pip install vllm==0.21.0 --only-binary=:all:

# vLLM-Omni — --no-deps required
# vllm-omni internally pins vllm==0.20.0, conflicts with our 0.21.0
pip install vllm-omni==0.20.0 --no-deps

# cache-dit — no --no-deps needed here: transformers 4.55.2 satisfies its
# >=4.55.2 requirement natively (--no-deps skipped installing it above)
pip install cache-dit==1.3.0
```

> **Why vLLM 0.21.0?** vLLM 0.20.0 has no prebuilt wheel on PyPI. Version 0.21.0
> installs instantly with `--only-binary=:all:`.

> **Why `--no-deps`?** vllm-omni 0.20.0 internally pins `vllm==0.20.0`, which
> conflicts with our 0.21.0. Using `--no-deps` bypasses this. At runtime, the
> slight version mismatch works since vllm-omni is a pure Python overlay.

### 2.5 Download Model Weights

#### LTX-2.3 Checkpoints

```bash
export HF_TOKEN=<your_hf_token>  # Required for Gemma (gated model)

# LTX-2.3 model weights
hf download Lightricks/LTX-2.3 \
    --local-dir /data/weights/LTX-2.3

# Gemma 3 text encoder (required by LTX-2.3)
hf download google/gemma-3-12b-it-qat-q4_0-unquantized \
    --local-dir /data/weights/gemma-3-12b-it-qat-q4_0-unquantized
```

#### Set Checkpoint Paths

```bash
export CKPT=/data/weights/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors
export LORA=/data/weights/LTX-2.3/ltx-2.3-22b-distilled-lora-384-1.1.safetensors
export UPSCALER=/data/weights/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors
export GEMMA=/data/weights/gemma-3-12b-it-qat-q4_0-unquantized
```

### 2.6 Configure Paths

```yaml
# configs/generation/<your_config>.yaml (e.g. generation_pragya.yaml)
model_dir: "/data/weights"      # ← set to your download directory
output_dir: "./outputs"
```

### 2.7 Verify Installation

```bash
conda activate vewom_ltx

# PyTorch + CUDA
python -c "import torch; print(f'torch {torch.__version__}, CUDA {torch.version.cuda}')"

# transformers
python -c "import transformers; print(f'transformers {transformers.__version__}')"

# LTX-2 core
python -c "import ltx_core; print('ltx-core OK')"

# LTX-2 pipelines
python -c "import ltx_pipelines; print('ltx-pipelines OK')"

# diffusers
python -c "import diffusers; print(f'diffusers {diffusers.__version__}')"

# vLLM-Omni
python -c "import vllm_omni; print(f'vllm-omni {vllm_omni.__version__}')"

# cache-dit
python -c "import cache_dit; print(f'cache-dit OK')"
```

### 2.8 Quick Smoke Test

```bash
# Text-to-Video — Distilled (fastest, ~10 s on H100):
python -m ltx_pipelines.distilled \
    --distilled-checkpoint-path $CKPT \
    --spatial-upsampler-path $UPSCALER \
    --gemma-root $GEMMA \
    --prompt "A calm ocean scene at sunset" \
    --height 512 --width 768 --num-frames 9 --seed 42 \
    --output-path outputs/test_ltx23.mp4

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
> - Add `--quantization fp8-cast` to halve VRAM usage.

---

## Environment 3 — `vewom_cosmos` (Cosmos3-Super + vLLM-Omni 0.26.0)

> **Target stack:** Python 3.12 · torch resolved by vllm-omni · transformers 5.5.3 ·
> **diffusers 0.39.0** (installed `--no-deps` over vllm-omni's 0.38.0 pin — the
> first stable release with Cosmos3) · vLLM-Omni 0.26.0 (Cosmos3 support landed
> in 0.22.0)

Serves `nvidia/Cosmos3-Super` (64B Mixture-of-Transformers, BF16-only, ~133 GB),
registered in the repo as model key **`cosmos3_super`** (V2V future prediction,
conditions on **at most 5 video frames** + text).

### 3.1 Create Environment & Install (login node, proxy exported)

```bash
conda create -n vewom_cosmos python=3.12 pip -y
conda activate vewom_cosmos

# System libraries
conda install -c conda-forge ffmpeg=6.1 libsndfile -y

# Optional: set HTTP(S) proxy if your cluster login node requires one
# export http_proxy=http://<proxy_host>:<port> https_proxy=http://<proxy_host>:<port>

# vLLM-Omni FIRST and WITH deps (unlike vewom_wan/_ltx!):
# its pins ARE the Cosmos3 stack (transformers>=5.5.3, diffusers==0.38.0,
# accelerate==1.12.0) and it pulls the torch build its CUDA kernels were
# compiled against. Do NOT pre-install torch.
pip install vllm-omni==0.26.0

# Repo runtime deps + pins that guard drift
pip install -r setup/requirements_cosmos.txt

# REQUIRED: diffusers 0.38.0 tops out at Cosmos2.5 — Cosmos3 support
# landed in the STABLE 0.39.0 release; pin it for reproducibility
# (the 2026-08-12 bootstrap used moving git main / 0.40.0.dev0 —
# re-pin with this command and regenerate cosmos3_arch.json after).
# Violates vllm-omni's diffusers==0.38.0 pin by design; fine while
# the §3.6 smoke test passes.
pip install diffusers==0.39.0 --no-deps

# REQUIRED (confirmed): vllm-omni 0.26.0 does NOT depend on vllm —
# `import vllm_omni` fails with ModuleNotFoundError without this.
# Pin 0.26.0: vllm 0.27.x triggers vllm-omni's version-mismatch warning.
pip install vllm==0.26.0
```

Resolved 2026-08-12: vllm 0.26.0 pins torch 2.11.0+cu130 /
torchvision 0.26.0 (replacing the torch 2.13.0 that accelerate pulled
initially — the vllm pin wins, everything re-verified after).

### 3.2 Verify

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda)"
python -c "import transformers; print(transformers.__version__)"   # 5.5.3
python -c "import diffusers; print(diffusers.__version__)"         # 0.39.0
python -c "from diffusers import Cosmos3OmniPipeline; print('Cosmos3OmniPipeline OK')"
python -c "import vllm; print(vllm.__version__)"
python -c "import vllm_omni; print(vllm_omni.__version__)"         # 0.26.0
```

### 3.3 Download Weights (login node, ~133 GB!)

```bash
# Pre-flight: need >= ~140 GB free (payload + hf .incomplete overhead)
df -h /data/weights

# Resumable — rerun the same command to continue a partial download.
# Keep HF_HUB_ENABLE_HF_TRANSFER unset (hf_transfer is flaky through proxies).
nohup hf download nvidia/Cosmos3-Super \
    --local-dir /data/weights/cosmos3_super \
    > ~/cosmos3_download.log 2>&1 &
```

Post-check the diffusers layout: `transformer/ vae/ vision_encoder/ scheduler/
text_tokenizer/ sound_tokenizer/ model_index.json` must all exist. The folder name
**must** stay `cosmos3_super` (= the model key / `local_dir` in
`configs/all_models/cosmos3_super.yaml`).

### 3.4 Cache Prefetch (mandatory — compute nodes are offline)

Compute nodes cannot reach the proxy: any lazily-downloaded artifact crashes GPU
jobs. Materialize every cache on the login node, then run all GPU jobs with
`HF_HUB_OFFLINE=1`:

```bash
# Login node (CPU-only introspection also validates the arch profile):
python scripts/inspect_cosmos3_arch.py --write-profile
# Review models/vid_gen/plugins/cosmos_plugins/cosmos3_arch.json, then commit it.

# GUARDRAIL PREFETCH (mandatory): the cosmos_guardrail safety checker
# runs by default (required by the NVIDIA Open Model License) and
# downloads its own model weights on first use — prefetch them now or
# every compute-node run dies at guardrail load:
python -c "from cosmos_guardrail import CosmosSafetyChecker; CosmosSafetyChecker()"
```

> **Evaluation caveat:** the video guardrail may pixelate detected faces in
> generated frames — relevant for downstream VLM-based evaluation. The wrapper
> exposes `enable_safety_checker=False` for deliberate, documented deviations.

### 3.5 vLLM-Omni model-class registration

vllm-omni >= 0.22 registers Cosmos3 as **`Cosmos3OmniDiffusersPipeline`** (per
the official Cosmos3-Super recipe) — already set in `_VLLM_MODEL_CLASS_MAP` and
`generation_pragya.yaml → generation.vllm_omni.model_classes`. If a future
vllm-omni renames it, rediscover with:

```bash
python scripts/smoke_cosmos_vllm_omni.py --stage import   # login-node safe
```

and override via the config hook (no code change needed).

### 3.6 GPU Smoke Tests (allocated node only — do NOT submit new qsubs)

```bash
conda activate vewom_cosmos
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Native load + short generation (4x A100-80 per process).
# --config is REQUIRED when model_dir differs from the default generation.yaml:
# point it at the generation config containing your local WEIGHTS root.
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/test_all_models.py \
    --config configs/generation/generation_pragya.yaml --models cosmos3-super

# vLLM-Omni engine + generation — official 8-GPU Super topology
# (CFG=2 x Ulysses=4, HSDP shard 8; the smoke's defaults):
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python scripts/smoke_cosmos_vllm_omni.py
```

> **Packing — the two paths differ:**
> - **Native diffusers path** (plugin/conditioning experiments): one process
>   shards over 4× A100-80 (`device_map="balanced"`), so an 8-GPU node runs
>   **2 processes** (`CUDA_VISIBLE_DEVICES=0,1,2,3` / `4,5,6,7`) — not the
>   8-per-node packing used for `wan22_vace`.
> - **Native 2-GPU packing** (speedup Phase 1 — **UNVALIDATED, do not use
>   for campaigns yet**): the layer shard executes sequentially (one GPU
>   busy at a time), so a 2-GPU process is EXPECTED to generate at the same
>   per-video speed as a 4-GPU one — making **4 processes per node**
>   (`CUDA_VISIBLE_DEVICES=0,1` / `2,3` / `4,5` / `6,7`) an expected ≈2×
>   node throughput with outputs expected identical. All three are
>   hypotheses until the canary confirms them: contention (CPU/RAM/IO at 4
>   procs), changed transfer boundaries, or nondeterministic kernels could
>   break any of them. **Canary protocol — TWO separate runs**, because the
>   profiler's per-step device synchronization changes execution and its
>   overhead differs between the 2- and 4-GPU layouts (profiled timings
>   must never feed the throughput comparison):
>   1. *Profiled diagnostic + identity* (`COSMOS_PROFILE=1`, optionally
>      `COSMOS_PROFILE_KERNELS=1`, plus `COSMOS_HASH_FRAMES=1` on both
>      layouts): VRAM headroom (per-device peaks, printed even on OOM),
>      utilization, stage breakdown, kernel dispatch — and the identity
>      claim, by comparing the per-chunk SHA-256 digests of the raw
>      pre-encode frames across layouts (profiling never changes the
>      pixels, and MP4 checksums would also test encoder/container
>      determinism, not just the model output). Numbers here answer
>      "does it fit / where does time go / same output", never "how
>      fast".
>   2. *Unprofiled throughput A/B*: the same 241-frame segment(s),
>      identical seeds, as 2 concurrent 4-GPU processes AND 4 concurrent
>      2-GPU processes, with NO profiling or hashing env vars (hashing
>      adds CPU work, and unevenly — 4 hashers in the 2-GPU layout vs
>      2 in the 4-GPU one); compare wall-clock per video and videos/hour
>      per node.
>   At n=2 the wrapper auto-splits 27/37 layers (~68 GB GPU 0 / ~72 GB
>   GPU 1 of 80); rebalance with `COSMOS3_GPU0_LAYERS=<n>` if either side
>   OOMs, and keep `OMP_NUM_THREADS=8` (4 procs/node hits the wan22
>   thread-oversubscription failure otherwise).
> - **Profiling** (speedup Phase 0): `COSMOS_PROFILE=1` with any driver makes
>   the Cosmos wrapper print a per-chunk report — median s/step, prep+step0,
>   stage totals (tokenize/VAE/guardrail/export), per-GPU peak memory and NVML
>   utilization. Timing boundaries synchronize every visible device (true
>   GPU wall-clock, so profiled runs are slower — diagnostics only, never
>   campaigns). The SDPA line is a CAPABILITY probe (what this build can
>   run), not dispatch evidence; add `COSMOS_PROFILE_KERNELS=1` to capture
>   one steady-state denoising step under `torch.profiler` and report the
>   actual CUDA kernels (flash/fmha present or not). Inert when unset.
> - **vLLM-Omni path** (no-plugin serving): ONE engine consumes **all 8 GPUs**
>   (CFG=2 × Ulysses=4 + HSDP, the official topology above) — one engine per
>   node, do not co-schedule native processes beside it.

### 3.7 Plugins on Cosmos3

Plugin runs use the **native diffusers path only** (plugins cannot hook the
vLLM-Omni engine). `--model cosmos3_super` resolves plugin names against the
Cosmos3 ports in `models/vid_gen/plugins/cosmos_plugins/` — the registered set is
**tedio, bachvid, memalign** (dual-stream processors; memalign defaults to
diagnose mode and its variants are auto-renamed `memalign_diagnose`). riflex and
mix_experts are **de-registered** (structurally inert on this integration);
requesting them (or the unported intent_align/ug_future) **hard-fails the
variant** rather than writing a mislabeled output — check `stack.skipped_names`
and the effectiveness report in the logs. Conditioning semantics differ from VACE: the anchored span is
the **last 5 pixel frames** (leading latent indexes `[0, 1]`), so expect more
cross-chunk drift; this is a model property, logged on every call. Outputs
contain only NEW frames (the conditioning echo is stripped) and are restored to
the input video's original resolution (`restore_input_resolution`).

---

## Environment 4 — `vewom_ltx25` (LTX-2.5, native only)

> **Target stack (verified 2026-08-14):** Python 3.12 ·
> PyTorch 2.8.0 cu129 · **transformers 5.14.1** (ltx-core requires
> >=5.8,<5.15 for the Gemma-4 encoder — the 2.3-era 4.55.2 is
> incompatible) · ltx-pipelines 1.2.0 editable @ commit **fd4ded7f**
> (the exact commit the wrapper contract was verified against).
> Separate from `vewom_ltx` (LTX-2.3) so the paper's 2.3 runs stay
> reproducible.

Serves `Lightricks/LTX-2.5` (22B audio-video DiT), model key **`ltx25`**.
The 2.5 pack is split-component (`ModelPaths.from_split`) with a bundled
Gemma-4-12B text encoder — no separate gated google/gemma download. The
pipeline returns a TRIPLE `(video, audio, tiling)`; audio is explicitly
discarded (visual-only experiments, recorded in the run fingerprint).

### 4.1 Create & Install (login node, proxy exported)

Follow the install-order header in `setup/requirements_ltx25.txt` verbatim.
NOTE: If your cluster login node has no git, install the pinned LTX-2 source from
the commit TARBALL:

```bash
LTX25_SHA=fd4ded7f2d88d3da713abcdd4ad41ecc4a9314ca
curl -L https://github.com/Lightricks/LTX-2/archive/${LTX25_SHA}.tar.gz \
    | tar xz -C ~/CODE/
mv ~/CODE/LTX-2-${LTX25_SHA} ~/CODE/LTX-2-v25
pip install -e ~/CODE/LTX-2-v25/packages/ltx-core
pip install -e ~/CODE/LTX-2-v25/packages/ltx-pipelines
```

### 4.2 Strict contract gate (mandatory before GPU runs)

```bash
~/.conda/envs/vewom_ltx25/bin/python scripts/inspect_ltx25_api.py --strict
```

Exits NONZERO on any divergence from the verified 2.5 contract (missing
`model_paths=` constructor, a non-triple `__call__` return, transformers
outside [5.8, 5.15)). The wrappers also fail closed at load. Status
2026-08-14: **PASS** on the resolved stack.

### 4.3 Weights (~50 GB selective, GATED)

Accept the LTX-2 Community License on https://huggingface.co/Lightricks/LTX-2.5,
then `export HF_TOKEN=<your_hf_token>` and run `setup/download_models.sh` (step 9b) —
selective dev-pack download into `WEIGHTS/ltx25` (transformer + bundled
Gemma-4 encoder + video/audio VAEs; comfy/int8/NVFP4/distilled variants
skipped). The wrapper validates every component file at init.

### 4.4 GPU smoke (allocated node — no new qsubs)

```bash
conda activate vewom_ltx25
CUDA_VISIBLE_DEVICES=0 python scripts/test_all_models.py \
    --config configs/generation/generation_pragya.yaml --models ltx25
CUDA_VISIBLE_DEVICES=0 python scripts/run_plugin_ablation.py \
    configs/generation/generation_pragya_ltx25.yaml \
    --model ltx25 --variants baseline --num-segments 1
```

Single GPU per process (like ltx23); `--quantization fp8-cast` is the
documented VRAM fallback in the ltx tooling.

### 4.5 Plugins on LTX-2.5

The ltx stack has NO diffusers hook points (no attn_processors, no
callback_on_step_end), so plugins attach via **torch forward hooks**
(`models/vid_gen/plugins/ltx_plugins/`). Only **bachvid** is portable
(cache/inject on attention outputs); the latent-mutation plugins (tedio
correction, memalign TTO, mix_experts) are impossible without pipeline
cooperation and hard-fail a variant that requests them. Effectiveness
telemetry + the wrapper gate enforce label honesty exactly as on cosmos.
Attention-module discovery patterns live in `ltx_plugins/arch.py`
(override via `ltx25_arch.json` after the first GPU run's stack log).

---

## Download Model Weights (Both Environments)

Run the shared download script to fetch the bulk of the model weights:

```bash
bash setup/download_models.sh /data/weights
```

| Subdirectory | Used By | Approx Size | Downloaded by |
|---|---|---|---|
| `Wan2.2-I2V-A14B/` | `vewom_wan` (I2V) | ~55 GB | `download_models.sh` |
| `Wan2.1-VACE-14B-diffusers/` | `vewom_wan` (V2V, `wan22_vace` key) | ~55 GB | manual (§1.7) |
| `LTX-2.3/` | `vewom_ltx` | ~44 GB | `download_models.sh` |
| `gemma-3-12b-it-qat-q4_0-unquantized/` | `vewom_ltx` | ~24 GB | manual (§2.5, gated) |
| `cosmos3_super/` | `vewom_cosmos` (V2V, `cosmos3_super` key) | ~133 GB | `download_models.sh` or manual (§3.3) |

---

## Hardware Requirements

| Model | Min GPU VRAM | Recommended | Notes |
|---|---|---|---|
| Wan2.2-I2V-A14B | 80 GB | 8× A100 80 GB | MoE DiT, 14B active |
| Wan2.1-VACE-14B (`wan22_vace`) | 80 GB | 8× A100 80 GB | Masked V2V generation |
| LTX-2.3 | 24 GB | 80 GB A100 | 22B DiT |
| Cosmos3-Super (`cosmos3_super`) | 2× 80 GB (tight) | 4× A100 80 GB per process | 64B MoT, BF16-only, `device_map="balanced"` |

---

## Dependency Compatibility Matrix

This table explains why the environments cannot be merged:

| Dependency | Wan 2.2 Constraint | LTX 2.3 Constraint | Cosmos3 Constraint | Resolution |
|---|---|---|---|---|
| `transformers` | `>=4.49.0,<=4.51.3` | `>=4.52` | `>=5.5.3` (vllm-omni 0.26.0) | **Incompatible** → separate envs |
| `torch` | `>=2.4.0` | `~=2.7` | resolved by vllm-omni 0.26.0 | Compatible ranges, different builds |
| CUDA | Any 12.x | `> 12.7` | 12.x (vllm wheel) | 12.6 vs 12.9 vs resolver |
| `cache-dit` | needs `transformers>=4.55.2` | needs `transformers>=4.55.2` | n/a | `--no-deps` in wan, native in ltx |
| `diffusers` | from source (latest) | `==0.38.0` | `==0.39.0` (`--no-deps` over vllm-omni's 0.38 pin; first stable Cosmos3 release) | Different versions |
| `vllm-omni` | 0.20.0 `--no-deps` | 0.20.0 `--no-deps` | 0.26.0 with deps (Cosmos3 needs >=0.22) | Different versions |

---

## Troubleshooting

### `undefined symbol` errors with flash-attn (vewom_wan)

This means the prebuilt wheel's PyTorch ABI doesn't match. Use the exact prebuilt wheel
for your torch + CUDA combination:
```bash
conda activate vewom_wan
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```

### `[Errno 18] Invalid cross-device link` during flash-attn build (vewom_wan)

This occurs on HPC/shared systems where `/tmp` and `$HOME` are on different filesystems.
Set `TMPDIR` to your home directory:
```bash
mkdir -p $HOME/tmp
TMPDIR=$HOME/tmp MAX_JOBS=4 pip install flash-attn --no-build-isolation
```

### `ModuleNotFoundError: No module named 'ltx_core'` (vewom_ltx)

LTX-2 packages were not installed. Re-run:
```bash
cd LTX-2
pip install -e packages/ltx-core
pip install -e packages/ltx-pipelines
```

### `AttributeError: 'SiglipVisionModel' object has no attribute 'vision_model'` (vewom_ltx)

This occurs when `transformers` version is too new for the LTX-2 codebase's hardcoded
attribute access. Pin to `transformers==4.55.2` as specified in `requirements_ltx.txt`.

### vLLM-Omni version mismatch warnings

vLLM 0.20.0 has no prebuilt wheel. Use 0.21.0 with vllm-omni 0.20.0 (`--no-deps`):
```bash
pip install vllm==0.21.0 --only-binary=:all:
pip install vllm-omni==0.20.0 --no-deps
```

### `openimageio` import errors (vewom_ltx)

`openimageio` is a system-level dependency required by `ltx-pipelines`. Install via conda:
```bash
conda install -c conda-forge openimageio -y
```
