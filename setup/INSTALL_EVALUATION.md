# Evaluation Environment Setup

Installation guide for the **`vewom_eval`** conda environment — covers the perception pipeline and physics skill evaluation framework.

For detailed usage of the evaluation framework, see **[EVALUATION.md](EVALUATION.md)**.

---

## 1. Create Environment

```bash
conda create -n vewom_eval python=3.12 pip
conda activate vewom_eval
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia
conda install -c conda-forge ffmpeg=6.1
pip install -r setup/requirements_eval.txt

# Ensure transformers >=5.0.0 (required for Sam3Model / Sam3Processor)
pip install --upgrade transformers
```

---

## 2. Install Perception Dependencies

Additional packages required for the perception pipeline (object detection, depth estimation, pose estimation, point tracking, optical flow, etc.).

Install these **after** the base environment is set up:

```bash
conda activate vewom_eval

# vLLM — high-throughput VLM inference engine
# Used for object discovery + material classification with Qwen2.5-VL-7B
pip install vllm

# Verify torch is still compatible after vLLM installation
python -c "import torch; print(f'torch={torch.__version__}, cuda={torch.cuda.is_available()}')"

# DepthAnythingV3 — joint metric depth + camera pose estimation
pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git

# 3D geometry and serialization
pip install trimesh>=4.0.0 dill>=0.3.0 omegaconf>=2.3.0

# Optional: xformers for DA3 performance
pip install xformers --no-deps

# CoTracker3 (point tracking, step 8) and MEMFOF are installed from GitHub
# via requirements_eval.txt — no extra command needed here.

# CLIP image features (step 14) — uses HuggingFace transformers (already installed).

# VBench-style metrics (phase 4, steps 15-19):
#   - DINOv2 (step 15) and ViCLIP (step 17) load via transformers / the vendored
#     viclip loader — no extra pip install.
#   - Imaging quality (step 16) needs `pyiqa` for MUSIQ; it is already pinned in
#     requirements_eval.txt (pyiqa>=0.1.10) and pulls the MUSIQ weights to
#     ~/.cache on first use.

# Paired pixel metrics (phase 5, step 20) — LPIPS between aligned original
# and generated frames. Optional: without it, step 20 still writes SSIM +
# pixel-change metrics and the LPIPS fields are null.
pip install lpips
# (Optional) scikit-image gives windowed SSIM instead of the global fallback.

# V-JEPA 2 video embeddings (phase 6, step 21) — uses transformers
# (already pinned above; VJEPA2 support ships with it — no extra pip
# install). Weights are fetched by download_perception_models.sh into
# <model_dir>/vjepa2-vitl (~1.2 GB).

# ZeroMSF — scene flow (step 13). NOT pip-installable; cloned by the
# download script under <model_dir>/zero-msf and imported via sys.path.
# Its Python deps (open3d, numpy-quaternion, plyfile, gdown) are already
# pinned in requirements_eval.txt — re-run only if you skipped that file:
pip install open3d numpy-quaternion plyfile gdown
# (Optional) compile the curope CUDA op for the RoPE positional embedding:
#   cd <model_dir>/zero-msf/zmsf/mast3r/dust3r/croco/models/curope
#   python setup.py build_ext --inplace
```

> **Note:** If vLLM overrides your torch installation, reinstall torch first:
> ```bash
> conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia
> ```

---

## 3. Download Perception Model Weights (~31 GB, incl. VBench + V-JEPA 2)

```bash
# Downloads to ./models/ by default ($MODEL_DIR env var also honoured)
bash setup/download_perception_models.sh

# Or specify a custom download directory:
bash setup/download_perception_models.sh /data/weights

# VBench backbones only (steps 15-19) — useful if the full script already ran
# before they were added; reads model_dir from the active config when no
# argument is given:
bash setup/download_vbench_models.sh /data/weights
```

| Model | Source | Approx Size |
|-------|--------|-------------|
| Qwen2.5-VL-7B-Instruct | `Qwen/Qwen2.5-VL-7B-Instruct` (HF) | ~14 GB |
| SAM3 ViT-Large | `facebook/sam3` (HF) | ~3 GB |
| DA3 Metric-Large | `depth-anything/DA3METRIC-LARGE` (HF) | ~2 GB |
| BoxerNet | `facebook/boxer` (HF) | ~1 GB |
| VitPose-Plus-Huge | `usyd-community/vitpose-plus-huge` (HF) | ~1 GB |
| CoTracker3 Offline | `facebook/cotracker3` (HF) | ~200 MB |
| MEMFOF-Tartan-T-TSKH | `egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH` (HF) | ~600 MB |
| CLIP ViT-L/14 | `openai/clip-vit-large-patch14` (HF) | ~1.7 GB |
| ZeroMSF (scene flow) | `NVlabs/zero-msf` repo + ckpt (Google Drive) | ~2 GB |
| V-JEPA 2 ViT-L | `facebook/vjepa2-vitl-fpc64-256` (HF) | ~1.2 GB |
| **VBench:** DINOv2-base | `facebook/dinov2-base` (HF) | ~350 MB |
| **VBench:** LAION aesthetic head | `improved-aesthetic-predictor` (GitHub) | ~5 MB |
| **VBench:** ViCLIP-L | `OpenGVLab/ViCLIP` loader + ckpt (HF) | ~1 GB |

> **ZeroMSF** is cloned (not pip-installed) into `<model_dir>/zero-msf` with
> submodules, and its checkpoint is fetched from Google Drive via `gdown`. If
> `gdown` fails (Drive quota / auth), download the checkpoint manually into
> `<model_dir>/zero-msf/checkpoints/`.
>
> **VBench backbones (phase 4, steps 15–19)** are pulled by the same script:
> `dinov2/`, the LAION aesthetic head into `aesthetic/`, and `viclip/` (the
> ViCLIP loader module is copied from the VBench repo plus the ViCLIP-L
> checkpoint). The **MUSIQ** model (step 16 imaging quality) is *not* downloaded
> here — `pyiqa` fetches it into `~/.cache` on first use. CLIP ViT-L/14
> (`clip-vit-l-14/`) is shared by steps 14, 16, and 17, so it is downloaded once.
>
> **Switching the pipeline VLM:** `vlm.active_model` in
> `configs/all_models/perception.yaml` selects the VLM used for steps 1, 7,
> 10, 11, 12 (default `qwen25_vl_7b`, which the perception script downloads).
> Other VLMs (`qwen3vl_8b`, `qwen3vl_30b_a3b`, `internvl35_8b`, `kimikvl_a3b`, …)
> are fetched with `bash setup/download_vlms.sh --models <key> …`. Weights land
> in `<model_dir>/<key>` — each config entry's `local_dir` must equal its key.

---

## 4. Configure Paths

Pick (or copy) the machine profile under `configs/evaluation/` and set your paths:

```yaml
# configs/evaluation/evaluation_utd.yaml  (or evaluation_pragya.yaml)
model_dir: "/path/to/weights"             # ← where perception model weights are stored
cache_dir: "/path/to/VideoWorldOODCache"  # ← where evaluation results are cached
```

Then pass it explicitly to every entry point:

```bash
python -m evaluation.run_tools --dataset oops --config configs/evaluation/evaluation_utd.yaml
```

> **Auto-detection:** with the `vewom_eval` conda env active (or
> `VEWOM_ENV=evaluation`), the loader looks for
> `configs/evaluation/evaluation.yaml` — that file does not exist in the repo,
> so in practice you should **always pass `--config`** with one of the
> machine-specific profiles (or create `configs/evaluation/evaluation.yaml`
> yourself).

---

## Next Steps

Once the environment is set up and models are downloaded, see **[EVALUATION.md](EVALUATION.md)** (architecture) and **[RUN_EVALUATION.md](RUN_EVALUATION.md)** (commands) for:

- Running the perception pipeline (`run_tools.py`)
- Running skill-based evaluation (`run_evaluation.py`)
- Running object-centric comparison (`run_compare.py`)
- Checking progress and coverage (`evaluation_progress.py`, `run_coverage.py`)
- Cache structure, Box sync, and output format
