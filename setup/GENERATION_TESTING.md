# Generation Testing — manual per-GPU runs

How to run each plugin configuration (and combinations) of the Wan2.2-VACE
V2V pipeline manually, one run per GPU, store outputs as
`{method_name}/{iteration_number}`, sync them to Box, and summarize
timings. See [GENERATION_PLUGINS.md](GENERATION_PLUGINS.md) for what each
plugin does.

---

## 1. Where things go

Every run writes to:

```
<output_dir>/generation_testing/<method>/<iteration>/<dataset>/<segment>.mp4
<output_dir>/generation_testing/<method>/<iteration>/<dataset>/summary.json
```

- `<method>` is the variant spec: `baseline`, `tedio`, `tedio+freelong`,
  `all`, …
- `<iteration>` auto-increments per method on each new run (pin with
  `--iteration N`).
- The tree mirrors to the configured **generation_testing** Box folder
  (`box_sync.generation_testing`).

## 2. One-time shell setup (on the GPU node, inside tmux)

```bash
cd /path/to/VideoWorldModelsOOD
PY=/path/to/conda/envs/vewom_wan/bin/python
CFG=configs/generation/generation_pragya_wan.yaml
```

Each run needs a **whole ~80 GB GPU** to itself (the 14B model uses
~70 GB) — one variant per GPU.

## 3. The run command

Pattern (mirrors the early-detection launch convention):

```bash
CUDA_VISIBLE_DEVICES=<gpu> nohup $PY scripts/run_plugin_ablation.py $CFG \
    --layout method --output-subdir generation_testing \
    --variants <spec> \
    > gen_<name>_gpu<gpu>_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

`--variants` runs *exactly* what you list (no implicit baseline/all):
a plugin name, a `+`-joined combination, `baseline`, or `all`. Several
specs can share one process/GPU sequentially: `--variants tedio,freelong`.

### Full launch set — one combination per GPU, captaincook + oops in parallel

FreeLong is **dropped from the sweep** (2026-07-15: visible quality
degradation at +25% cost in iteration 1 — deprecated 2026-07-20 and moved
to `plugins/deprecated/`; retune before re-adding). The remaining active
plugins at full resolution
are `tedio` and `bachvid` (see §5), giving four runs per dataset.
Complete commands (no shell variables needed); GPU indices are examples —
point them at whatever GPUs are free:

```bash
cd /path/to/VideoWorldModelsOOD

# ---- captaincook, GPUs 0–3 ----

# GPU 0 — baseline (fresh reference iteration)
CUDA_VISIBLE_DEVICES=0 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets captaincook --variants baseline > gen_baseline_captaincook_gpu0_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# GPU 1 — TeDiO alone
CUDA_VISIBLE_DEVICES=1 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets captaincook --variants tedio > gen_tedio_captaincook_gpu1_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# GPU 2 — BachVid alone
CUDA_VISIBLE_DEVICES=2 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets captaincook --variants bachvid > gen_bachvid_captaincook_gpu2_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# GPU 3 — TeDiO + BachVid (the shipped combination; 'all' now equals this
# plus the dormant riflex, so a separate 'all' run is redundant)
CUDA_VISIBLE_DEVICES=3 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets captaincook --variants tedio+bachvid > gen_tedio-bachvid_captaincook_gpu3_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# ---- oops, GPUs 4–7 ----

# GPU 4 — baseline
CUDA_VISIBLE_DEVICES=4 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets oops --variants baseline > gen_baseline_oops_gpu4_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# GPU 5 — TeDiO alone
CUDA_VISIBLE_DEVICES=5 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets oops --variants tedio > gen_tedio_oops_gpu5_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# GPU 6 — BachVid alone
CUDA_VISIBLE_DEVICES=6 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets oops --variants bachvid > gen_bachvid_oops_gpu6_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# GPU 7 — TeDiO + BachVid
CUDA_VISIBLE_DEVICES=7 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets oops --variants tedio+bachvid > gen_tedio-bachvid_oops_gpu7_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

To re-test FreeLong later (e.g. after retuning its window/cutoff), add:

```bash
CUDA_VISIBLE_DEVICES=4 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --variants freelong,tedio+freelong+bachvid > gen_freelong-retest_gpu4_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

> **Retired: the reduced-resolution (480×272) LVSA/FreeLOC group.**
> The low-res runs (`generation_testing/lowres_480x272/...`) underperformed
> and were dropped from the sweep on 2026-07-20. The launch commands and
> caveats are archived in
> [OLD_GENERATION_PLUGINS.md](OLD_GENERATION_PLUGINS.md); existing
> `lowres_480x272` output trees are still parsed by the summarizer.

Useful additions per command:

- `--video-ids <id>` / `--datasets <name>` — pin the exact segment so every
  variant generates the *same* input (defaults already do: first segment of
  `scripts.run.datasets`).
- `--num-segments N` — more segments per variant.
- `--seed N` — change the seed of a new iteration.
- `--iteration N` — pin the iteration folder instead of auto-increment.

**Caveat:** don't launch the same *variant + dataset* pair twice
concurrently — both processes would write the same output files. Different
specs in parallel are safe, and so is the same spec on **different
datasets** (each dataset gets its own subfolder and its own
`summary.json`; if launched around the same time they simply share an
iteration number, which is harmless).

Monitor with `tail -f gen_*_gpu0_*.log` and `nvidia-smi`, or get a
one-shot progress estimate for every run at once (stdlib-only, parses the
logs; run from the repo root where the logs live):

```bash
python scripts/generation_pipeline_status.py            # gen_*.log + gen_testing.o*
watch -n 60 python scripts/generation_pipeline_status.py   # live view
```

It reports per run: state (RUNNING / DONE / FAILED / STALLED when the log
goes silent >15 min), variants completed vs planned, the in-flight
variant's segment / chunk / denoising step with s/it, and rough ETAs for
the current variant and the whole run.

### Running datasets in parallel

Every command accepts `--datasets <name>` (comma-separated;
default = `scripts.run.datasets` from the config, i.e. `captaincook`).
Configured datasets: `captaincook`, `holoassist`, `oops`, `assembly`.
To cover captaincook **and** oops simultaneously, launch the variant
matrix twice — same variants, different `--datasets`, different GPUs —
e.g. captaincook on GPUs 0–3 and oops on GPUs 4–7 (see the full command
list below). Iterations are counted per method (not per dataset), so an
`oops`-only run of a method whose captaincook runs reached iteration 2
lands in iteration 3 — the folder's `summary.json` always records which
dataset and segment it holds.

## 3½. Full-dataset runs

Three flags turn the per-segment testing setup into a full-dataset
campaign:

- `--num-segments 0` — ALL segments of the dataset (captaincook: 146,
  oops: 1439 after the completed-cache allowlist).
- `--iteration N` — pin one iteration folder for the whole campaign
  (pick a fresh number, e.g. `10`); required for sharding and for resume.
- `--skip-existing` — a segment whose output `.mp4` already exists in
  that iteration is skipped, so **relaunching the identical command
  resumes where it stopped** (essential: PBS interactive jobs die at the
  48 h walltime long before a full dataset finishes).
- `--shard k/M` — optional: process only segments with `index % M == k`,
  to split ONE variant+dataset across several GPUs (run the same command
  M times with k = 0…M−1, different `CUDA_VISIBLE_DEVICES`). Shards
  write `summary_shard<k>of<M>.json` so they never clobber each other.

**Scale estimate** (832×480, measured iteration-1/5 timings): captaincook
≈ 60–90 min per segment per variant → ~180 GPU-h per variant; oops
≈ 5–8 min per segment after the one-time model load → ~190 GPU-h per
variant. All four variants on both datasets ≈ **1500 GPU-hours** — about
8 days on 8 GPUs, or ~4 days with 2-way sharding on 16. Budget
accordingly (or trim with `--num-segments 200` etc.).

Full-dataset command matrix — one combination per GPU, iteration 10
(append `--shard 0/2` / `--shard 1/2` copies on extra GPUs to halve the
wall-clock; relaunch the same command to resume after a walltime kill):

```bash
cd /path/to/VideoWorldModelsOOD

# ---- captaincook (146 segments) ----
CUDA_VISIBLE_DEVICES=0 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets captaincook --num-segments 0 --iteration 10 --skip-existing --variants baseline > gen_full_baseline_captaincook_gpu0_$(date +%Y%m%d_%H%M%S).log 2>&1 &

CUDA_VISIBLE_DEVICES=1 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets captaincook --num-segments 0 --iteration 10 --skip-existing --variants tedio > gen_full_tedio_captaincook_gpu1_$(date +%Y%m%d_%H%M%S).log 2>&1 &

CUDA_VISIBLE_DEVICES=2 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets captaincook --num-segments 0 --iteration 10 --skip-existing --variants bachvid > gen_full_bachvid_captaincook_gpu2_$(date +%Y%m%d_%H%M%S).log 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets captaincook --num-segments 0 --iteration 10 --skip-existing --variants tedio+bachvid > gen_full_tedio-bachvid_captaincook_gpu3_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# ---- oops (1439 segments) ----
CUDA_VISIBLE_DEVICES=4 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets oops --num-segments 0 --iteration 10 --skip-existing --variants baseline > gen_full_baseline_oops_gpu4_$(date +%Y%m%d_%H%M%S).log 2>&1 &

CUDA_VISIBLE_DEVICES=5 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets oops --num-segments 0 --iteration 10 --skip-existing --variants tedio > gen_full_tedio_oops_gpu5_$(date +%Y%m%d_%H%M%S).log 2>&1 &

CUDA_VISIBLE_DEVICES=6 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets oops --num-segments 0 --iteration 10 --skip-existing --variants bachvid > gen_full_bachvid_oops_gpu6_$(date +%Y%m%d_%H%M%S).log 2>&1 &

CUDA_VISIBLE_DEVICES=7 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing --datasets oops --num-segments 0 --iteration 10 --skip-existing --variants tedio+bachvid > gen_full_tedio-bachvid_oops_gpu7_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

Sharded variant of any line (2 GPUs on one combination — same iteration,
different `k`):

```bash
CUDA_VISIBLE_DEVICES=0 nohup ... --num-segments 0 --iteration 10 --skip-existing --shard 0/2 --variants baseline > gen_full_baseline_captaincook_s0_gpu0_$(date +%Y%m%d_%H%M%S).log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup ... --num-segments 0 --iteration 10 --skip-existing --shard 1/2 --variants baseline > gen_full_baseline_captaincook_s1_gpu1_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

During the campaign, run the Box sync (§6) periodically from a login
node — it is diff-based and uploads whatever is finished; progress via
`python scripts/generation_pipeline_status.py` (§3).

## 4. Timing summary across all runs

Every run prints one machine-parseable line per generated video:

```
TIMING | variant=tedio+freelong | dataset=captaincook | segment=... | iteration=2 | elapsed_s=4530.12 | output=... | status=ok
```

Aggregate everything (logs + the per-iteration `summary.json` files in the
output tree) into one table with overhead vs the fastest baseline:

```bash
$PY scripts/summarize_generation_testing.py $CFG \
    --logs 'gen_*.log' --logs 'gen_testing.o*'
```

(Any env's python works — the script is stdlib-only. Add `--json runs.json`
or `--csv runs.csv` for exports.)

## 5. Which plugins actually do something (full res, 81-frame chunks)

| Plugin | Active? | Added compute (measured, 832×480×~230f) |
|---|---|---|
| tedio | yes | ~0% |
| freelong | **deprecated 2026-07-20** (moved to `plugins/deprecated/`; quality regression, iter 1) | ~+25% when on |
| bachvid | yes (multi-chunk segments only) | ~0% |
| riflex | dormant at ≤ native 81 frames | 0% |
| freeloc / lvsa | **retired 2026-07-20** (reduced-res only; underperformed — see [OLD_GENERATION_PLUGINS.md](OLD_GENERATION_PLUGINS.md)) | — |
| intent_align | off by default (experimental TTO) | ~10–15% when on |

A `riflex` variant produces baseline-identical videos at ≤81-frame
chunks — only worth running when extrapolating beyond native length.

## 6. Sync to Box (login node only)

Compute nodes can't reach Box; run this from a **login node**:

```bash
cd /path/to/VideoWorldModelsOOD
python scripts/sync_generation_testing_to_box.py $CFG
```

Diff-based (size compare) — safe to re-run any time; it only uploads
new/changed files.

## 7. Batch alternative (PBS)

The whole default sweep as one 1-GPU batch job (used for iteration 1):

```bash
qsub -P <project_id> scripts/pbs/generation_testing.pbs
```
