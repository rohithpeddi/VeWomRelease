<h1 align="center">
  🎬 Dreaming in Distribution: Understanding the Out-of-Distribution<br>Capabilities of Video Diffusion Models
</h1>

<p align="center">
  <strong>Rohith Peddi</strong><sup>1</sup>,
  <strong>Shravan Shanmugam</strong><sup>1</sup>,
  <strong>Likhitha Pallapothula</strong><sup>2</sup>,
  <strong>Ayush Shrivastava</strong><sup>3</sup>,
  <strong>Parag Singla</strong><sup>4</sup>,
  <strong>Vibhav Gogate</strong><sup>1</sup>
  <br>
  <sup>1</sup>UT Dallas &nbsp;·&nbsp; <sup>2</sup>Rzr Global &nbsp;·&nbsp; <sup>3</sup>UCLA &nbsp;·&nbsp; <sup>4</sup>IIT Delhi
</p>

<p align="center">
  <!-- TODO (arXiv): Replace href and badge label once the arXiv eprint ID is assigned -->
  <a href="#citation">
    <img src="https://img.shields.io/badge/arXiv-Coming_Soon-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv Paper (Coming Soon)">
  </a>
  &nbsp;
  <a href="https://video-world-ood.github.io/?seg=ood_oops_14171_seg0&tab=overall">
    <img src="https://img.shields.io/badge/Project_Website-Interactive_Videos-0F766E?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Website">
  </a>
  &nbsp;
  <a href="https://huggingface.co/datasets/video-world-ood/videos">
    <img src="https://img.shields.io/badge/Hugging_Face-Video_Gallery-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face Videos">
  </a>
  &nbsp;
  <a href="#citation">
    <img src="https://img.shields.io/badge/BibTeX-Citation-2196F3?style=for-the-badge&logo=google-scholar&logoColor=white" alt="Citation">
  </a>
</p>

<p align="center">
  <sub>🔄 Official repository for <strong>VeWomOOD</strong> and <strong>VeWomEval</strong> — exploring whether Video Diffusion Models can continue real-world scenes past a Point of No Return (PNR) into unintentional actions rather than defaulting to routine activity.</sub>
</p>

---

## 📌 TL;DR

**Video Diffusion Models (VDMs)** synthesize visually plausible motion, yet it remains unclear whether they can accurately continue an observed scene when impending physical cues point toward an **unintentional action** rather than routine activity. To investigate this gap, we introduce:

1. **VeWomOOD Dataset** — **1,487 Point-of-No-Return (PNR) frame-annotated videos** of real-world unintentional actions curated from **OOPS** (1,373 segments) and **CaptainCook4D** (114 procedural segments), splitting each clip into strictly pre-PNR observed context ($\mathcal{C}$) and held-out future ($Y^*$).
2. **Two Inference-Time Generation Axes** — evaluating frozen open-weight (**Wan-VACE**, **Cosmos3-Super**, **LTX-2.3/2.5**) and closed-weight (**Wan-2.7**, **PixVerse**) VDMs along:
   - **Denoising Trajectory Steering:** a training-free **Combined Steering** module integrating enhanced temporal motion smoothing (**TeDiO++**), anchor identity caching (**BachVid++**), and retrieval-gated cross-chunk memory alignment (**MemAlignTTO**).
   - **Prompt Conditioning:** a two-stage agentic planning-and-verification framework that infers hierarchical semantic guidance (early unintentional-action alerts, L1 global events, L2 timestamped interactions, and L3 unlocalized scene-graph transitions) strictly from pre-PNR context across six deterministic prompt arms.
3. **VeWomEval Framework** — pairing a two-phase **Planner–Controller–Verifier** agentic evaluator (grounded in 22 vision-foundation-model perception tools and 17 deterministic physics skills), an MLLM-free **12-axis perception scorer**, and the **VeWomEval Dataset** of 4,096 human-reviewed continuations.

**Key Finding:** Without explicit semantic guidance, frozen VDMs preserve scene appearance yet systematically steer dynamics back toward calm, routine actions; conversely, pre-PNR semantic guidance substantially shifts continuations toward the impending unintentional outcomes.

---

## 📢 News & Updates

- **[Nov 2026]** — Released the [Interactive Project Website](https://video-world-ood.github.io/?seg=ood_oops_14171_seg0&tab=overall) featuring side-by-side continuations across **Wan-2.7**, **Cosmos3-Super**, **Wan-VACE**, and **PixVerse** over 580 benchmark segments.
- **[Nov 2026]** — Released the full **VeWomOOD** generation, pre-PNR agentic anticipation, denoising trajectory steering, 22-step perception evaluation, and Physion-Eval MLLM SFT/GRPO training codebase.

---

## 📋 TODO — Upcoming Releases

- [x] Interactive comparison website & hosted video gallery ([video-world-ood.github.io](https://video-world-ood.github.io/?seg=ood_oops_14171_seg0&tab=overall))
- [x] **VeWomOOD** PNR benchmark annotations (`annotations/oops_pnr.json`, `annotations/captaincook_pnr.json`)
- [x] Training-free **Denoising Trajectory Steering** modules (`TeDiO++`, `BachVid++`, `MemAlignTTO`) for Wan-VACE & Cosmos3-Super
- [x] Two-stage pre-PNR **Agentic Early Detection & Hierarchical Forecasting** pipeline + 6-arm deterministic prompt compiler
- [x] **VeWomEval** 22-step perception pipeline, 17 physics skills, Planner–Controller–Verifier agentic evaluator, and v4 anchored 12-axis scorer
- [x] Multi-backbone physics MLLM **SFT + GRPO** fine-tuning suite (`Qwen3-VL-8B`, `Qwen3.8-27B`, `Muse-Glimmer-30B`)
- [ ] Release arXiv preprint & full supplementary material (link update coming soon)
- [ ] Release one-command download scripts for pre-extracted **VeWomOOD** video segments and PNR-truncated perception caches
- [ ] Release the **VeWomEval Dataset** (4,096 human-annotated continuations across $\text{VeWomOOD}_{\mathbf{A}}$)
- [ ] Release fine-tuned physics MLLM checkpoints on Hugging Face

---

## 🔍 Overview (Main Paper Figures)

### 1. Problem Formulation: Out-of-Distribution Continuation Past the Point of No Return

<p align="center">
  <img src="assets/figures/fig1_overview.png" width="100%" alt="Overview: Observed Video up to the Point of No Return (PNR) fed to a frozen World Model to predict the Anticipated Future">
</p>

**Figure 1 — Overview.** **Left:** An input video begins with a routine *Intentional Action* (gray segment) followed by the *Observed Onset of an Unintentional Action* (orange segment), terminating at the human-annotated **Point of No Return (PNR)** (blue marker, where physical recovery is no longer possible). **Center:** A frozen Video Diffusion Model observes strictly the pre-PNR video context ($\mathcal{C}$). **Right:** The model synthesizes the *Anticipated Future* — predicting how the unintentional action unfolds after the PNR.

---

### 2. End-to-End Task Setup: Understand, Generate, and Evaluate

<p align="center">
  <img src="assets/figures/fig2_task.png" width="100%" alt="Task Setup: (a) Video Context vs Hidden Future, (b) Understand via Agentic MLLM, (c) Generate via Closed/Open VDMs, (d) Evaluate via Agentic Evaluation System">
</p>

**Figure 2 — Overview of Task Setup.** **(a) Video:** Each segment is partitioned at the PNR into observed pre-PNR context and a held-out future used exclusively for evaluation. **(b) Understand:** An agentic MLLM inspects strictly the pre-PNR context and perception caches to infer verified hierarchical semantic guidance $A(\mathcal{C})$. **(c) Generate:** Compiled prompts $\Phi_\ell(A(\mathcal{C}))$ condition frozen VDMs across *Closed Models* (**Wan-2.7**, **PixVerse**), *Open Models — Probe 1* (**Denoising Trajectory Steering**), and *Open Models — Probe 2* (**Prompt Conditioning**). **(d) Evaluate:** The **VeWomEval** system compares the *Real Future* and *Generated Future* across event fidelity, physical plausibility, and divergence horizon.

---

### 3. VeWomOOD & VeWomEval Datasets

<p align="center">
  <img src="assets/figures/fig3_dataset.png" width="100%" alt="Overview of the VeWomOOD Dataset and the VeWomEval Dataset">
</p>

**Figure 3 — Overview of the VeWomOOD and VeWomEval Datasets.** **(a) VeWomOOD Dataset (top):** Curated across **1,487 segments** from *OOPS* (1,373 abrupt third-person unintentional actions; median duration 3.15 s, PNR at 51%) and *CaptainCook4D* (114 extended egocentric cooking errors; median duration 12.6 s, PNR at 39%), validated via double-annotated PNR boundaries ($|\Delta s_{\mathrm{pnr}}| = 0.03\text{ s}$, $\mathrm{tIoU}_{w=4} = 0.87$). **(b) VeWomEval Dataset (bottom, steps 1–5):** Structured five-step review protocol over 4,096 generated continuations on the 510-segment cross-generator subset $\text{VeWomOOD}_{\mathbf{A}}$, capturing whole-clip narrations, localized `C1`–`C8` physical anomalies, outcome divergences, a physical realism gate, and seven semantic/appearance fidelity axes.

---

### 4. Axis 1 — Denoising Trajectory Steering (`Combined Steering`)

<p align="center">
  <img src="assets/figures/fig4_plugins.png" width="100%" alt="Denoising Trajectory Steering Module: Token Flow and TeDiO++, BachVid++, and MemAlignTTO Steering Modules">
</p>

**Figure 4 — Denoising Trajectory Steering Module.** **(a) Token Flow (top):** During rolling-window V2V continuation, reference frame `R`, context latents, and noisy generated latents $z_{\mathrm{gen}}$ traverse frozen DiT blocks where self-attention hosts three training-free hooks while decoupling feature reading from latent writing (updating only $z_{\mathrm{gen}}$ to prevent PNR seams). **(b) Steering Modules (bottom):**
- **TeDiO++** (*left*): pools per-frame self-attention inputs, measures Gaussian-band diagonal concentration, and applies 1D temporal Gaussian latent smoothing when frame-to-frame coherence drops.
- **BachVid++** (*center*): caches first-chunk context anchor outputs $O^{(0)}_\zeta[\Omega_{\mathrm{anc}}]$ on CPU every third denoising step and blends them into subsequent chunks ($m \ge 1$) to preserve actor and scene identity.
- **MemAlignTTO** (*right*): banks spatially pooled shallow self-attention keys across chunks and takes an age-ramped, mutual-nearest-neighbor, static-token-gated gradient step pulling $z_{\mathrm{gen}}$ toward top-8 retrieved bank keys without snapping irreversible post-PNR actions back to pre-PNR states.

---

### 5. Axis 2 — Pre-PNR Agentic Semantic Guidance & Prompt Compilation

<p align="center">
  <img src="assets/figures/fig5_anticipation.png" width="100%" alt="Semantic Guidance and Prompt Compilation: Early Detection over 8 Tools, Coarse-to-Fine L1/L2/L3 Loops, and 6-Arm Deterministic Compiler">
</p>

**Figure 5 — Semantic Guidance and Prompt Compilation.** **(a) What the Agent Sees (top):** Observing strictly the pre-PNR context clip $\mathcal{C}$ and eight PNR-truncated perception tools (SAM3 objects, motion, contacts, RCC-8 spatial relations, human pose, metric depth, point tracks, and scene graphs), Stage 1 (*Early Detection*) perceives expectation rules, detects impending failure cues, and reflects over tool evidence to emit an unintentional-action alert ($e$). **(b) What the Agent Writes (bottom):** Stage 2 (*Hierarchical Forecasting*) executes a coarse-to-fine **Plan–Observe–Reflect–Replan** loop with `P(True)` confidence and $>50\%$ valid-frame gates across **L1** (global event), **L2** (3 Hz interaction tuples), and **L3** (unlocalized scene-graph transitions). A deterministic compiler ($\Phi_\ell$, zero secondary LLM calls) formats $A(\mathcal{C})$ into six prompt arms: `Baseline`, `Detection-text`, `Event-text`, `Anticipation-text`, `Interaction-chunked`, and `SG-chunked`.

---

### 6. VeWomEval Protocol: Two-Phase Agentic Video Evaluator

<p align="center">
  <img src="assets/figures/fig6_evaluation.png" width="100%" alt="Two-Phase Architecture of the Agentic Video Evaluator: Phase A Reference-Only Planner & Calibration Freeze, Phase B DTW Alignment & Blinded Verifier">
</p>

**Figure 6 — Two-Phase Architecture of the Agentic Video Evaluator.** **(a) Phase A — Reference Video Only (top):** Observing strictly the real video and its cached perception outputs, the **Planner** proposes segment-specific phenomena and checks, calibrates ceiling vs. floor separation on intact vs. corrupted clips, sets anchor thresholds, and freezes the evaluation agenda before inspecting any candidate rollout. **(b) Phase B — Each Generated Video (bottom):** The **Controller** aligns post-PNR tempo via bounded Dynamic Time Warping (DTW), aggregates multi-source check votes (separating `indeterminate` / `missing` perception from physical `violation`), runs two order-randomized blinded **Verifier** looks, and outputs $[0, 1]$ intervals across **Reference Fidelity (RF)**, **Physical Plausibility (PP)**, **Visual/Temporal Quality (VQ)**, and **Conditioning Adherence (CA)** alongside a three-way event verdict.

---

### 7. Qualitative Comparison: Unguided Rollouts vs. Pre-PNR Detection Guidance

<p align="center">
  <img src="assets/figures/fig7_cond_backbone.png" width="100%" alt="Prediction-free vs. Unintentional-Action-Conditioned Rollouts across Wan-VACE, Cosmos3, Wan-2.7, and PixVerse on OOPS Segment 12450">
</p>

**Figure 7 — Prediction-Free vs. Unintentional-Action-Conditioned Rollouts (`ood_oops_12450_seg0`).** Under *baseline/zero-shot* prompts (*left*), all four generators (**Wan-VACE**, **Cosmos3-Super**, **Wan-2.7**, and **PixVerse**) revert to calm table-side routine motion rather than following the backward loss-of-balance cue at the PNR. Supplying the pre-PNR *detection-text* alert (*right*) steers **Wan-2.7**, **Wan-VACE**, and **Cosmos3-Super** to synthesize the impending backward chair fall.

---

## 🎬 Task Showcase — Video Continuations Across VDMs

Explore all **580 multi-model benchmark segments** interactively on our project website:
👉 **[https://video-world-ood.github.io/?seg=ood_oops_14171_seg0&tab=overall](https://video-world-ood.github.io/?seg=ood_oops_14171_seg0&tab=overall)**

Each synchronized 2×5 grid below shows:
- **Column 1:** *Observed Pre-PNR Context ($\mathcal{C}$)* (top — held at the PNR frame once input ends) and *Real Continuation ($\mathcal{C} \oplus Y^*$)* (bottom — ground-truth unintentional action).
- **Columns 2–5:** *Zero-Shot / Baseline (Unguided)* (top row) vs. *Detection-Guided (Pre-PNR Unintentional-Action Alert)* (bottom row) across **Wan-2.7**, **Cosmos3-Super**, **Wan-VACE**, and **PixVerse**.

### Example 1 — `ood_oops_14171_seg0` (OOPS)

<p align="center">
  <a href="https://video-world-ood.github.io/?seg=ood_oops_14171_seg0&tab=overall">
    <img src="assets/videos/showcase_oops_14171.gif" width="100%" alt="Synchronized VDM continuations on OOPS segment 14171">
  </a>
  <br>
  <sub>
    🔗 <a href="https://video-world-ood.github.io/?seg=ood_oops_14171_seg0&tab=overall"><strong>Open Interactive Player (Segment 14171)</strong></a>
    &nbsp;·&nbsp;
    🎞️ <a href="assets/videos/showcase_oops_14171.mp4">Download Synchronized Grid (<code>.mp4</code>)</a>
  </sub>
</p>

<details>
<summary><strong>📂 Individual Raw Clips for <code>ood_oops_14171_seg0</code> (<code>assets/videos/ood_oops_14171_seg0/</code>)</strong></summary>

| Clip Role / Model | Zero-Shot / Context | Pre-PNR Detection-Guided / Ground Truth |
|:---|:---|:---|
| **Reference** | [`context.mp4`](assets/videos/ood_oops_14171_seg0/context.mp4) *(pre-PNR input $\mathcal{C}$, 4.47 s)* | [`groundtruth.mp4`](assets/videos/ood_oops_14171_seg0/groundtruth.mp4) *(real continuation $\mathcal{C} \oplus Y^*$, 7.63 s)* |
| **Wan-2.7** *(closed)* | [`wan27_zero_shot.mp4`](assets/videos/ood_oops_14171_seg0/wan27_zero_shot.mp4) | [`wan27_detection.mp4`](assets/videos/ood_oops_14171_seg0/wan27_detection.mp4) |
| **Cosmos3-Super** *(open)* | [`cosmos3_zero_shot.mp4`](assets/videos/ood_oops_14171_seg0/cosmos3_zero_shot.mp4) | [`cosmos3_detection.mp4`](assets/videos/ood_oops_14171_seg0/cosmos3_detection.mp4) |
| **Wan-VACE** *(open)* | [`wan22_zero_shot.mp4`](assets/videos/ood_oops_14171_seg0/wan22_zero_shot.mp4) | [`wan22_detection.mp4`](assets/videos/ood_oops_14171_seg0/wan22_detection.mp4) |
| **PixVerse** *(closed)* | [`pixverse_zero_shot.mp4`](assets/videos/ood_oops_14171_seg0/pixverse_zero_shot.mp4) | [`pixverse_detection.mp4`](assets/videos/ood_oops_14171_seg0/pixverse_detection.mp4) |

</details>

---

### Example 2 — `ood_oops_12450_seg0` (OOPS · Main Paper Figure 7)

<p align="center">
  <a href="https://video-world-ood.github.io/?seg=ood_oops_12450_seg0&tab=overall">
    <img src="assets/videos/showcase_oops_12450.gif" width="100%" alt="Synchronized VDM continuations on OOPS segment 12450">
  </a>
  <br>
  <sub>
    🔗 <a href="https://video-world-ood.github.io/?seg=ood_oops_12450_seg0&tab=overall"><strong>Open Interactive Player (Segment 12450)</strong></a>
    &nbsp;·&nbsp;
    🎞️ <a href="assets/videos/showcase_oops_12450.mp4">Download Synchronized Grid (<code>.mp4</code>)</a>
  </sub>
</p>

---

### Example 3 — `ood_captaincook_103_seg0` (CaptainCook4D · Procedural Multi-Chunk Continuation)

<p align="center">
  <a href="https://video-world-ood.github.io/?seg=ood_captaincook_103_seg0&tab=overall">
    <img src="assets/videos/showcase_captaincook_103.gif" width="100%" alt="Synchronized VDM continuations on CaptainCook4D segment 103">
  </a>
  <br>
  <sub>
    🔗 <a href="https://video-world-ood.github.io/?seg=ood_captaincook_103_seg0&tab=overall"><strong>Open Interactive Player (CaptainCook4D Segment 103)</strong></a>
    &nbsp;·&nbsp;
    🎞️ <a href="assets/videos/showcase_captaincook_103.mp4">Download Synchronized Grid (<code>.mp4</code>)</a>
  </sub>
</p>

---

## 🛠️ Codebase & Pipelines

This repository is organized into four modular subsystems loaded **directly on GPUs** (`transformers`, `diffusers`, `vLLM`, and native pipelines):

| Subsystem | What it does | Architecture | How to run | Environment |
|---|---|---|---|---|
| **1. Early Detection** | Detect an imminent unintentional action from pre-PNR context → `mishap` + `boundary` | [EARLY_DETECTION.md](setup/EARLY_DETECTION.md) | [RUN_EARLY_DETECTION.md](setup/RUN_EARLY_DETECTION.md) | [INSTALL_EVALUATION.md](setup/INSTALL_EVALUATION.md) |
| **2. Textual Anticipation** | Hierarchically forecast L1 event → L2 interactions → L3 scene graph (Plan–Observe–Reflect–Replan) | [ANTICIPATION.md](setup/ANTICIPATION.md) | [RUN_ANTICIPATION.md](setup/RUN_ANTICIPATION.md) | [INSTALL_EVALUATION.md](setup/INSTALL_EVALUATION.md) |
| **3. Video Generation & Steering** | Continue pre-PNR clips across Wan-VACE, Cosmos3-Super, LTX-2.3/2.5, Wan2.2 I2V, and RunningHub APIs | [GENERATION.md](setup/GENERATION.md) · [GENERATION_PLUGINS.md](setup/GENERATION_PLUGINS.md) | [RUN_GENERATION.md](setup/RUN_GENERATION.md) | [INSTALL_GENERATION.md](setup/INSTALL_GENERATION.md) · [INSTALL_GEN_SEPARATE.md](setup/INSTALL_GEN_SEPARATE.md) |
| **4. VeWomEval & Physics FT** | 22-step perception cache, 17 physics skills, 12-axis anchored scorer, Planner–Verifier evaluator, & Physion SFT/GRPO | [EVALUATION.md](setup/EVALUATION.md) · [METRICS.md](setup/METRICS.md) · [AGENTIC_EVALUATION.md](setup/AGENTIC_EVALUATION.md) · [MLLM_FT_PHYSICS.md](setup/MLLM_FT_PHYSICS.md) | [RUN_EVALUATION.md](setup/RUN_EVALUATION.md) · [RUN_METRICS.md](setup/RUN_METRICS.md) | [INSTALL_EVALUATION.md](setup/INSTALL_EVALUATION.md) |

### Full Documentation Index (`setup/`)

| Pipeline / Topic | Architecture & Design | Commands & Operations |
|---|---|---|
| **Early Detection** | [EARLY_DETECTION.md](setup/EARLY_DETECTION.md) · [EARLY_DETECTION_DIAGRAMS.md](setup/EARLY_DETECTION_DIAGRAMS.md) | [RUN_EARLY_DETECTION.md](setup/RUN_EARLY_DETECTION.md) |
| **Textual Anticipation & Scoring** | [ANTICIPATION.md](setup/ANTICIPATION.md) · [ANTICIPATION_DIAGRAMS.md](setup/ANTICIPATION_DIAGRAMS.md) · [TEXTUAL_ANTICIPATION_SCORING.md](setup/TEXTUAL_ANTICIPATION_SCORING.md) · [RESTAR_LADDER_METRICS.md](setup/RESTAR_LADDER_METRICS.md) | [RUN_ANTICIPATION.md](setup/RUN_ANTICIPATION.md) |
| **API Reference Forecasting** | [API_ANTICIPATION.md](setup/API_ANTICIPATION.md) · [API_CACHE_COMPRESSION.md](setup/API_CACHE_COMPRESSION.md) | [RUN_API_ANTICIPATION.md](setup/RUN_API_ANTICIPATION.md) |
| **Video Generation & Plugins** | [GENERATION.md](setup/GENERATION.md) · [GENERATION_PLUGINS.md](setup/GENERATION_PLUGINS.md) · [GENERATION_PLUGINS_DIAGRAMS.md](setup/GENERATION_PLUGINS_DIAGRAMS.md) · [GENERATION_TESTING.md](setup/GENERATION_TESTING.md) | [RUN_GENERATION.md](setup/RUN_GENERATION.md) · [INSTALL_GENERATION.md](setup/INSTALL_GENERATION.md) · [INSTALL_GEN_SEPARATE.md](setup/INSTALL_GEN_SEPARATE.md) |
| **Backbone Tensor Codeflows** | [GEN_WAN_CONDITIONING.md](setup/codeflow/GEN_WAN_CONDITIONING.md) · [GEN_WAN_PLUGINS.md](setup/codeflow/GEN_WAN_PLUGINS.md) · [GEN_COSMOS_CONDITIONING.md](setup/codeflow/GEN_COSMOS_CONDITIONING.md) · [GEN_COSMOS_PLUGINS.md](setup/codeflow/GEN_COSMOS_PLUGINS.md) | — |
| **Perception Tools & Skills** | [EVALUATION.md](setup/EVALUATION.md) | [RUN_EVALUATION.md](setup/RUN_EVALUATION.md) · [INSTALL_EVALUATION.md](setup/INSTALL_EVALUATION.md) |
| **12-Axis Anchored Scoring** | [METRICS.md](setup/METRICS.md) | [RUN_METRICS.md](setup/RUN_METRICS.md) |
| **Agentic Evaluators** | [AGENTIC_EVALUATION.md](setup/AGENTIC_EVALUATION.md) · [AGENTIC_EVALUATION_PRO.md](setup/AGENTIC_EVALUATION_PRO.md) | `python -m evaluation.run_agentic_scoring` / `evaluation.run_agentic_pro` |
| **Physics MLLM Fine-Tuning** | [MLLM_FT_PHYSICS.md](setup/MLLM_FT_PHYSICS.md) | `python -m training.physics.sft_qwen3vl` / `grpo_qwen3vl` |

---

## 📂 Directory Structure

```text
VideoWorldModelsOOD/
├── README.md                           # Project overview, figures, showcase videos, and quickstart
├── annotations/                        # PNR benchmark annotations (oops_pnr.json, captaincook_pnr.json)
├── assets/
│   ├── figures/                        # Main-paper architecture & qualitative figures (Figures 1–7)
│   └── videos/                         # Synchronized VDM showcase GIFs & MP4 clips
├── anticipation/                       # Pre-PNR Early Detection + Hierarchical Textual Anticipation
│   ├── common/                         # Shared runner, frames, confidence probes, ThinkingCache, driver
│   ├── detection/                      # Stage 1: Early Detection pipeline (S1–S3)
│   ├── forecast/                       # Stage 2: Coarse-to-fine L1 → L2 → L3 loop
│   └── groundtruth/                    # API-based reference annotations (Gemini / Qwen3-VL)
├── models/
│   ├── vid_gen/                        # Wan2.2 I2V, Wan-VACE, Cosmos3-Super, LTX-2.3/2.5, prompt compiler
│   │   └── plugins/                    # TeDiO++, BachVid++, MemAlignTTO, RIFLEx, UGFuture, IntentAlign
│   ├── img_gen/                        # FLUX.2-dev, CogView4-6B, Qwen-Image-Edit
│   └── vlms/                           # Qwen3.6, Qwen3-VL / Qwen3.8 physics wrappers, context compressor
├── runninghub/                         # Closed-source video extension runners (Wan-2.7, PixVerse)
├── evaluation/                         # VeWomEval perception, physics skills, scoring, & agentic evaluators
│   ├── run_tools.py                    # 6-phase, 22-step batch perception pipeline
│   ├── run_evaluation.py               # 17 deterministic physics & spatial logic skills
│   ├── run_scoring.py                  # 12-axis comparative scorer (v1–v4 anchored profiles)
│   ├── run_agentic_scoring.py          # Two-phase Planner–Controller–Verifier agentic evaluator
│   ├── run_agentic_pro.py              # Anomaly / Interaction / Event explanation-based evaluator
│   ├── tools/                          # SAM3, DA3, BoxerNet, VitPose, CoTracker3, MEMFOF, ZeroMSF, CLIP, V-JEPA 2
│   ├── skills/                         # Core physics, RCC-8 spatial, permanence, & material skills
│   ├── scoring/                        # Axes A–M, DTW alignment, anchor calibration, aggregation
│   └── agentic/                        # Planner, calibration freeze, DTW controller, blinded verifier
├── training/
│   └── physics/                        # Multi-node DDP SFT, LoRA export, on-policy GRPO, & inference
├── dataloader/                         # CaptainCook4D, OOPS, and HoloAssist PNR dataset loaders & Box sync
├── configs/                            # Hierarchical YAML configs (_parent inheritance) across all pipelines
├── scripts/                            # Entry-point runners, prompt compilers, cache utilities, & ablations
└── setup/                              # Architecture docs, runbooks, requirements, & model download scripts
```

---

## 🚀 Quick Start

### 1. Environment Installation

Generation and evaluation use separate conda environments so diffusion and vLLM/perception dependencies stay conflict-free:

| Environment | Setup Guide | Purpose |
|:---|:---|:---|
| `vewom_wan` / `vewom_cosmos` / `vewom_ltx25` / `vewom_gen` | [INSTALL_GEN_SEPARATE.md](setup/INSTALL_GEN_SEPARATE.md) · [INSTALL_GENERATION.md](setup/INSTALL_GENERATION.md) | Open-weight V2V & I2V video generation (**Wan-VACE**, **Cosmos3-Super**, **LTX-2.5**, **LTX-2.3**, **Wan2.2**) |
| `vewom_eval` | [INSTALL_EVALUATION.md](setup/INSTALL_EVALUATION.md) | **Early Detection**, **Textual Anticipation**, 22-step perception cache, 12-axis scoring, & **Agentic Evaluation** |

### 2. Core Pipeline Commands

All model weights and dataset paths are resolved from your machine config (`configs/generation/generation_utd.yaml` or `configs/generation/generation_pragya.yaml`, and `configs/evaluation/evaluation_utd.yaml` or `configs/evaluation/evaluation_pragya.yaml`).

```bash
# 1. Pre-PNR Perception Cache + Early Detection + Hierarchical Forecasting
python -m evaluation.run_tools --dataset oops --config configs/evaluation/evaluation_utd.yaml
python scripts/run_early_detection.py --config configs/anticipation/config_utd.yaml --setting agentic
python scripts/run_anticipation.py --config configs/anticipation/config_utd.yaml --setting agentic

# 2. V2V Continuation with Pre-PNR Semantic Guidance + Combined Steering (TeDiO++ / BachVid++ / MemAlignTTO)
python scripts/run_generation_anticipation_guided.py \
    --config configs/generation/generation_pragya_wan.yaml \
    --conditioning interaction_chunked \
    --variants baseline,tedio+bachvid+memalign

# 3. 12-Axis Anchored Scoring & Two-Phase Agentic Video Evaluation
python -m evaluation.run_scoring \
    --original-cache /path/to/VideoWorldOODCache/oops \
    --generated-cache /path/to/GeneratedToolCache/oops \
    --weights configs/evaluation/scoring_weights_v4_anchored.yaml \
    --anchors results/v4_wan22/anchors_oops.json \
    --output outputs/scores_oops.json

python -m evaluation.run_agentic_scoring --dry-run
```

### 3. Model Smoke Tests

```bash
# List or smoke-test individual local model wrappers
python scripts/test_all_models.py --list
python scripts/test_all_models.py --model wan22-i2v --model ltx23
```

---

## 💻 Hardware & Model Reference

| Model | Role | Native Resolution / Frames | Min GPU VRAM | License |
|:---|:---|:---|:---|:---|
| **Wan2.1-VACE-14B** (`wan22_vace`) | Open V2V Continuation + Steering | 832 × 480 · 81f @ 16 fps | 80 GB (1×A100) | Apache 2.0 |
| **Cosmos3-Super** (`cosmos3_super`) | Open 64B MoT V2V Continuation | 832 × 480 · 241f @ 24 fps | 80 GB (1×A100) | NVIDIA Open Model |
| **LTX-2.5 / LTX-2.3** (`ltx25`, `ltx23`) | Open 22B Audio-Video DiT | 768 × 512 · 121f / 97f @ 24 fps | 24–48 GB | LTX Community |
| **Wan2.2-I2V-A14B** (`wan22`) | Open I2V Continuation (14B active MoE) | 832 × 480 · 81f @ 16 fps | 80 GB (1×A100) | Apache 2.0 |
| **Wan-2.7 / PixVerse** (`runninghub/`) | Closed Video Extension APIs | API-native (24–30 fps) | API-hosted | Commercial API |
| **InternVL3.5-8B / Qwen2.5-VL-7B** | Pre-PNR Agentic Forecaster & Tool VLM | Multi-frame / `vLLM` | 16–24 GB | Apache 2.0 / Open |
| **Qwen3-VL-8B / Qwen3.8-27B / Muse-30B** | Agentic Video Evaluator & Physion SFT/GRPO | Video + Multi-frame | 24–80 GB | Apache 2.0 / Open |

---

## 🙏 Acknowledgements

This project builds upon several outstanding open-source datasets, foundation models, and toolkits. We thank the authors of [CaptainCook4D](https://captaincook4d.github.io/), [OOPS!](https://oops.cs.columbia.edu/), [Physion](https://physion-benchmark.github.io/), [Wan](https://github.com/Wan-Video/Wan2.1), [Cosmos](https://github.com/nvidia-cosmos), [LTX-Video](https://github.com/Lightricks/LTX-Video), [SAM 3](https://github.com/facebookresearch/sam3), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [CoTracker3](https://github.com/facebookresearch/co-tracker), [V-JEPA 2](https://github.com/facebookresearch/vjepa2), [VBench](https://github.com/Vchitect/VBench), [TeDiO](https://arxiv.org/abs/2602.05986), and [vLLM](https://github.com/vllm-project/vllm) for releasing their models and code.

---

## <a name="citation"></a>📄 Citation

Coming Soon

<!-- TODO (arXiv): Uncomment and add eprint ID once the arXiv paper is live
If you find **VeWomOOD**, **VeWomEval**, or our inference-time steering and anticipation pipelines useful in your research, please consider citing:

```bibtex
@misc{peddi2026dreamingindistribution,
      title={Dreaming in Distribution: Understanding the Out-of-Distribution Capabilities of Video Diffusion Models},
      author={Rohith Peddi and Shravan Shanmugam and Likhitha Pallapothula and Ayush Shrivastava and Parag Singla and Vibhav Gogate},
      year={2026},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://video-world-ood.github.io/}
}
```
-->
