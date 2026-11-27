"""
IntentAlign Plugin — latent/intention alignment via cross-attention guidance.

Training-free, inference-time alignment of the *generated-region latent
tokens* with the *textual intention tokens* (the anticipated future) of
the prompt.  There is no pre-existing common space between Wan's video
latents and UMT5 text embeddings — the DiT's own cross-attention
projections ARE the pretrained latent↔text bridge, so alignment is
measured on the cross-attention responses of intention tokens over the
predicted-region video tokens, and latents are nudged by gradient steps
on that measurement.

References (mechanism precedents, images):
    Chefer et al., "Attend-and-Excite: Attention-Based Semantic Guidance
    for Text-to-Image Diffusion Models" (SIGGRAPH 2023).
    Epstein et al., "Diffusion Self-Guidance for Controllable Image
    Generation" (NeurIPS 2023).

Two loss terms over the shallow ("query") blocks' cross-attention:

1. **Salience** — each key intention token group (event phrase) must
   achieve high *relative* attention mass somewhere in the generated
   (post-PNR, white-mask) region.  Prevents the model from ignoring the
   anticipated event and merely continuing appearance.
2. **Temporal ordering** — when an event carries a temporal window
   (fractions of the generated span), its attention mass over latent
   frames should concentrate inside that window.  Layout guidance in
   *time*: aligns not just what happens but when.

Guidance mechanics: the main denoising forward runs untouched.  At
selected steps, the step callback re-runs a **truncated forward**
(patch-embed + first ``query_blocks`` DiT blocks, early-exited) with
gradients enabled on a clone of the latents, computes the losses from
the captured cross-attention, and takes ``inner_steps`` normalized
gradient steps on the generated-region latent frames only.  The main
pipeline runs under ``torch.inference_mode()``; the re-forward escapes
it via ``torch.inference_mode(False)`` + cloning (the documented
escape hatch for inference tensors).

Modes:
    ``guide``    — gradient guidance (default).
    ``diagnose`` — no guidance; captures per-event temporal attention
                   profiles from the *main* forward (cond branch) and
                   dumps them at teardown for offline inspection —
                   run this first to check whether Wan's cross-attention
                   localizes intention semantics at all (see
                   ``scripts/run_intent_attn_diagnostic.py``).

Unlike every other plugin, IntentAlign wraps **cross**-attention
(``attn2``) — the temporal self-attention filter deliberately does not
apply here.

Overhead (guide): roughly ``(query_blocks / total_blocks) x 3`` extra
transformer cost per guided step (truncated forward + backward), plus
the VACE control stream.  Defaults (6/40 blocks, every 2nd step over
the first half of denoising) ≈ +10–15% per chunk.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from models.vid_gen.plugins.base import (
    InferencePlugin, iter_pipe_transformers,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested on CPU — keep torch-only, no pipeline objects)
# ---------------------------------------------------------------------------

# Minimal stopword list for auto keyword extraction (fallback when no
# structured events are provided).
_STOPWORDS = frozenset("""
a an and are as at be been being by for from has have he her his how in into
is it its of on onto or she that the their then there they this to was were
what when where which while who will with would continues continue video
scene camera shot frame footage
""".split())


def extract_auto_keywords(prompt: str, max_terms: int = 8) -> List[str]:
    """Fallback intention terms: distinct content words from the prompt.

    Used when no structured events are available — enables the salience
    loss (Tier 1) without temporal windows.
    """
    words = re.findall(r"[A-Za-z]+", prompt or "")
    seen: List[str] = []
    for w in words:
        lw = w.lower()
        if len(lw) < 4 or lw in _STOPWORDS or lw in seen:
            continue
        seen.append(lw)
        if len(seen) >= max_terms:
            break
    return seen


def find_subsequence(haystack: Sequence[int], needle: Sequence[int]) -> int:
    """Index of the first occurrence of ``needle`` in ``haystack``, or -1."""
    n, m = len(haystack), len(needle)
    if m == 0 or m > n:
        return -1
    for i in range(n - m + 1):
        if list(haystack[i:i + m]) == list(needle):
            return i
    return -1


@dataclass
class TokenGroup:
    """One intention unit: an event phrase mapped to prompt token indices."""

    label: str
    token_indices: List[int]
    # Temporal window as fractions of the GENERATED span, or None.
    window: Optional[Tuple[float, float]] = None


def build_token_groups(
    tokenize_fn,
    prompt: str,
    events: Optional[List[Dict[str, Any]]],
    max_auto_terms: int = 8,
) -> Tuple[List[TokenGroup], int]:
    """Map event phrases (or fallback keywords) to prompt token indices.

    Parameters
    ----------
    tokenize_fn : callable
        ``tokenize_fn(text) -> list[int]`` WITHOUT special tokens.
    prompt : str
        The positive prompt as passed to the pipeline.
    events : list of dict, optional
        Each ``{"phrase": str, "start": float, "end": float}`` — start/end
        are fractions of the generated span ([0, 1]); either may be absent.

    Returns
    -------
    (groups, n_prompt_tokens)
        Token indices are positions in the *unpadded* prompt token ids;
        ``n_prompt_tokens`` is the unpadded length (the "content" span
        inside the padded 512-token text sequence).

    Matching strategy: try the whole phrase as a token subsequence; fall
    back to per-content-word matching (tolerates paraphrase drift between
    the event text and the prompt text).  Unmatched events are dropped.
    """
    prompt_ids = list(tokenize_fn(prompt or ""))
    n_prompt_tokens = len(prompt_ids)
    groups: List[TokenGroup] = []

    def _window_of(ev: Dict[str, Any]) -> Optional[Tuple[float, float]]:
        s, e = ev.get("start"), ev.get("end")
        if s is None or e is None:
            return None
        s, e = float(s), float(e)
        if not (0.0 <= s < e <= 1.0 + 1e-6):
            return None
        return (s, min(e, 1.0))

    if events:
        for ev in events:
            phrase = (ev.get("phrase") or "").strip()
            if not phrase:
                continue
            indices: List[int] = []
            phrase_ids = list(tokenize_fn(phrase))
            pos = find_subsequence(prompt_ids, phrase_ids)
            if pos >= 0:
                indices = list(range(pos, pos + len(phrase_ids)))
            else:
                # Per-word fallback (content words only).
                for word in re.findall(r"[A-Za-z]+", phrase):
                    if len(word) < 3 or word.lower() in _STOPWORDS:
                        continue
                    wids = list(tokenize_fn(word))
                    wpos = find_subsequence(prompt_ids, wids)
                    if wpos >= 0:
                        indices.extend(range(wpos, wpos + len(wids)))
            indices = sorted(set(indices))
            if indices:
                groups.append(TokenGroup(
                    label=phrase[:80],
                    token_indices=indices,
                    window=_window_of(ev),
                ))
    else:
        for word in extract_auto_keywords(prompt, max_terms=max_auto_terms):
            wids = list(tokenize_fn(word))
            pos = find_subsequence(prompt_ids, wids)
            if pos >= 0:
                groups.append(TokenGroup(
                    label=word,
                    token_indices=list(range(pos, pos + len(wids))),
                ))

    return groups, n_prompt_tokens


def derive_event_windows(
    predicted_continuation: Dict[str, str],
    chunk_start_s: float,
    chunk_duration_s: float,
    anchor_spacing_s: float = 10.0,
) -> List[Dict[str, Any]]:
    """Derive per-chunk events from a world-state ``predicted_continuation``.

    The context-compression VLM predicts the continuation at coarse
    anchors (``"+10s"``, ``"+20s"``, ``"+30s"`` — seconds after PNR).
    Anchor ``+Ns`` is taken to describe the span ``[N - spacing, N]``
    seconds post-PNR.  Each anchor whose span intersects this chunk's
    generated span becomes one event with a window in chunk fractions.

    Returns a list of ``{"phrase", "start", "end"}`` dicts (chunk-local
    fractions), suitable for :func:`build_token_groups`.
    """
    if not predicted_continuation or chunk_duration_s <= 0:
        return []

    chunk_end_s = chunk_start_s + chunk_duration_s
    events: List[Dict[str, Any]] = []
    for key, phrase in predicted_continuation.items():
        if not phrase or not isinstance(phrase, str):
            continue
        m = re.match(r"^\+?\s*(\d+(?:\.\d+)?)\s*s$", str(key).strip())
        if not m:
            continue
        anchor = float(m.group(1))
        span_lo = max(0.0, anchor - anchor_spacing_s)
        span_hi = anchor
        lo = max(span_lo, chunk_start_s)
        hi = min(span_hi, chunk_end_s)
        if hi <= lo:
            continue
        events.append({
            "phrase": phrase,
            "start": (lo - chunk_start_s) / chunk_duration_s,
            "end": (hi - chunk_start_s) / chunk_duration_s,
        })
    events.sort(key=lambda e: e["start"])
    return events


def window_to_frames(
    start_frac: float, end_frac: float, n_frames: int,
) -> Tuple[int, int]:
    """Convert a fractional window to inclusive latent-frame indices."""
    if n_frames < 1:
        return 0, 0
    f0 = min(max(int(math.floor(start_frac * n_frames)), 0), n_frames - 1)
    f1 = min(max(int(math.ceil(end_frac * n_frames)) - 1, f0), n_frames - 1)
    return f0, f1


def salience_loss(
    rel_mass: torch.Tensor,
    top_frac: float = 0.02,
) -> torch.Tensor:
    """Salience loss over relative attention mass.

    Parameters
    ----------
    rel_mass : torch.Tensor
        ``(G, S)`` — for each group g and generated-region video token i,
        the fraction of that token's text attention devoted to group g
        (relative to all content tokens), in [0, 1].
    top_frac : float
        Fraction of the strongest tokens whose mean defines the group's
        salience (a smoothed max — pure max is noisy under bf16).

    A group is "satisfied" when some video tokens devote most of their
    text attention to it: ``L = mean_g (1 - s_g)^2``.
    """
    G, S = rel_mass.shape
    if G == 0 or S == 0:
        return rel_mass.new_zeros(())
    k = max(1, int(round(S * top_frac)))
    s = rel_mass.topk(k, dim=-1).values.mean(dim=-1)  # (G,)
    return ((1.0 - s) ** 2).mean()


def ordering_loss(
    frame_mass: torch.Tensor,
    windows: List[Optional[Tuple[float, float]]],
) -> torch.Tensor:
    """Temporal ordering loss: attention mass outside each event's window.

    Parameters
    ----------
    frame_mass : torch.Tensor
        ``(G, F)`` — per-group attention mass per generated latent frame
        (any positive scale; normalized internally per group).
    windows : list
        Per-group ``(start_frac, end_frac)`` or ``None`` (group skipped).
    """
    G, F = frame_mass.shape
    losses = []
    for g in range(min(G, len(windows))):
        win = windows[g]
        if win is None or F < 1:
            continue
        m = frame_mass[g]
        total = m.sum()
        if float(total) <= 0:
            continue
        p = m / (total + 1e-8)
        f0, f1 = window_to_frames(win[0], win[1], F)
        losses.append(1.0 - p[f0:f1 + 1].sum())
    if not losses:
        return frame_mass.new_zeros(())
    return torch.stack(losses).mean()


# ---------------------------------------------------------------------------
# Cross-attention capture
# ---------------------------------------------------------------------------

class _EarlyExit(Exception):
    """Raised by the truncation hook to stop the probe forward early."""


class IntentCrossAttnProcessor:
    """Wraps a cross-attention (``attn2``) processor of a query block.

    Passthrough unless the plugin is capturing.  When capturing, it
    replays the block's q/k projections (including q/k norms) to obtain
    the text-attention distribution of the video tokens, reduces it to
    per-intention-group quantities, and reports them to the plugin.
    The heavy ``(S_vid x S_txt)`` logits are never fully materialized —
    computation is chunked over heads.
    """

    _HEAD_CHUNK = 8

    def __init__(self, original_processor, plugin: "IntentAlignPlugin",
                 block_idx: int):
        self._original = original_processor
        self._plugin = plugin
        self._block_idx = block_idx

    def __call__(self, attn, hidden_states, *args, **kwargs):
        encoder_hidden_states = kwargs.get("encoder_hidden_states")
        if encoder_hidden_states is None and args:
            encoder_hidden_states = args[0]

        if (
            encoder_hidden_states is not None
            and self._plugin.capture_state is not None
        ):
            try:
                self._capture(attn, hidden_states, encoder_hidden_states)
            except Exception as e:  # noqa: BLE001 — never break generation
                self._plugin.warn_once(
                    f"IntentAlign: cross-attn capture failed at block "
                    f"{self._block_idx}: {e}"
                )

        return self._original(attn, hidden_states, *args, **kwargs)

    # -- capture core ----------------------------------------------------

    def _capture(self, attn, hidden_states, encoder_hidden_states) -> None:
        plugin = self._plugin
        mode = plugin.capture_state  # "probe" | "diagnose"
        if mode == "diagnose" and not plugin.is_cond_branch():
            return

        groups = plugin.groups
        if not groups or hidden_states.dim() != 3:
            return

        seq_len = hidden_states.shape[1]
        spatial = plugin.spatial_tokens_per_frame
        n_lat = plugin.num_latent_frames
        if not spatial or not n_lat:
            return
        offset = seq_len - n_lat * spatial
        if offset < 0 or offset % spatial != 0:
            plugin.warn_once(
                f"IntentAlign: sequence length {seq_len} does not align with "
                f"{n_lat} latent frames x {spatial} tokens — capture skipped."
            )
            return

        # Video-token slice: generated region for guidance, everything
        # (minus reference tokens) for diagnostics.
        ctx_lat = plugin.context_latent_frames or 0
        if mode == "probe":
            lo = offset + ctx_lat * spatial
            hi = offset + n_lat * spatial
        else:
            lo, hi = offset, offset + n_lat * spatial
        if hi <= lo:
            return

        # First batch row (probe re-runs cond branch only; diagnose is
        # gated to the cond call).
        hs = hidden_states[:1, lo:hi]

        # Probe mode keeps the attention maps in the autograd graph, so
        # spatially pool the queries first — otherwise the retained
        # (S_vid x S_txt) maps across query blocks cost many GB.
        eff_spatial = spatial
        if mode == "probe":
            P = max(1, int(plugin.spatial_pool))
            if P > 1 and spatial % P == 0:
                F_here = hs.shape[1] // spatial
                D = hs.shape[-1]
                hs = hs.view(1, F_here, spatial // P, P, D).mean(dim=3)
                hs = hs.reshape(1, F_here * (spatial // P), D)
                eff_spatial = spatial // P

        query = attn.to_q(hs)
        norm_q = getattr(attn, "norm_q", None)
        if norm_q is not None:
            query = norm_q(query)
        key = attn.to_k(encoder_hidden_states[:1])
        norm_k = getattr(attn, "norm_k", None)
        if norm_k is not None:
            key = norm_k(key)

        heads = attn.heads
        head_dim = query.shape[-1] // heads
        S_vid = query.shape[1]
        S_txt = key.shape[1]
        scale = 1.0 / math.sqrt(head_dim)

        q = query.view(1, S_vid, heads, head_dim)
        k = key.view(1, S_txt, heads, head_dim)

        # Head subsampling (evenly strided) — the probe does not need
        # all heads, and each retained head costs graph memory.
        n_probe = int(plugin.probe_heads or 0)
        if 0 < n_probe < heads:
            head_idx = torch.linspace(
                0, heads - 1, n_probe, device=q.device,
            ).round().long().unique()
            q = q.index_select(2, head_idx)
            k = k.index_select(2, head_idx)
            heads = q.shape[2]

        n_content = min(max(plugin.n_prompt_tokens, 1), S_txt)
        group_idx = [
            torch.as_tensor(
                [i for i in g.token_indices if i < S_txt],
                device=hs.device, dtype=torch.long,
            )
            for g in groups
        ]
        if all(gi.numel() == 0 for gi in group_idx):
            return

        # Accumulate relative group mass per video token, chunked over
        # heads so the full (S_vid x S_txt) map never exceeds a slice.
        rel_sum = None
        n_head_chunks = 0
        for h0 in range(0, heads, self._HEAD_CHUNK):
            h1 = min(h0 + self._HEAD_CHUNK, heads)
            qc = q[:, :, h0:h1].permute(0, 2, 1, 3)  # (1, Hc, S_vid, d)
            kc = k[:, :, h0:h1].permute(0, 2, 1, 3)  # (1, Hc, S_txt, d)
            logits = torch.matmul(qc, kc.transpose(-1, -2)).float() * scale
            probs = logits.softmax(dim=-1)  # (1, Hc, S_vid, S_txt)
            denom = probs[..., :n_content].sum(dim=-1)  # (1, Hc, S_vid)
            per_group = []
            for gi in group_idx:
                if gi.numel() == 0:
                    per_group.append(torch.zeros_like(denom))
                else:
                    mass = probs.index_select(-1, gi).sum(dim=-1)
                    per_group.append(mass / (denom + 1e-8))
            rel = torch.stack(per_group, dim=0)  # (G, 1, Hc, S_vid)
            rel = rel.mean(dim=2).squeeze(1)     # (G, S_vid) — head mean
            rel_sum = rel if rel_sum is None else rel_sum + rel
            n_head_chunks += 1

        rel_mass = rel_sum / max(n_head_chunks, 1)  # (G, S_vid)

        if mode == "probe":
            plugin.report_probe(self._block_idx, rel_mass, eff_spatial)
        else:
            # Diagnostics: reduce to per-latent-frame profile, detach.
            F_here = S_vid // eff_spatial
            profile = rel_mass.detach().view(
                -1, F_here, eff_spatial,
            ).mean(dim=-1)
            plugin.report_diagnostic(self._block_idx, profile)


# ---------------------------------------------------------------------------
# Plugin
# ---------------------------------------------------------------------------

class IntentAlignPlugin(InferencePlugin):
    """Latent/intention alignment via cross-attention gradient guidance.

    Configuration
    -------------
    enabled : bool
    mode : str
        ``"guide"`` (gradient guidance, default) or ``"diagnose"``
        (capture-only attention profiling).
    query_blocks : int
        Number of shallow DiT blocks whose cross-attention forms the
        probe (default 6).  The truncated probe forward runs exactly
        these blocks.
    guidance_lr : float
        Latent step size, applied to the RMS-normalized gradient
        (default 0.1 — latents are roughly unit-scale).
    inner_steps : int
        Gradient steps per guided denoising step (default 1).
    every_n_steps : int
        Guide every Nth denoising step (default 2).
    active_step_range : list of float
        Fraction of denoising steps to act on (default [0.0, 0.5] —
        structure forms early; late guidance mostly adds artifacts).
    w_salience, w_ordering : float
        Loss weights (defaults 1.0 / 0.5).
    salience_top_frac : float
        Top-token fraction defining group salience (default 0.02).
    max_auto_terms : int
        Keyword-fallback cap when no events are supplied (default 8).
    spatial_pool : int
        Spatial query pooling factor in probe mode (default 4) — bounds
        the graph-retained attention-map memory.
    probe_heads : int
        Number of evenly-strided attention heads to probe (default 16;
        0 = all heads).
    bidirectional : bool
        Also take a small step on the intention token embeddings
        (``prompt_embeds``) toward what is generable (default false).
        Requires the pipeline to accept ``prompt_embeds`` as a callback
        tensor input.
    embed_lr : float
        Step size for the bidirectional embedding update (default 1e-3).
    cfg_branch : str
        Which transformer call per step is the conditional branch —
        ``"first"`` (Wan pipelines) or ``"last"``.
    diagnostic_dir : str
        Where diagnose-mode dumps go (default
        ``outputs/intent_attn_diagnostics``).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._mode = str(config.get("mode", "guide")).lower()
        self._query_blocks = int(config.get("query_blocks", 6))
        self._lr = float(config.get("guidance_lr", 0.1))
        self._inner_steps = int(config.get("inner_steps", 1))
        self._every_n = max(1, int(config.get("every_n_steps", 2)))
        self._active_range = config.get("active_step_range", [0.0, 0.5])
        self._w_sal = float(config.get("w_salience", 1.0))
        self._w_ord = float(config.get("w_ordering", 0.5))
        self._top_frac = float(config.get("salience_top_frac", 0.02))
        self._max_auto_terms = int(config.get("max_auto_terms", 8))
        # Probe memory controls: pool this many spatial tokens per query
        # (probe mode only) and probe an evenly-strided head subset —
        # both bound the graph-retained attention-map memory.
        self.spatial_pool = int(config.get("spatial_pool", 4))
        self.probe_heads = int(config.get("probe_heads", 16))
        self._bidirectional = bool(config.get("bidirectional", False))
        self._embed_lr = float(config.get("embed_lr", 1e-3))
        self._cfg_branch = str(config.get("cfg_branch", "first"))
        self._diag_dir = config.get(
            "diagnostic_dir", "outputs/intent_attn_diagnostics",
        )

        # ---- runtime state (reset per chunk in setup) ----
        self._active = False
        self.capture_state: Optional[str] = None   # None|"probe"|"diagnose"
        self.groups: List[TokenGroup] = []
        self.n_prompt_tokens: int = 0
        self.spatial_tokens_per_frame: Optional[int] = None
        self.num_latent_frames: Optional[int] = None
        self.context_latent_frames: Optional[int] = None
        self._num_steps: int = 30
        self._chunk_idx: int = 0
        self._prompt: str = ""
        self._pipe = None
        self._prehook_handles: List[Any] = []
        self._captured_call: Optional[Tuple[tuple, dict]] = None
        # Which transformer module produced _captured_call — the probe
        # re-forward must replay through the SAME module on two-stage
        # pipelines (transformer vs transformer_2).
        self._captured_module: Optional[Any] = None
        self._main_calls_this_step: int = 0
        self._in_probe: bool = False
        self._probe_buffer: Dict[int, torch.Tensor] = {}
        self._diag_records: List[Dict[str, Any]] = []
        self._diag_should_capture: bool = False
        self._disabled_this_chunk: bool = False
        self._warned: set = set()

    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "intent_align"

    def warn_once(self, message: str) -> None:
        if message not in self._warned:
            self._warned.add(message)
            logger.warning(message)
        else:
            logger.debug(message)

    def extra_callback_tensor_inputs(self) -> List[str]:
        return ["prompt_embeds"] if self._bidirectional else []

    def is_cond_branch(self) -> bool:
        """Whether the current main-forward call is the conditional branch."""
        if self._cfg_branch == "last":
            # Unknowable until the step ends; approximate with call >= 2.
            return self._main_calls_this_step >= 2
        return self._main_calls_this_step == 1

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def setup(
        self,
        pipe: Any,
        *,
        num_frames: int,
        chunk_idx: int = 0,
        num_inference_steps: int = 30,
        **kwargs,
    ) -> None:
        self._pipe = pipe
        self._num_steps = num_inference_steps
        self._chunk_idx = chunk_idx
        self._active = False
        self._disabled_this_chunk = False
        self.capture_state = None
        self._captured_call = None
        self._captured_module = None
        self._main_calls_this_step = 0
        self._probe_buffer = {}
        self._diag_records = []
        self._warned = set()

        self.spatial_tokens_per_frame = kwargs.get("spatial_tokens_per_frame")
        self.num_latent_frames = kwargs.get("num_latent_frames")
        self.context_latent_frames = kwargs.get("context_latent_frames")
        self._shared = kwargs.get("shared")
        self._prompt = kwargs.get("prompt") or ""
        events = kwargs.get("intent_events")

        if self._mode not in ("guide", "diagnose"):
            self.warn_once(
                f"IntentAlign: unknown mode {self._mode!r} — plugin inactive."
            )
            return
        if not self.spatial_tokens_per_frame or not self.num_latent_frames:
            self.warn_once(
                "IntentAlign: token geometry unavailable — plugin inactive."
            )
            return
        if self._mode == "guide" and self.context_latent_frames is None:
            self.warn_once(
                "IntentAlign: caller did not supply context_latent_frames — "
                "cannot isolate the generated region; plugin inactive."
            )
            return
        if not self._prompt:
            self.warn_once("IntentAlign: no prompt supplied — plugin inactive.")
            return

        tokenizer = getattr(pipe, "tokenizer", None)
        if tokenizer is None:
            self.warn_once(
                "IntentAlign: pipeline exposes no tokenizer — plugin inactive."
            )
            return

        def _tok(text: str) -> List[int]:
            return tokenizer(text, add_special_tokens=False).input_ids

        self.groups, self.n_prompt_tokens = build_token_groups(
            _tok, self._prompt, events, max_auto_terms=self._max_auto_terms,
        )
        if not self.groups:
            self.warn_once(
                "IntentAlign: no intention tokens could be mapped to the "
                "prompt — plugin inactive for this chunk."
            )
            return

        transformers = list(iter_pipe_transformers(pipe))
        if not transformers:
            self.warn_once("IntentAlign: no transformer — plugin inactive.")
            return
        # Validate against the shallowest transformer so the truncated
        # probe forward's exit block exists on whichever one runs.
        block_counts = []
        for _, transformer in transformers:
            blocks = getattr(transformer, "blocks", None) or getattr(
                transformer, "transformer_blocks", None,
            )
            if blocks is None or len(blocks) < 1:
                self.warn_once(
                    "IntentAlign: transformer block list not found — "
                    "plugin inactive."
                )
                return
            block_counts.append(len(blocks))
        self._query_blocks = min(self._query_blocks, min(block_counts))

        # Capture each transformer's call kwargs each step (cond branch)
        # so the probe re-forward replays real conditioning through the
        # module that actually ran.
        for _, transformer in transformers:
            try:
                self._prehook_handles.append(
                    transformer.register_forward_pre_hook(
                        self._forward_pre_hook, with_kwargs=True,
                    )
                )
            except TypeError:
                self.warn_once(
                    "IntentAlign: torch build lacks with_kwargs forward "
                    "pre-hooks — plugin inactive."
                )
                self._remove_prehooks()
                return

        self._active = True
        if self._mode == "diagnose":
            self._diag_should_capture = self._in_active_range(0)
            self.capture_state = (
                "diagnose" if self._diag_should_capture else None
            )
        n_windowed = sum(1 for g in self.groups if g.window is not None)
        source = "events" if events else "auto-keywords"
        logger.info(
            "IntentAlign: setup ok (mode=%s, %d groups from %s, %d with "
            "windows, query_blocks=%d, chunk=%d, gen latent frames %s..%s)",
            self._mode, len(self.groups), source, n_windowed,
            self._query_blocks, chunk_idx,
            self.context_latent_frames, self.num_latent_frames,
        )

    def _remove_prehooks(self) -> None:
        for handle in self._prehook_handles:
            try:
                handle.remove()
            except Exception:  # noqa: BLE001
                pass
        self._prehook_handles = []

    def teardown(self, pipe: Any) -> None:
        self._remove_prehooks()
        if self._mode == "diagnose" and self._diag_records:
            try:
                self._flush_diagnostics()
            except Exception as e:  # noqa: BLE001
                logger.warning("IntentAlign: diagnostic flush failed: %s", e)
        self._captured_call = None
        self._captured_module = None
        self._probe_buffer = {}
        self._diag_records = []
        self.capture_state = None
        self._active = False
        self._pipe = None

    # ------------------------------------------------------------------
    # Attention wrapping — cross-attention (attn2) of shallow blocks only
    # ------------------------------------------------------------------

    def wrap_attn_processor(
        self,
        original_processor: Any,
        block_idx: int,
        processor_key: str = "",
    ) -> Optional[Any]:
        key = processor_key.lower()
        if "vace" in key or "attn2" not in key:
            return None
        if block_idx < 0 or block_idx >= self._query_blocks:
            return None
        return IntentCrossAttnProcessor(original_processor, self, block_idx)

    # ------------------------------------------------------------------
    # Forward-call capture
    # ------------------------------------------------------------------

    def _forward_pre_hook(self, module, args, kwargs):
        if self._in_probe or not self._active:
            return None
        self._main_calls_this_step += 1
        take_first = self._cfg_branch != "last"
        if take_first:
            if self._main_calls_this_step == 1:
                self._captured_call = (args, dict(kwargs))
                self._captured_module = module
        else:
            self._captured_call = (args, dict(kwargs))
            self._captured_module = module
        return None

    # ------------------------------------------------------------------
    # Capture reporting (called by processors)
    # ------------------------------------------------------------------

    def report_probe(
        self, block_idx: int, rel_mass: torch.Tensor, eff_spatial: int,
    ) -> None:
        self._probe_buffer[block_idx] = (rel_mass, eff_spatial)

    def report_diagnostic(self, block_idx: int, profile: torch.Tensor) -> None:
        self._diag_records.append({
            "step": self._current_step_for_diag,
            "block": block_idx,
            "profile": profile.to(torch.float16).cpu(),
        })

    _current_step_for_diag: int = 0

    # ------------------------------------------------------------------
    # Step callback
    # ------------------------------------------------------------------

    def _in_active_range(self, step_index: int) -> bool:
        frac = step_index / max(self._num_steps, 1)
        return self._active_range[0] <= frac <= self._active_range[1]

    def on_step_end(
        self,
        pipe: Any,
        step_index: int,
        timestep: Any,
        callback_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self._active:
            return callback_kwargs
        try:
            if self._mode == "diagnose":
                self._current_step_for_diag = step_index + 1
                next_on = (
                    self._in_active_range(step_index + 1)
                    and (step_index + 1) % self._every_n == 0
                )
                self.capture_state = "diagnose" if next_on else None
            elif (
                self._mode == "guide"
                and not self._disabled_this_chunk
                and self._in_active_range(step_index)
                and step_index % self._every_n == 0
                and self._captured_call is not None
                and "latents" in callback_kwargs
            ):
                self._guided_update(pipe, step_index, callback_kwargs)
        except torch.cuda.OutOfMemoryError:
            self._disabled_this_chunk = True
            self._probe_buffer = {}
            torch.cuda.empty_cache()
            self.warn_once(
                "IntentAlign: OOM during guided update — guidance disabled "
                "for the rest of this chunk. Reduce query_blocks or "
                "resolution."
            )
        except Exception as e:  # noqa: BLE001 — guidance must never crash gen
            self.warn_once(f"IntentAlign: guided update failed: {e} — "
                           f"step skipped.")
        finally:
            self._main_calls_this_step = 0
        return callback_kwargs

    # ------------------------------------------------------------------
    # Guided update — truncated grad-enabled re-forward
    # ------------------------------------------------------------------

    def _next_timestep_like(self, pipe, step_index: int, ref: torch.Tensor):
        """Timestep tensor for step ``step_index + 1``, shaped like ``ref``."""
        scheduler = getattr(pipe, "scheduler", None)
        timesteps = getattr(scheduler, "timesteps", None)
        if timesteps is None or step_index + 1 >= len(timesteps):
            return None
        t_next = timesteps[step_index + 1]
        return (ref * 0 + t_next.to(ref.device, ref.dtype))

    def _gen_region_mask(self, latents: torch.Tensor) -> torch.Tensor:
        """Boolean mask over the latent T axis selecting generated frames."""
        T = latents.shape[2]
        offset_frames = max(T - int(self.num_latent_frames), 0)
        g0 = offset_frames + int(self.context_latent_frames or 0)
        mask = torch.zeros(T, dtype=torch.bool, device=latents.device)
        if g0 < T:
            mask[g0:] = True
        return mask

    def _combined_loss(self) -> Optional[torch.Tensor]:
        """Combine salience + ordering losses over all captured blocks."""
        if not self._probe_buffer:
            return None
        windows = [g.window for g in self.groups]
        losses = []
        for rel_mass, eff_spatial in self._probe_buffer.values():
            G, S = rel_mass.shape
            block_loss = self._w_sal * salience_loss(
                rel_mass, top_frac=self._top_frac,
            )
            if any(w is not None for w in windows) and eff_spatial > 0 \
                    and S % eff_spatial == 0:
                F_gen = S // eff_spatial
                frame_mass = rel_mass.view(G, F_gen, eff_spatial).mean(dim=-1)
                block_loss = block_loss + self._w_ord * ordering_loss(
                    frame_mass, windows,
                )
            losses.append(block_loss)
        if not losses:
            return None
        return torch.stack(losses).mean()

    def _guided_update(
        self,
        pipe: Any,
        step_index: int,
        callback_kwargs: Dict[str, Any],
    ) -> None:
        # Replay through the transformer that produced the captured call
        # (on two-stage pipelines this may be transformer_2).
        transformer = self._captured_module
        if transformer is None:
            transformer = pipe.transformer
        blocks = getattr(transformer, "blocks", None) or getattr(
            transformer, "transformer_blocks",
        )
        latents = callback_kwargs["latents"]
        args, kw = self._captured_call

        # Escape the pipeline's inference_mode AND its no_grad: clones
        # made here are normal tensors, and every op below (probe
        # forward, loss composition, autograd.grad) records a graph.
        with torch.inference_mode(False), torch.enable_grad():
            replay_kw = {}
            for k, v in kw.items():
                replay_kw[k] = v.clone() if torch.is_tensor(v) else v
            replay_args = tuple(
                a.clone() if torch.is_tensor(a) else a for a in args
            )
            ref_hidden = replay_kw.get("hidden_states")
            if ref_hidden is None and replay_args:
                ref_hidden = replay_args[0]
            if ref_hidden is None:
                self.warn_once(
                    "IntentAlign: captured transformer call has no "
                    "hidden_states — cannot guide."
                )
                return
            if ref_hidden.shape[0] != latents.shape[0]:
                self.warn_once(
                    "IntentAlign: batched-CFG transformer input detected — "
                    "guidance requires sequential CFG branches; skipping."
                )
                return
            if ref_hidden.shape != latents.shape:
                self.warn_once(
                    f"IntentAlign: latent shape {tuple(latents.shape)} != "
                    f"transformer input {tuple(ref_hidden.shape)} — "
                    f"cannot substitute latents; skipping."
                )
                return

            ref_t = replay_kw.get("timestep")
            if torch.is_tensor(ref_t):
                t_next = self._next_timestep_like(pipe, step_index, ref_t)
                if t_next is not None:
                    replay_kw["timestep"] = t_next

            gen_mask = self._gen_region_mask(latents)
            if not bool(gen_mask.any()):
                return

            embed_key = None
            if self._bidirectional and "encoder_hidden_states" in replay_kw \
                    and torch.is_tensor(replay_kw["encoder_hidden_states"]):
                embed_key = "encoder_hidden_states"

            z = latents.detach().clone().to(ref_hidden.dtype)
            for _ in range(max(1, self._inner_steps)):
                z_work = z.clone().requires_grad_(True)
                grad_targets = [z_work]
                if embed_key is not None:
                    e_work = (
                        replay_kw[embed_key].detach().clone()
                        .requires_grad_(True)
                    )
                    replay_kw[embed_key] = e_work
                    grad_targets.append(e_work)

                if "hidden_states" in replay_kw:
                    replay_kw["hidden_states"] = z_work
                else:
                    replay_args = (z_work,) + tuple(replay_args[1:])

                # Truncated forward: early-exit after the last query block.
                self._probe_buffer = {}
                self._in_probe = True
                self.capture_state = "probe"
                # Flag the probe on the stack blackboard so capture
                # plugins (ug_future, TeDiO recording) ignore this call.
                shared = getattr(self, "_shared", None)
                if shared is not None:
                    shared["probe_active"] = True

                def _exit_hook(_m, _i, _o):
                    raise _EarlyExit()

                exit_handle = blocks[self._query_blocks - 1] \
                    .register_forward_hook(_exit_hook)
                try:
                    try:
                        transformer(*replay_args, **replay_kw)
                    except _EarlyExit:
                        pass
                finally:
                    exit_handle.remove()
                    self._in_probe = False
                    self.capture_state = None
                    if shared is not None:
                        shared["probe_active"] = False

                loss = self._combined_loss()
                self._probe_buffer = {}
                if loss is None or not loss.requires_grad:
                    self.warn_once(
                        "IntentAlign: probe forward captured no gradient-"
                        "bearing attention — guidance skipped."
                    )
                    return

                grads = torch.autograd.grad(
                    loss, grad_targets, allow_unused=True,
                )
                g_z = grads[0]
                if g_z is None:
                    return
                # RMS-normalize so guidance_lr is in latent units, and
                # restrict the update to generated latent frames.
                g = g_z.float()
                rms = g.pow(2).mean().sqrt() + 1e-8
                step = (self._lr * g / rms).to(z.dtype)
                step = step * gen_mask.view(1, 1, -1, 1, 1).to(z.dtype)
                z = (z - step).detach()

                if embed_key is not None and len(grads) > 1 \
                        and grads[1] is not None:
                    g_e = grads[1].float()
                    e_rms = g_e.pow(2).mean().sqrt() + 1e-8
                    tok_mask = torch.zeros(
                        g_e.shape[1], dtype=torch.bool, device=g_e.device,
                    )
                    for grp in self.groups:
                        for i in grp.token_indices:
                            if i < tok_mask.shape[0]:
                                tok_mask[i] = True
                    e_step = (self._embed_lr * g_e / e_rms)
                    e_step = e_step * tok_mask.view(1, -1, 1).to(e_step.dtype)
                    e_new = (
                        replay_kw[embed_key].detach()
                        - e_step.to(replay_kw[embed_key].dtype)
                    ).detach()
                    replay_kw[embed_key] = e_new
                    if "prompt_embeds" in callback_kwargs:
                        callback_kwargs["prompt_embeds"] = e_new.to(
                            callback_kwargs["prompt_embeds"].dtype,
                        )

            callback_kwargs["latents"] = z.to(latents.dtype)
            logger.debug(
                "IntentAlign step %d: applied guided update "
                "(loss path over %d blocks).",
                step_index, self._query_blocks,
            )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def _flush_diagnostics(self) -> None:
        import numpy as np

        os.makedirs(self._diag_dir, exist_ok=True)
        stem = f"intent_attn_chunk{self._chunk_idx:03d}"

        steps = np.asarray([r["step"] for r in self._diag_records])
        block_ids = np.asarray([r["block"] for r in self._diag_records])
        profiles = np.stack([
            r["profile"].numpy() for r in self._diag_records
        ])  # (n_records, G, F)

        npz_path = os.path.join(self._diag_dir, f"{stem}.npz")
        np.savez_compressed(
            npz_path, profiles=profiles, steps=steps, blocks=block_ids,
        )
        meta = {
            "chunk_idx": self._chunk_idx,
            "prompt": self._prompt,
            "groups": [
                {
                    "label": g.label,
                    "token_indices": g.token_indices,
                    "window": list(g.window) if g.window else None,
                }
                for g in self.groups
            ],
            "num_latent_frames": self.num_latent_frames,
            "context_latent_frames": self.context_latent_frames,
            "n_records": int(profiles.shape[0]),
        }
        with open(
            os.path.join(self._diag_dir, f"{stem}.json"),
            "w", encoding="utf-8",
        ) as f:
            json.dump(meta, f, indent=2)
        logger.info(
            "IntentAlign: wrote %d diagnostic records → %s",
            profiles.shape[0], npz_path,
        )
