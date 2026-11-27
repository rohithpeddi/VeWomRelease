#!/usr/bin/env python3
"""
Compile GlobalPrediction JSONs into textual prompts for closed-source models.

Bridges the anticipation benchmark's structured per-segment predictions to
the RunningHub closed-model extend runners (``runninghub/run_wan27_extend.py``
/ ``run_pixverse_extend.py``), which take ONE positive prompt per clip.

Per segment, two settings are compiled independently:

    detection      Early-Detection ``mishap`` sub-object → a short clause
                   describing how the ongoing action will (or won't) go wrong.
    anticipation   Level 1-3 predictions (event sentence + interaction
                   rollout + scene-graph rollout) → a single condensed
                   narrative of the anticipated continuation.

Flow (per segment, per setting):

    1. Template JSON → text using the deterministic narration helpers in
       ``models/vid_gen/anticipation_conditioning.py`` (torch-free).
    2. Optional LLM sanity pass (``--refine``, default on): the draft plus a
       compact FACTS digest of the source JSON goes to an LLM that fixes
       grammar/artifacts, checks the draft against the facts, and enforces
       the character budget.  Default backend is a LOCAL model served by
       :class:`anticipation.common.vlm_runner.VLMRunner` (text-only query;
       ``--refine-model`` is a perception.yaml key like ``qwen25_vl_7b``,
       needs the GPU conda env + ``<model_dir>/<key>`` weights).
       ``--refine-backend openrouter`` uses a hosted model instead
       (``--refine-model`` becomes an OpenRouter id; needs
       ``OPENROUTER_API_KEY``).  Falls back to the template draft on any
       failure.
    3. The final text is hard-clamped to the per-setting character budget
       (sentence-boundary preferred) so downstream prompt assembly can rely
       on it.

Outputs (per dataset, resume-safe — existing keys are skipped)::

    <out_dir>/detection/<dataset>_prompts.json      {"<video_id>_seg<N>": "text", ...}
    <out_dir>/detection/<dataset>_meta.json         per-key provenance/audit record
    <out_dir>/anticipation/<dataset>_prompts.json
    <out_dir>/anticipation/<dataset>_meta.json

Keys are always ``{video_id}_seg{segment_id}`` (segment 0 included), matching
the ``<id>_segN_...`` clip-filename convention the RunningHub runners parse.
A ``_early/_mid/_late`` horizon suffix is appended when the prediction file
carries one.

Prediction trees searched (``driver.py`` layout)::

    <predictions_root>/<tree>/<vlm_model>/<dataset>/<stem>.json
    tree = detection/agent | detection/zero_shot | api_detection/agent | ...
           anticipation/agent | anticipation/zero_shot | api_anticipation/...

Configuration lives in ``configs/closed_prompts/`` (machine configs inherit
``closed_prompts_base.yaml`` via ``_parent``); every knob resolves as
CLI flag > ``scripts.closed_prompts`` config block > built-in default.

Usage::

    # Preview template texts, no LLM, no files written
    python scripts/compile_closed_prompts.py \
        --config configs/closed_prompts/closed_prompts_utd.yaml --dry-run

    # Small refined batch to eyeball (needs OPENROUTER_API_KEY)
    python scripts/compile_closed_prompts.py \
        --config configs/closed_prompts/closed_prompts_utd.yaml --limit 5

    # Full compile; template-only compile with --no-refine (no API credits)
    python scripts/compile_closed_prompts.py \
        --config configs/closed_prompts/closed_prompts_utd.yaml

    # Config-free (all knobs on the CLI)
    python scripts/compile_closed_prompts.py --predictions-root E:/OOD_RESULTS \
        --out-dir E:/OOD_RESULTS/closed_prompts --datasets oops --no-refine
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# Torch-free narration helpers (single source of truth for JSON → text).
from models.vid_gen.anticipation_conditioning import (  # noqa: E402
    frame_interactions,
    get_event_text,
    interaction_clause,
    interaction_frames,
    interaction_sentence,
    scene_graph_frames,
    scene_graph_sentence,
)

SETTINGS = ("detection", "anticipation")

#: Default prediction tree per setting, relative to --predictions-root.
DEFAULT_TREES = {
    "detection": "detection/agent",
    "anticipation": "anticipation/agent",
}

#: Per-setting character budgets.  Detection is a short clause that later
#: rides on top of the static per-dataset prompt (runninghub/prompts.py,
#: ~650 chars); anticipation replaces most of that prompt's subject/action
#: content, so it gets a larger share.
DEFAULT_MAX_CHARS = {"detection": 400, "anticipation": 800}

REFINE_BACKENDS = ("local", "openrouter")
DEFAULT_REFINE_BACKEND = "local"
#: Default refine model per backend: perception.yaml key for `local`,
#: OpenRouter model id for `openrouter`.
DEFAULT_REFINE_MODELS = {
    "local": "qwen25_vl_7b",
    "openrouter": "qwen/qwen2.5-vl-72b-instruct",
}

_HORIZON_SUFFIXES = ("_early", "_mid", "_late")


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def _coerce_float(val: Any, default: float = 0.0) -> float:
    """Tolerant float coercion (VLM JSONs carry "0.8", "80%", "high", ...)."""
    if val is None:
        return default
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip().lower().rstrip("%").strip()
        try:
            f = float(s)
        except ValueError:
            return {"very high": 0.95, "high": 0.9, "medium": 0.5,
                    "moderate": 0.5, "low": 0.25, "very low": 0.1,
                    }.get(s, default)
        return f / 100.0 if val.strip().endswith("%") else f
    return default


def clamp_chars(text: str, max_chars: int) -> Tuple[str, bool]:
    """Clamp ``text`` to ``max_chars``, preferring a sentence boundary.

    Returns ``(clamped_text, was_truncated)``.  Falls back to a word
    boundary (with a closing period) when no sentence end lands in the
    budget's back half.
    """
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text, False
    cut = text.rfind(". ", 0, max_chars)
    if cut >= max_chars // 2:
        return text[: cut + 1], True
    cut = text.rfind(" ", 0, max_chars - 1)
    if cut <= 0:
        cut = max_chars - 1
    return text[:cut].rstrip(" ,;:") + ".", True


# ---------------------------------------------------------------------------
# Template JSON → text (step 1)
# ---------------------------------------------------------------------------

def build_detection_text(
    pred: Dict[str, Any], min_confidence: float = 0.0,
) -> Tuple[str, Dict[str, Any]]:
    """Early-Detection ``mishap`` sub-object → a continuation clause.

    Returns ``(text, gate_info)``.  The mishap description is included only
    when the model committed to a failure (``will_fail``) at or above
    ``min_confidence``; otherwise the clause describes an uneventful
    completion so the "no mishap detected" signal still conditions the
    generator.
    """
    mishap = pred.get("mishap") or {}
    will_fail = mishap.get("will_fail")
    desc = " ".join(str(mishap.get("mishap_description") or "").split())
    conf = _coerce_float(mishap.get("confidence"))
    gate = {
        "will_fail": bool(will_fail),
        "confidence": conf,
        "mishap_type": str(mishap.get("mishap_type") or ""),
        "mishap_included": bool(will_fail) and bool(desc)
        and conf >= min_confidence,
    }
    if gate["mishap_included"]:
        if desc and desc[-1] not in ".!?":
            desc += "."
        text = f"As the video continues, the action goes wrong: {desc}"
    else:
        text = ("As the video continues, the person completes the ongoing "
                "action smoothly, without mistakes or accidents.")
    return text, gate


def build_anticipation_text(pred: Dict[str, Any]) -> str:
    """Level 1-3 predictions → one condensed whole-horizon narrative.

    Event sentence (incl. mishap when predicted) + deduped interaction
    sequence over the FULL rollout + scene-graph summary (objects in view,
    relation changes, end state).  Ordering puts the content the generator
    must honor first, so budget clamping drops the least critical tail.
    """
    parts: List[str] = []
    # Event + mishap as separately terminated sentences (get_event_text
    # joins them with a bare space, which runs sentences together).
    event = get_event_text(pred, include_mishap=False)
    if event:
        parts.append(event if event[-1] in ".!?" else event + ".")
    mishap = pred.get("mishap") or {}
    desc = " ".join(str(mishap.get("mishap_description") or "").split())
    if desc and mishap.get("will_fail"):
        desc = desc[0].upper() + desc[1:]
        parts.append(desc if desc[-1] in ".!?" else desc + ".")
    inter = interaction_frames(pred)
    if inter:
        sent = interaction_sentence(inter)
        if sent:
            parts.append(sent)
    sg = scene_graph_frames(pred)
    if sg:
        sent = scene_graph_sentence(sg, all_sg_frames=sg)
        if sent:
            parts.append(sent)
    if not parts:
        parts.append("The action continues to its natural outcome.")
    return " ".join(parts)


def build_facts(pred: Dict[str, Any], setting: str) -> Dict[str, Any]:
    """Compact fact digest of the source JSON for the LLM sanity pass."""
    mishap = pred.get("mishap") or {}
    facts: Dict[str, Any] = {
        "mishap": {
            "will_fail": mishap.get("will_fail"),
            "type": mishap.get("mishap_type") or "",
            "description": mishap.get("mishap_description") or "",
            "confidence": _coerce_float(mishap.get("confidence")),
        },
    }
    if setting == "detection":
        return facts

    facts["predicted_event"] = (
        (pred.get("event_prediction") or {}).get("event") or "")

    inter = interaction_frames(pred)
    clauses: List[str] = []
    final_state = ""
    for fr in inter:
        for i in frame_interactions(fr):
            c = interaction_clause(i)
            if c and c not in clauses:
                clauses.append(c)
        first = frame_interactions(fr)
        if first and str(first[0].get("final_state", "")).strip():
            final_state = str(first[0]["final_state"]).strip()
    facts["interaction_sequence"] = clauses[:12]
    if final_state:
        facts["final_state"] = final_state

    sg = scene_graph_frames(pred)
    if sg:
        objects: List[str] = []
        for fr in sg:
            for n in (fr.get("nodes") or []):
                lab = str(n.get("label", "")).strip() if isinstance(n, dict) \
                    else ""
                if lab and lab not in objects:
                    objects.append(lab)
        facts["objects_in_view"] = objects[:10]
    return facts


# ---------------------------------------------------------------------------
# LLM sanity pass (step 2)
# ---------------------------------------------------------------------------

_REFINE_SYSTEM = """\
You edit machine-generated prompts for a video-continuation model. The video \
shows a person performing an activity; the prompt describes what happens as \
the video continues past its last frame.

You receive a JSON object with "facts" (structured predictions the prompt \
must agree with) and "draft" (the machine-assembled prompt text).

Rewrite the draft so that it:
1. is fluent natural English prose in present tense describing observable \
visual content only;
2. contains no meta-language (no mentions of predictions, models, JSON, \
confidence, node ids), no underscores, no list artifacts, no contradictions \
or duplicated clauses;
3. keeps EVERY concrete visual detail from the draft that the facts support \
(objects, actions, their order, the outcome or mishap) and adds NOTHING the \
facts do not support;
4. is at most {max_chars} characters.

Return ONLY a JSON object: {{"text": "<rewritten prompt>"}}.
"""


class LocalRefiner:
    """Sanity/correction pass on a locally served VLM (text-only query).

    ``model`` is a perception.yaml key (e.g. ``qwen25_vl_7b``, ``qwen36``,
    ``internvl35``) resolved by :class:`VLMRunner`; weights must exist at
    ``<model_dir>/<key>``.  The engine loads lazily on the first refine
    call, so template-only / dry runs never touch torch or the GPU.
    """

    backend = "local"

    def __init__(self, model: str, device: str = "cuda:0",
                 max_new_tokens: int = 512,
                 vlm_overrides: Optional[Dict[str, Any]] = None):
        self.model = model
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.vlm_overrides = vlm_overrides
        self._runner = None

    def _ensure_loaded(self):
        if self._runner is None:
            # Heavy import (torch/vLLM) — deferred until a refine is needed.
            from anticipation.common.vlm_runner import VLMRunner
            print(f"  Loading local refine model {self.model} "
                  f"on {self.device}...")
            try:
                self._runner = VLMRunner(
                    self.model, self.device, self.max_new_tokens,
                    vlm_overrides=self.vlm_overrides,
                ).load()
            except Exception as exc:
                # An engine that can't load is an environment problem (wrong
                # conda env, missing <model_dir>/<key> weights, no GPU).
                # Abort instead of silently writing template-only outputs
                # that a fixed rerun would then resume-skip.
                sys.exit(
                    f"ERROR: could not load local refine model "
                    f"{self.model!r} on {self.device}: "
                    f"{type(exc).__name__}: {exc}\n"
                    f"Run inside the GPU conda env with weights at "
                    f"<model_dir>/{self.model}, or use --no-refine / "
                    f"--refine-backend openrouter."
                )
        return self._runner

    def refine(self, draft: str, facts: Dict[str, Any],
               max_chars: int) -> Optional[str]:
        """Return the corrected text, or ``None`` on a query failure."""
        runner = self._ensure_loaded()
        prompt = (
            _REFINE_SYSTEM.format(max_chars=max_chars)
            + "\n\n"
            + json.dumps({"facts": facts, "draft": draft},
                         ensure_ascii=False)
        )
        try:
            raw = runner.query_text(prompt)
        except Exception as exc:
            print(f"      refine FAILED ({type(exc).__name__}: "
                  f"{str(exc)[:160]}); keeping template text")
            return None
        text = _parse_refined(raw)
        if not text:
            print("      refine returned unparseable output; keeping template")
        return text

    def close(self) -> None:
        if self._runner is not None:
            self._runner.unload()
            self._runner = None


class OpenRouterRefiner:
    """Sanity/correction pass via a hosted OpenRouter model (text-only)."""

    backend = "openrouter"

    def __init__(self, model: str,
                 provider: Optional[Dict[str, Any]] = None):
        # Lazy import: pulls in requests + PIL, not needed for --no-refine.
        from anticipation.groundtruth.openrouter_client import (
            OpenRouterClient, OpenRouterConfig,
        )
        self.model = model
        cfg = {
            "timeout_sec": 120.0,
            "max_retries": 3,
            "max_tokens": 1024,
            "temperature": 0.2,
            "app_title": "VideoWorldOOD-ClosedPrompts",
        }
        cfg.update(provider or {})   # config `provider:` block wins
        self.client = OpenRouterClient(OpenRouterConfig.from_dict(cfg))

    def refine(self, draft: str, facts: Dict[str, Any],
               max_chars: int) -> Optional[str]:
        """Return the corrected text, or ``None`` on any failure."""
        from anticipation.groundtruth.openrouter_client import OpenRouterError
        messages = [
            {"role": "system",
             "content": _REFINE_SYSTEM.format(max_chars=max_chars)},
            {"role": "user",
             "content": json.dumps({"facts": facts, "draft": draft},
                                   ensure_ascii=False)},
        ]
        try:
            reply = self.client.chat_full(self.model, messages)
        except OpenRouterError as exc:
            print(f"      refine FAILED ({exc}); keeping template text")
            return None
        if reply.get("finish_reason") == "length":
            print("      refine truncated by max_tokens; keeping template text")
            return None
        text = _parse_refined(reply.get("text", ""))
        if not text:
            print("      refine returned unparseable output; keeping template")
        return text

    def close(self) -> None:
        pass


def _parse_refined(raw: str) -> Optional[str]:
    """Extract {"text": ...} from the model reply; ``None`` if invalid."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:]
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(raw[start:end + 1])
    except ValueError:
        return None
    text = obj.get("text")
    if not isinstance(text, str):
        return None
    text = " ".join(text.split())
    # Reject degenerate rewrites (empty / JSON leaked into the string).
    if len(text) < 20 or "{" in text or "}" in text:
        return None
    return text


# ---------------------------------------------------------------------------
# Prediction discovery
# ---------------------------------------------------------------------------

def discover_predictions(
    root: Path, tree: str, vlm_model: str, dataset: str,
) -> List[Path]:
    """All prediction JSONs under ``<root>/<tree>/<vlm_model>/<dataset>/``.

    ``vlm_model='*'`` matches any model directory; when several match, the
    first alphabetical model directory wins (mirrors
    ``anticipation_conditioning.find_prediction_path``).
    """
    pattern = str(root / tree / vlm_model / dataset / "*.json")
    hits = sorted(glob.glob(pattern))
    if not hits or vlm_model != "*":
        return [Path(h) for h in hits]
    # '*': restrict to the first model directory that produced hits.
    first_model_dir = Path(hits[0]).parent.parent
    return [Path(h) for h in hits
            if Path(h).parent.parent == first_model_dir]


def segment_key(pred: Dict[str, Any], path: Path) -> Optional[str]:
    """``{video_id}_seg{segment_id}`` (+ horizon suffix from the filename)."""
    video_id = str(pred.get("video_id") or "").strip()
    if not video_id:
        return None
    seg = int(pred.get("segment_id") or 0)
    key = f"{video_id}_seg{seg}"
    for suf in _HORIZON_SUFFIXES:
        if path.stem.endswith(suf):
            key += suf
            break
    return key


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        print(f"  WARNING: could not read {path}; starting fresh")
        return {}


def _atomic_write(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=True)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def compile_setting(
    setting: str,
    dataset: str,
    pred_paths: List[Path],
    out_dir: Path,
    refiner: Optional[Any],
    max_chars: int,
    min_confidence: float,
    overwrite: bool,
    dry_run: bool,
    limit: int,
    flush_every: int = 10,
) -> Dict[str, int]:
    prompts_path = out_dir / setting / f"{dataset}_prompts.json"
    meta_path = out_dir / setting / f"{dataset}_meta.json"
    prompts = {} if (overwrite or dry_run) else _load_json(prompts_path)
    meta = {} if (overwrite or dry_run) else _load_json(meta_path)

    stats = {"compiled": 0, "skipped": 0, "refined": 0, "errors": 0}
    dirty = 0

    def _flush() -> None:
        nonlocal dirty
        if dirty and not dry_run:
            _atomic_write(prompts_path, prompts)
            _atomic_write(meta_path, meta)
            dirty = 0

    for path in pred_paths:
        if limit and stats["compiled"] >= limit:
            break
        try:
            with open(path, "r", encoding="utf-8") as f:
                pred = json.load(f)
        except (OSError, ValueError) as exc:
            print(f"    [error] unreadable prediction {path.name}: {exc}")
            stats["errors"] += 1
            continue
        key = segment_key(pred, path)
        if not key:
            print(f"    [error] {path.name}: no video_id in JSON")
            stats["errors"] += 1
            continue
        if key in prompts:
            stats["skipped"] += 1
            continue

        gate: Dict[str, Any] = {}
        if setting == "detection":
            template, gate = build_detection_text(pred, min_confidence)
        else:
            template = build_anticipation_text(pred)

        text, refined = template, False
        if refiner is not None:
            out = refiner.refine(template, build_facts(pred, setting),
                                 max_chars)
            if out:
                text, refined = out, True
        text, truncated = clamp_chars(text, max_chars)

        if dry_run:
            print(f"    [{key}] template ({len(template)} chars):")
            print(f"      {template}")
        else:
            prompts[key] = text
            meta[key] = {
                "prediction_path": str(path),
                "vlm_model": pred.get("vlm_model") or path.parent.parent.name,
                "template": template,
                "refined": refined,
                "refine_backend": refiner.backend if refined else None,
                "refine_model": refiner.model if refined else None,
                "chars": len(text),
                "truncated": truncated,
                **({"gate": gate} if gate else {}),
                "compiled_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            dirty += 1
            if dirty >= flush_every:
                _flush()
        stats["compiled"] += 1
        if refined:
            stats["refined"] += 1

    _flush()
    if not dry_run and (prompts or meta):
        print(f"    wrote {prompts_path}  ({len(prompts)} keys)")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compile anticipation/detection prediction JSONs into "
                    "textual prompts for the closed-source extend runners.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # All value flags default to None so the config block can fill them:
    # resolution order is CLI > scripts.closed_prompts (config) > built-in.
    ap.add_argument("--config", type=str, default=None,
                    help="Config YAML (e.g. configs/closed_prompts/"
                         "closed_prompts_utd.yaml); its "
                         "scripts.closed_prompts block supplies defaults "
                         "for every flag below.")
    ap.add_argument("--predictions-root", type=Path, default=None,
                    help="Root containing <tree>/<model>/<dataset> "
                         "prediction trees (default: config "
                         "predictions_root, then config output_dir).")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Output root (default: config out_dir, then "
                         "<predictions-root>/closed_prompts).")
    ap.add_argument("--datasets", type=str, default=None,
                    help="Comma-separated dataset names, e.g. "
                         "captaincook,oops.")
    ap.add_argument("--settings", type=str, default=None,
                    help="Comma-separated subset of: detection,anticipation.")
    ap.add_argument("--detection-tree", type=str, default=None,
                    help="Tree for detection predictions, e.g. "
                         "detection/agent or api_detection/zero_shot.")
    ap.add_argument("--anticipation-tree", type=str, default=None,
                    help="Tree for anticipation predictions, e.g. "
                         "anticipation/agent or api_anticipation/agent.")
    ap.add_argument("--vlm-model", type=str, default=None,
                    help="Prediction-source VLM directory name "
                         "(e.g. qwen25_vl_7b); '*' = first found.")
    ap.add_argument("--refine", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="LLM sanity/correction pass over the template "
                         "texts.")
    ap.add_argument("--refine-backend", type=str, default=None,
                    choices=list(REFINE_BACKENDS),
                    help="'local' = VLMRunner-served model on this machine "
                         "(GPU env required); 'openrouter' = hosted model "
                         "(needs OPENROUTER_API_KEY).")
    ap.add_argument("--refine-model", type=str, default=None,
                    help="Refine model: a perception.yaml key for the "
                         "local backend (e.g. qwen25_vl_7b, qwen36), or an "
                         "OpenRouter model id for the openrouter backend.")
    ap.add_argument("--refine-device", type=str, default=None,
                    help="GPU device for the local refine backend.")
    ap.add_argument("--max-chars-detection", type=int, default=None)
    ap.add_argument("--max-chars-anticipation", type=int, default=None)
    ap.add_argument("--min-confidence", type=float, default=None,
                    help="Minimum mishap confidence to include the mishap "
                         "description in the detection text.")
    ap.add_argument("--limit", type=int, default=0,
                    help="Compile at most N new segments per "
                         "(setting, dataset); 0 = all.")
    ap.add_argument("--overwrite", action="store_true",
                    help="Recompile keys that already exist in the output.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print template texts; no LLM calls, no writes.")
    args = ap.parse_args()

    # ── Config block (scripts.closed_prompts) ─────────────────────────
    cp_cfg: Dict[str, Any] = {}
    if args.config:
        from configs import load_base_config, set_config_path
        set_config_path(args.config)
        cp_cfg = (load_base_config().get("scripts", {})
                  .get("closed_prompts", {}) or {})

    def _resolve(cli_val: Any, cfg_key: str, default: Any) -> Any:
        if cli_val is not None:
            return cli_val
        v = cp_cfg.get(cfg_key)
        return default if v is None else v

    def _as_list(val: Any) -> List[str]:
        if isinstance(val, str):
            return [x.strip() for x in val.split(",") if x.strip()]
        return [str(x) for x in (val or [])]

    settings = _as_list(_resolve(args.settings, "settings", list(SETTINGS)))
    unknown = [s for s in settings if s not in SETTINGS]
    if unknown:
        sys.exit(f"ERROR: unknown setting(s) {unknown}; choose from "
                 f"{list(SETTINGS)}")

    datasets = _as_list(_resolve(args.datasets, "datasets", []))
    if not datasets:
        sys.exit("ERROR: no datasets given — pass --datasets or set "
                 "scripts.closed_prompts.datasets in the config.")

    predictions_root = _resolve(args.predictions_root, "predictions_root",
                                None)
    if predictions_root is None:
        if not args.config:
            sys.exit("ERROR: pass --predictions-root or --config.")
        from configs import get_output_dir
        predictions_root = get_output_dir()
    args.predictions_root = Path(predictions_root).resolve()
    out_dir = _resolve(args.out_dir, "out_dir", None)
    args.out_dir = (Path(out_dir) if out_dir
                    else args.predictions_root / "closed_prompts")

    if not args.predictions_root.is_dir():
        sys.exit(f"ERROR: predictions root does not exist: "
                 f"{args.predictions_root}")

    trees = {
        "detection": _resolve(args.detection_tree, "detection_tree",
                              DEFAULT_TREES["detection"]),
        "anticipation": _resolve(args.anticipation_tree, "anticipation_tree",
                                 DEFAULT_TREES["anticipation"]),
    }
    cfg_chars = cp_cfg.get("max_chars") or {}
    max_chars = {
        "detection": int(args.max_chars_detection
                         or cfg_chars.get("detection")
                         or DEFAULT_MAX_CHARS["detection"]),
        "anticipation": int(args.max_chars_anticipation
                            or cfg_chars.get("anticipation")
                            or DEFAULT_MAX_CHARS["anticipation"]),
    }
    args.vlm_model = _resolve(args.vlm_model, "vlm_model", "*")
    args.min_confidence = float(
        _resolve(args.min_confidence, "min_confidence", 0.0))
    args.refine = bool(_resolve(args.refine, "refine", True))
    args.refine_backend = _resolve(args.refine_backend, "refine_backend",
                                   DEFAULT_REFINE_BACKEND)
    if args.refine_backend not in REFINE_BACKENDS:
        sys.exit(f"ERROR: unknown refine_backend "
                 f"{args.refine_backend!r}; choose from "
                 f"{list(REFINE_BACKENDS)}")
    args.refine_model = _resolve(
        args.refine_model, "refine_model",
        DEFAULT_REFINE_MODELS[args.refine_backend])
    args.refine_device = _resolve(args.refine_device, "refine_device",
                                  "cuda:0")

    refiner = None
    if args.refine and not args.dry_run:
        if args.refine_backend == "local":
            refiner = LocalRefiner(
                args.refine_model,
                device=args.refine_device,
                max_new_tokens=int(
                    cp_cfg.get("refine_max_new_tokens", 512)),
                vlm_overrides=cp_cfg.get("vlm_overrides") or None,
            )
        else:
            refiner = OpenRouterRefiner(
                args.refine_model,
                provider=cp_cfg.get("provider") or {})

    print("=" * 64)
    print("  Closed-model prompt compilation")
    print("=" * 64)
    print(f"  predictions : {args.predictions_root}")
    print(f"  out_dir     : {args.out_dir}")
    print(f"  datasets    : {datasets}")
    print(f"  settings    : {settings}")
    for s in settings:
        print(f"    {s:<12}: tree={trees[s]}  max_chars={max_chars[s]}")
    print(f"  vlm_model   : {args.vlm_model}")
    if refiner is None:
        print("  refine      : off (template only)")
    elif refiner.backend == "local":
        print(f"  refine      : local {args.refine_model} "
              f"({args.refine_device}, lazy-loaded)")
    else:
        print(f"  refine      : openrouter {args.refine_model}")
    if args.dry_run:
        print("  DRY RUN — no LLM calls, no files written")
    print("=" * 64)

    totals: Dict[str, int] = {}
    try:
        for setting in settings:
            for dataset in datasets:
                paths = discover_predictions(
                    args.predictions_root, trees[setting], args.vlm_model,
                    dataset,
                )
                print(f"\n  [{setting}/{dataset}] {len(paths)} prediction "
                      f"files under {trees[setting]}")
                if not paths:
                    continue
                stats = compile_setting(
                    setting, dataset, paths, args.out_dir, refiner,
                    max_chars[setting], args.min_confidence,
                    args.overwrite, args.dry_run, args.limit,
                )
                print(f"    {stats}")
                for k, v in stats.items():
                    totals[k] = totals.get(k, 0) + v
    finally:
        if refiner is not None:
            refiner.close()

    print(f"\n--- total --- {totals or 'nothing found'}")


if __name__ == "__main__":
    main()
