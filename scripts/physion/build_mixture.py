#!/usr/bin/env python
"""Assemble the SFT mixture (``setup/MLLM_FT_PHYSICS.md`` §4.2).

The §4.2 table is a share of **tokens**, not of rows, and the two differ by a lot: a two-clip
``contrast`` prompt costs twice the visual tokens of a single clip, and a 7.8 s Sora clip costs
1.6× a 4.8 s Kling clip at the same frame rate.  A row-count mixture that looked like the table
would not be the table.  So this script

1. builds every candidate row from the compiled labels, the audited audit, the sibling pairs and
   the probe files;
2. prices each one — ``(H/32)(W/32)`` visual tokens per **frame pair** (§2.7) times the frames
   ``f_s * duration`` implies, times the number of clips, plus the target's own tokens;
3. solves for the largest total budget under which every slice's share is *available*, and
   samples each slice to its share, scene-stratified and seeded;
4. reports the achieved share against the target and **fails** above ``share_tolerance``, rather
   than shipping a mixture that quietly differs from the one the design specifies.

What it refuses to do:

* mark a Physion row exhaustive (§2.2) — ``count`` and ``prec`` never see a partial row;
* give a partial row an ``expected`` / ``violation`` / ``alternatives`` target (§2.2) —
  ``supervises_explanation`` is ``False`` wherever ``observed`` could not be filled verbatim;
* put a dev or test scene in the training mixture, or an untouched-generator clip anywhere
  except the ``test-*`` cells (§2.5) — both are assertions, not filters;
* put ``provenance`` / ``seam`` rows in the anomaly-focused mixture at all (§E, 0 %).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml  # noqa: E402

from scripts.physion.build_probes import audited_events  # noqa: E402
from scripts.physion.crop_labels import CropStats, crop_labels, index_events  # noqa: E402
from training.physics.contracts import (OBSERVED_ONLY, EntityRef, Event,  # noqa: E402
                                        Explanation, canonical_dump, contract_version,
                                        events_payload, load_contract, schema_spec)
from training.physics.prompts import build_system, build_user, prompt_version  # noqa: E402
from training.physics.rows import Row, iter_jsonl, read_rows, write_rows  # noqa: E402

SFT_CONFIG = REPO_ROOT / "configs" / "training" / "physics_sft.yaml"

# §2.7: the processor makes (H/32)(W/32) visual tokens per FRAME PAIR (patch 16, merge 2,
# temporal patch 2).  448x256 -> 112 per pair.  Measured at step 0 on 50 clips and 20 two-clip
# prompts (§10.0); until then this is the arithmetic the design states.
DEFAULT_RESOLUTION = (448, 256)


def visual_tokens(duration_s: float, fps: int, resolution: Tuple[int, int],
                  n_clips: int = 1) -> int:
    w, h = resolution
    per_pair = (w // 32) * (h // 32)
    frames = max(2, int(round(fps * duration_s)))
    return int(per_pair * (frames / 2.0) * n_clips)


def target_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3) + 8


def row_cost(row: Row, target: str, contract: Dict[str, Any],
             resolution: Tuple[int, int] = DEFAULT_RESOLUTION) -> int:
    from training.physics.prompts import sampling_fps    # local: keeps the import graph shallow
    fps = sampling_fps(row.duration_s, contract)
    return visual_tokens(row.duration_s, fps, resolution, row.n_clips) + target_tokens(target)


# =================================================================================================
# Row builders
# =================================================================================================

def _event_from_item(item: Dict[str, Any], clip: Dict[str, Any]) -> Optional[Event]:
    """One compiled annotation item -> one gold event, or ``None`` when it carries no witness."""
    if item.get("t") is None and not item.get("whole_clip"):
        return None
    mech = item.get("mechanism")
    cat = item.get("category")
    if not cat or not mech:
        return None
    ent = item.get("entity") or {}
    explanation = None
    if item.get("observed"):
        # `observed` ONLY, verbatim (§2.2).  The other three parts stay empty and the row is
        # marked as not supervising the explanation.
        explanation = Explanation(observed=item["observed"], expected="", violation="",
                                  alternatives=(), confidence=0.0)
    return Event(t=item.get("t"),
                 span=(tuple(item["span"]) if item.get("span") else None),
                 category=cat, mechanism=mech,
                 entity=EntityRef(cls=ent.get("class") or "object",
                                  instance=ent.get("instance")),
                 explanation=explanation,
                 severity=item.get("severity_inherited"),
                 whole_clip=bool(item.get("whole_clip")),
                 flags=dict(item.get("flags") or {}))


def physion_rows(clip: Dict[str, Any], info: Dict[str, Any]) -> List[Row]:
    """Tier A/B and C rows from one compiled Physion clip (§1.2)."""
    events = [e for e in (_event_from_item(i, clip) for i in clip.get("items") or []) if e]
    duration = float(clip.get("duration_s") or 0.0)
    base = dict(video_ids=[clip["video_id"]], video_paths=[clip.get("filename", "")],
                scene_id=clip.get("scene_id", ""), generator=clip.get("generator", ""),
                split=info.get("split", ""), cell=info.get("cell", ""),
                duration_s=duration, clip_duration_s=duration, exhaustive=False,
                n_items=clip.get("n_items"))
    out: List[Row] = []

    if not clip.get("has_glitches"):
        # Tier N: an unaudited "No Issue" is a WEAK negative (§2.4) — half weight, and the
        # design records that "how often No Issue is wrong" is still an open question (§9.1).
        out.append(Row(row_id="%s#anomaly_list" % clip["video_id"], schema_id="anomaly_list",
                       tier="N", weight=0.5, events=[], clip_severity=0,
                       dominant_category=None,
                       flags={"negative_source": "weak"}, **base))
        # The clip-level question on a clean clip.  Without it the verdict task only ever sees
        # glitched clips and cannot learn to say "clean" -- detection needs both classes.
        out.append(Row(row_id="%s#verdict" % clip["video_id"], schema_id="verdict",
                       tier="N", events=[], clip_severity=0, dominant_category=None,
                       flags={"negative_source": "weak"}, **base))
        return out

    # A "throughout" annotation (2,484 of them, §2.1) has a category and a severity but no
    # witness.  It is gold for MATCHING, and it is not a target for "localise one event": a
    # midpoint would be a witness the annotator never gave.  Such a clip supports a verdict.
    timed = [e for e in events if e.t is not None]
    if not timed:
        out.append(Row(row_id="%s#verdict" % clip["video_id"], schema_id="verdict", tier="C",
                       events=[], clip_severity=clip.get("clip_severity"),
                       dominant_category=clip.get("clip_category"),
                       flags={"time_source": ("whole_clip" if events else "none")}, **base))
        return out

    # §2.2: the normaliser fills `observed` and nothing else.  OBSERVED_ONLY is the supervision
    # level that says so; the target carries the one part the annotation supports and invents
    # no physics for the other three.
    # Every glitched clip also answers the clip-level question (§1.2 verdict), not only the
    # ones without a usable time: the detection task needs the positives as much as the clean.
    if clip.get("clip_severity") is not None and int(clip.get("clip_severity") or 0) > 0:
        out.append(Row(row_id="%s#verdict" % clip["video_id"], schema_id="verdict", tier="C",
                       events=[], clip_severity=int(clip["clip_severity"]),
                       dominant_category=clip.get("clip_category"),
                       flags={"time_source": "parsed"}, **base))
    supervises_expl = (OBSERVED_ONLY
                       if any(e.explanation is not None and e.explanation.observed
                              for e in events) else False)
    out.append(Row(row_id="%s#salient_one" % clip["video_id"], schema_id="salient_one", tier="A",
                   events=events, supervises_explanation=supervises_expl,
                   flags={"explanation_source": ("annotation_verbatim" if supervises_expl
                                                 else "none")}, **base))

    timed_idx = [i for i, e in enumerate(events) if e.t is not None and not e.whole_clip]
    if timed_idx:
        idx = timed_idx[0]
        e = events[idx]
        a = max(0.0, (e.span[0] if e.span else e.t) - 0.5)
        b = min(duration, (e.span[1] if e.span else e.t) + 0.5)
        out.append(Row(row_id="%s#region_one" % clip["video_id"], schema_id="region_one",
                       tier="A", events=events, designated_index=idx,
                       supervises_explanation=(OBSERVED_ONLY
                                               if (e.explanation is not None
                                                   and e.explanation.observed) else False),
                       prompt_args={"a": round(a, 1), "b": round(b, 1)}, **base))

        # A POSITIVE verification window only: a Physion row cannot certify that some other
        # window is empty (§1.2, §C.2).  Negative windows come from the audited sets.
        win = (max(0.0, (e.t or 0.0) - 0.75), min(duration, (e.t or 0.0) + 0.75))
        shifted = [_shift_event(x, win) for x in events]
        shifted = [x for x in shifted if x is not None]
        if shifted:
            wbase = dict(base)
            wbase.pop("duration_s")
            out.append(Row(row_id="%s#verify_pos" % clip["video_id"], schema_id="verify_window",
                           tier="A", events=shifted, present=True, window=win,
                           duration_s=round(win[1] - win[0], 3),
                           supervises_explanation=False,
                           prompt_args={"a": 0.0, "b": round(win[1] - win[0], 1)}, **wbase))
    return out


def caption_rows(clip: Dict[str, Any], info: Dict[str, Any]) -> List[Row]:
    """One captioning row per clip with a Physion caption (tier CAP, SFT only).

    The caption is the TARGET; it never appears in any prompt (§3).  Note what it is: the
    dataset's description of the intended content, so on a glitched clip it describes the scene
    the generator was asked for, not the defect.
    """
    text = (clip.get("caption") or "").strip()
    if not text:
        return []
    duration = float(clip.get("duration_s") or 0.0)
    return [Row(row_id="%s#caption" % clip["video_id"], schema_id="caption", tier="CAP",
                video_ids=[clip["video_id"]], video_paths=[clip.get("filename", "")],
                scene_id=clip.get("scene_id", ""), generator=clip.get("generator", ""),
                split=info.get("split", ""), cell=info.get("cell", ""),
                duration_s=duration, clip_duration_s=duration, caption=text)]


def _shift_event(e: Event, window: Tuple[float, float]) -> Optional[Event]:
    if e.whole_clip:
        return e
    if e.t is None or not (window[0] <= e.t <= window[1]):
        return None
    span = None
    if e.span is not None:
        span = (max(e.span[0], window[0]) - window[0], min(e.span[1], window[1]) - window[0])
    return Event(t=e.t - window[0], span=span, category=e.category, mechanism=e.mechanism,
                 entity=e.entity, explanation=e.explanation, severity=e.severity,
                 flags=dict(e.flags))


def sibling_rows(pair: Dict[str, Any], info_a: Dict[str, Any],
                 glitched_clip: Optional[Dict[str, Any]] = None) -> List[Row]:
    """Tier K: ``contrast`` and ``pairwise`` over one clean x glitched same-scene pair (§2.6).

    The contrast answer names a clip AND the event in it (§1.2), so the glitched clip's compiled
    events travel with the row; the ``contrast`` term and the event terms are scored separately
    (§5.4 case 19).  A glitched clip with no usable witness supports the preference question
    only, so it yields ``pairwise`` alone rather than a target with an empty event.

    The glitched clip is placed at A or B by a hash of the pair id (half each).  A fixed
    position teaches "always answer B" -- v2 did exactly that and scored at chance on a test
    whose positions are randomised.  The duration is the glitched clip's: the event is on its
    clock.
    """
    import hashlib                                              # noqa: PLC0415
    clean, glitched = pair["clean"], pair["glitched"]
    glitched_first = int(hashlib.sha1(pair["pair_id"].encode("utf-8")).hexdigest()[:8], 16) % 2 == 1
    order = [glitched, clean] if glitched_first else [clean, glitched]
    bad, good = ("A", "B") if glitched_first else ("B", "A")
    duration = float(glitched.get("duration_s") or clean.get("duration_s") or 0.0)
    base = dict(video_ids=[x["video_id"] for x in order],
                video_paths=[x.get("filename", "") for x in order],
                scene_id=pair.get("scene_id", ""),
                generator="%s|%s" % (order[0].get("generator"), order[1].get("generator")),
                split=pair.get("split", ""), cell=(info_a or {}).get("cell", ""),
                duration_s=duration, clip_duration_s=duration)
    out = [Row(row_id="%s#pairwise" % pair["pair_id"], schema_id="pairwise", tier="K",
               prefer=good, events=[], **base)]
    events = [e for e in (_event_from_item(i, glitched_clip or {})
                          for i in ((glitched_clip or {}).get("items") or [])) if e]
    usable = [e for e in events if e.t is not None and e.severity is not None]
    if usable:
        out.insert(0, Row(row_id="%s#contrast" % pair["pair_id"], schema_id="contrast", tier="K",
                          implausible=bad, events=usable, supervises_explanation=OBSERVED_ONLY,
                          **base))
    return out


def audited_rows(clip: Dict[str, Any], info: Dict[str, Any]) -> List[Row]:
    """Tier X / X0: the exhaustive rows with rubric explanations (§2.3)."""
    events = audited_events(clip)
    duration = float(clip.get("duration_s") or 0.0)
    verified_clean = bool(clip.get("human_verified_clean"))
    tier = "X0" if verified_clean else "X"
    base = dict(video_ids=[clip["video_id"]], video_paths=[clip.get("filename", "")],
                scene_id=clip.get("scene_id", ""), generator=clip.get("generator", ""),
                split=info.get("split", ""), cell=info.get("cell", ""),
                duration_s=duration, clip_duration_s=duration, exhaustive=True)
    sev = max((int(e.severity) for e in events if e.severity is not None), default=0)
    dom = next((e.category for e in events
                if e.severity is not None and int(e.severity) == sev and sev > 0), None)
    flags = {"negative_source": "human_verified" if verified_clean else "none",
             "explanation_source": "rubric_human" if events else "none",
             "entity_source": "adjudicated"}
    out = [
        Row(row_id="%s#full_audit" % clip["video_id"], schema_id="full_audit", tier=tier,
            events=events, clip_severity=sev, dominant_category=dom, flags=dict(flags), **base),
        Row(row_id="%s#anomaly_list" % clip["video_id"], schema_id="anomaly_list", tier=tier,
            events=events, clip_severity=sev, dominant_category=dom, flags=dict(flags), **base),
    ]
    if events:
        out.append(Row(row_id="%s#salient_one" % clip["video_id"], schema_id="salient_one",
                       tier=tier, events=events, flags=dict(flags),
                       **{k: v for k, v in base.items() if k != "exhaustive"},
                       exhaustive=False))
    for k, win in enumerate(clip.get("ambiguous_windows") or []):
        a, b = float(win[0]), float(win[1])
        wbase = {k2: v for k2, v in base.items() if k2 not in ("duration_s", "exhaustive")}
        out.append(Row(row_id="%s#ambiguous%d" % (clip["video_id"], k),
                       schema_id="verify_window", tier=tier, events=[], present=None,
                       ambiguous=True, window=(a, b), duration_s=round(b - a, 3),
                       supervises_explanation=False, exhaustive=False,
                       prompt_args={"a": 0.0, "b": round(b - a, 1)}, **wbase))
    return out


# =================================================================================================
# Targets
# =================================================================================================

def _explanation_level(row: Row, spec: Dict[str, Any]):
    """How much explanation this row's target carries (§1.2, §2.2): the schema's answer unless
    the row narrows it — ``OBSERVED_ONLY`` for a Physion row whose observation clause could be
    lifted verbatim, ``False`` where it could not."""
    if spec.get("explanation") is not True:
        return False
    if row.supervises_explanation is False:
        return False
    if row.supervises_explanation == OBSERVED_ONLY:
        return OBSERVED_ONLY
    return True


SINGLE_EVENT_SCHEMAS = ("salient_one", "region_one", "contrast")


def target_event(row: Row) -> Optional[Event]:
    """The one event a single-event target names.

    Designated if the row designates one; otherwise the first event that HAS a witness and a
    severity: a whole-clip annotation has no witness, an event clipped by a crop has lost its
    severity (§2.7), and the event schema requires both.  On an observed-only row, an event
    whose observation could be lifted verbatim is preferred, so the explanation target exists.
    """
    d = row.designated()
    if row.designated_index is not None:
        return d if (d is not None and d.t is not None and d.severity is not None) else None
    usable = [e for e in row.events if e.t is not None and e.severity is not None]
    if not usable:
        return None
    if row.supervises_explanation == OBSERVED_ONLY:
        with_obs = [e for e in usable if e.explanation is not None and e.explanation.observed]
        if with_obs:
            return with_obs[0]
    return usable[0]


def settle_supervision(row: Row) -> None:
    """A Physion row supervises `observed` exactly when its TARGET event carries one.  Decided
    after cropping and event choice, because either can remove the event that had it."""
    if row.schema_id not in SINGLE_EVENT_SCHEMAS or row.supervises_explanation is None:
        return
    ev = target_event(row)
    has_obs = ev is not None and ev.explanation is not None and bool(ev.explanation.observed)
    row.supervises_explanation = OBSERVED_ONLY if has_obs else False


def build_target(row: Row, contract: Dict[str, Any]) -> str:
    """The SFT target: canonical key order, one decimal for seconds, only supervised fields."""
    spec = schema_spec(row.schema_id, contract)
    sid = row.schema_id
    if sid == "caption":
        if not row.caption:
            raise ValueError("%s: caption row without a caption" % row.row_id)
        return canonical_dump({"caption": row.caption})
    if sid in ("full_audit", "anomaly_list"):
        payload = events_payload(row.events, schema_id=sid, contract=contract,
                                 rationale=row.rationale)
    elif sid in ("salient_one", "region_one"):
        settle_supervision(row)
        ev = target_event(row)
        if ev is None:
            raise ValueError("%s: %s needs an event with a witness; a whole-clip annotation "
                             "supports a verdict, not a localisation target" % (row.row_id, sid))
        payload = {"anomalies": [ev.to_dict(
            with_explanation=_explanation_level(row, spec))]}
    elif sid == "verify_window":
        if row.present:
            # A whole-clip event rides along in the window as gold for MATCHING, but the answer
            # must name an event with a witness.
            ev = next((e for e in row.events if e.t is not None and e.severity is not None),
                      None)
            if ev is None:
                raise ValueError("%s: positive window with no witnessed event" % row.row_id)
            payload = {"present": True, "event": ev.to_dict(
                with_explanation=(row.supervises_explanation is True))}
        else:
            payload = {"present": False,
                       "why_plausible": row.why_plausible or
                       "nothing in this window is physically implausible"}
    elif sid == "verdict":
        if row.clip_severity is None:
            # Never default to 0: that silently relabels a glitched clip as clean.
            raise ValueError("%s: verdict row without a clip severity" % row.row_id)
        payload = {"anomalous": int(row.clip_severity) > 0,
                   "severity": int(row.clip_severity),
                   "dominant_category": (row.dominant_category
                                         if int(row.clip_severity) > 0 else None)}
    elif sid == "contrast":
        settle_supervision(row)
        payload = {"implausible": row.implausible}
        ev = target_event(row)
        if ev is not None:
            payload["event"] = ev.to_dict(with_explanation=_explanation_level(row, spec))
        elif row.implausible != "neither":
            raise ValueError("%s: a contrast target names a clip AND the event in it (§1.2); "
                             "a pair whose glitched side has no witness is a pairwise row"
                             % row.row_id)
    elif sid == "context_probe":
        alts = [{"cause": row.gold_alternative or "none",
                 "plausible": bool(row.gold_alternative),
                 "why": ("the cause of the motion is outside this window"
                         if row.gold_alternative else "everything needed is visible")}]
        payload = {"explained": row.explained, "cause": row.cause, "alternatives": alts}
    elif sid == "pairwise":
        payload = {"prefer": row.prefer, "reason": "the other clip contains a physical violation"}
    else:
        raise ValueError("no target builder for %s" % sid)
    return canonical_dump(payload)


# =================================================================================================
# The solver
# =================================================================================================

@dataclass
class Priced:
    row: Row
    target: str
    cost: int
    slice_name: str


def price_all(rows: Iterable[Tuple[str, Row]], contract: Dict[str, Any],
              resolution: Tuple[int, int]) -> List[Priced]:
    out: List[Priced] = []
    for slice_name, row in rows:
        try:
            target = build_target(row, contract)
        except Exception as exc:                       # a row that cannot be rendered is a bug
            print("SKIP %s (%s): %s" % (row.row_id, row.schema_id, exc), file=sys.stderr)
            continue
        out.append(Priced(row=row, target=target,
                          cost=row_cost(row, target, contract, resolution),
                          slice_name=slice_name))
    return out


def solve(priced: Sequence[Priced], shares: Dict[str, float], repeats: Dict[str, int],
          *, seed: int, tolerance: float) -> Tuple[List[Priced], Dict[str, Any]]:
    """Pick the largest total token budget under which every slice can reach its share."""
    by_slice: Dict[str, List[Priced]] = defaultdict(list)
    for p in priced:
        by_slice[p.slice_name].append(p)

    available = {name: sum(p.cost for p in items) * max(1, repeats.get(name, 1))
                 for name, items in by_slice.items()}
    wanted = {name: share for name, share in shares.items() if share > 0}
    # A slice with no candidates would drive the budget to zero and empty the whole mixture.
    # It is reported by name instead, and the remaining shares are renormalised so the build
    # still produces something — but the report says which part of §4.2 is missing, because a
    # mixture that silently dropped `physion_c` is not the mixture the design specifies.
    missing = sorted(name for name in wanted if available.get(name, 0) <= 0)
    usable = {name: s for name, s in wanted.items() if name not in missing}
    scale = sum(usable.values()) or 1.0
    norm = {name: s / scale for name, s in usable.items()}
    budgets = [available[name] / norm[name] for name in norm]
    total = min(budgets) if budgets else 0.0
    shares = dict(norm)

    rng = random.Random(seed)
    chosen: List[Priced] = []
    achieved: Dict[str, int] = {}
    for name, share in shares.items():
        if share <= 0:
            continue
        want = share * total
        pool = list(by_slice.get(name, []))
        if not pool:
            achieved[name] = 0
            continue
        # Scene-stratified order: one scene must not fill a slice on its own.
        rng.shuffle(pool)
        pool.sort(key=lambda p: _scene_rank(p, rng))
        spent, i = 0, 0
        reps = max(1, repeats.get(name, 1))
        while spent < want and i < len(pool) * reps:
            p = pool[i % len(pool)]
            chosen.append(p)
            spent += p.cost
            i += 1
        achieved[name] = spent

    grand = sum(achieved.values()) or 1
    report = {"total_tokens": grand,
              "shares": {name: {"target": shares.get(name, 0.0),
                                "achieved": achieved.get(name, 0) / grand,
                                "tokens": achieved.get(name, 0),
                                "available": available.get(name, 0)}
                         for name in shares},
              "rows": len(chosen),
              "missing_slices": missing,
              "requested_shares": wanted,
              "renormalised": bool(missing)}
    report["max_residual"] = max((abs(v["target"] - v["achieved"])
                                  for v in report["shares"].values()), default=0.0)
    report["within_tolerance"] = report["max_residual"] <= tolerance
    return chosen, report


def _scene_rank(p: Priced, rng: random.Random) -> Tuple[int, str]:
    return (abs(hash((p.row.scene_id, p.slice_name))) % 1000, p.row.row_id)


# =================================================================================================
# CLI
# =================================================================================================

def load_sft_config(path: Optional[str] = None) -> Dict[str, Any]:
    with open(Path(path) if path else SFT_CONFIG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


SLICE_OF_TIER = {"A": "physion_ab", "C": "physion_c", "N": "physion_n", "K": "physion_siblings",
                 "X": "audited_train", "X0": "human_verified_clean", "R+": "real_plausible"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--pairs", default=None, help="pairs.jsonl from build_contrast_index.py")
    ap.add_argument("--audited", default=None, help="the adjudicated audit (audited_v1)")
    ap.add_argument("--probes", default=None, help="context_probes.jsonl from build_probes.py")
    ap.add_argument("--negatives", default=None, help="negative_windows.jsonl")
    ap.add_argument("--edit-contrasts", default=None, help="edit_contrasts.jsonl")
    ap.add_argument("--config", default=None, help="configs/training/physics_sft.yaml")
    ap.add_argument("--arm", default="sft", help="which arm of §4.4 to build")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--crop", action="store_true",
                    help="apply the §2.7 crop policy (clip length leaks the generator)")
    ap.add_argument("--seed", type=int, default=20260919)
    ap.add_argument("--resolution", default="448x256")
    ap.add_argument("--allow-missing-slices", action="store_true",
                    help="proceed when a §4.2 slice has no candidates (a partial build: the "
                         "report names the missing slices and the shares are renormalised)")
    args = ap.parse_args(argv)

    contract = load_contract()
    cfg = load_sft_config(args.config)
    mixture = cfg.get("mixture") or {}
    arm = (cfg.get("arms") or {}).get(args.arm) or {}
    slices = {k: dict(v) for k, v in (mixture.get("slices") or {}).items()}
    for name, override in (arm.get("mixture_overrides") or {}).items():
        slices.setdefault(name, {}).update(override)

    with open(args.splits, "r", encoding="utf-8") as f:
        splits = json.load(f)
    video_info = splits.get("videos") or {}
    exclude_gens = set(arm.get("exclude_generators") or [])

    w, h = (int(x) for x in args.resolution.lower().split("x"))
    candidates: List[Tuple[str, Row]] = []

    # -- Physion --------------------------------------------------------------------------------
    clips_by_id: Dict[str, Dict[str, Any]] = {}
    for clip in iter_jsonl(Path(args.labels)):
        clips_by_id[clip["video_id"]] = clip
        info = video_info.get(clip["video_id"]) or {}
        if info.get("cell") != args.split:
            continue
        if clip.get("generator") in exclude_gens:
            continue
        for row in physion_rows(clip, info):
            name = SLICE_OF_TIER[row.tier]
            if row.schema_id == "verdict" and row.tier == "N" and "verdict_clean" in slices:
                name = "verdict_clean"
            candidates.append((name, row))
        if "captioning" in slices:
            for row in caption_rows(clip, info):
                candidates.append(("captioning", row))

    # -- siblings --------------------------------------------------------------------------------
    if args.pairs:
        for pair in iter_jsonl(Path(args.pairs)):
            # BOTH sides must belong to this cell: build_contrast_index.py decides that, and
            # the glitched clip's own cell is not enough (its clean sibling can be an
            # untouched-generator clip, §2.5).
            if not pair.get("%s_eligible" % args.split):
                continue
            info = video_info.get(pair["glitched"]["video_id"]) or {}
            for row in sibling_rows(pair, info, clips_by_id.get(pair["glitched"]["video_id"])):
                candidates.append(("physion_siblings", row))

    # -- audited ----------------------------------------------------------------------------------
    if args.audited:
        with open(args.audited, "r", encoding="utf-8") as f:
            audit = json.load(f)
        for clip in (audit.get("clips") if isinstance(audit, dict) else audit):
            info = video_info.get(clip.get("video_id", "")) or {}
            if info.get("cell") not in (args.split, ""):
                continue
            for row in audited_rows(clip, info):
                candidates.append((SLICE_OF_TIER[row.tier], row))

    # -- probes, negatives, injected edits ----------------------------------------------------
    for path, slice_name in ((args.probes, "real_plausible"),
                             (args.negatives, "real_plausible"),
                             (args.edit_contrasts, "injected_edit_positive")):
        if not path:
            continue
        for row in read_rows(Path(path)):
            candidates.append((slice_name, row))

    # -- §2.5 assertions, before anything is priced ---------------------------------------------
    for slice_name, row in candidates:
        if args.split in ("train", "dev"):
            for vid in row.video_ids:
                info = video_info.get(vid)
                if info and info["cell"] not in ("train", "dev", ""):
                    raise AssertionError("%s pulls %s from cell %s into %s"
                                         % (row.row_id, vid, info["cell"], args.split))
        if row.schema_id in ("provenance", "seam", "full_audit_ext"):
            raise AssertionError("%s: §E rows are 0 %% of the anomaly-focused mixture"
                                 % row.row_id)

    # -- crop -------------------------------------------------------------------------------------
    crop_stats = CropStats()
    if args.crop:
        rng = random.Random(args.seed)
        cropped: List[Tuple[str, Row]] = []
        for slice_name, row in candidates:
            cropped.append((slice_name, crop_labels(index_events(row), rng, contract=contract,
                                                    stats=crop_stats)))
        candidates = cropped

    priced = price_all(candidates, contract, (w, h))
    shares = {name: float(spec.get("share") or 0.0) for name, spec in slices.items()}
    repeats = {name: int(spec.get("repeats") or 1) for name, spec in slices.items()}
    chosen, report = solve(priced, shares, repeats, seed=args.seed,
                           tolerance=float(mixture.get("share_tolerance") or 0.02))

    out_dir = Path(args.out_dir)
    rows_out = []
    for p in chosen:
        row = p.row
        weight = row.weight * float(slices.get(p.slice_name, {}).get("row_weight") or 1.0)
        row.weight = weight
        row.flags.setdefault("slice", p.slice_name)
        rows_out.append(row)
    n = write_rows(rows_out, out_dir / ("%s.jsonl" % args.split))
    with open(out_dir / ("%s_targets.jsonl" % args.split), "w", encoding="utf-8") as f:
        for p in chosen:
            f.write(json.dumps({"row_id": p.row.row_id, "schema_id": p.row.schema_id,
                                "target": p.target, "cost": p.cost}, ensure_ascii=False) + "\n")

    report.update({"written": n, "arm": args.arm, "split": args.split,
                   "crop": bool(args.crop), "crop_stats": crop_stats.to_dict(),
                   "contract": contract_version(), "prompt": prompt_version(),
                   "by_schema": dict(Counter(p.row.schema_id for p in chosen)),
                   "by_tier": dict(Counter(p.row.tier for p in chosen))})
    with open(out_dir / ("%s_report.json" % args.split), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2)[:6000])
    if report["missing_slices"]:
        print("WARNING: no candidate rows for %s; their §4.2 share was redistributed over the "
              "rest and this build is NOT the specified mixture"
              % ", ".join(report["missing_slices"]), file=sys.stderr)
        if not args.allow_missing_slices:
            return 3
    if not report["within_tolerance"]:
        print("FAIL: mixture shares miss the §4.2 table by %.3f (tolerance %.3f)"
              % (report["max_residual"], float(mixture.get("share_tolerance") or 0.02)),
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
