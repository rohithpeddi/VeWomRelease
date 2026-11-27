#!/usr/bin/env python
"""The crop contract (``setup/MLLM_FT_PHYSICS.md`` §2.7).

**Why cropping exists at all.**  Clip length is a per-generator CONSTANT in Physion-Eval
(Kling / Wan 4.83 s, Hailuo 5.67 s, Veo 7.79 s, Sora 7.83 s, §2.1).  A model trained on full
clips can read the generator off the duration and can be right about "which generator" while
knowing nothing about physics — and the untouched-generator test cell would then measure the
leak, not generalisation.  A crop length drawn from one distribution **shared across
generators** removes that channel.

The rules, and the mistake each one prevents:

* ``L ~ U(2.5, 4.5)``, the SAME distribution for every generator.  A per-generator crop policy
  would put the leak straight back.
* 50 % event-centred, 50 % label-independent starts, and the **position histogram is logged**.
  All-event-centred crops teach "the anomaly is in the middle"; the histogram is what makes that
  visible if it creeps in.
* an event whose span is cut by the crop **loses its severity**.  Severity is a judgement about
  the whole event, and half an event does not support it.
* clip-level labels are **omitted on cropped partial rows**.  "severity 3, dominant C6" was a
  statement about the whole clip; on a crop it is not a statement about anything.
* exhaustive rows are **recomputed**, because on an audited row the surviving events really are
  all the events.
* ``context_probe`` rows are exempt: their windows are defined by the cause–effect annotation,
  not by this policy (§2.7).

Used by ``build_mixture.py``; importable and tested on its own.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.physics.contracts import Event, load_contract  # noqa: E402
from training.physics.rows import EXHAUSTIVE_TIERS, Row  # noqa: E402

# context probes: windows defined by the cause-effect annotation (§2.7).
# caption: the target describes the WHOLE clip; a crop would supervise text about frames the
# model was not shown.
# verdict: a CLIP-level label; on a crop it is omitted (§2.7), so a cropped verdict question
# has no answer.  (Cropping it once turned every glitched verdict row into "severity 0".)
EXEMPT_SCHEMAS = ("context_probe", "caption", "verdict")


@dataclass
class CropStats:
    """The §2.7 position histogram: where crops start, as a fraction of the clip."""

    n: int = 0
    n_skipped: int = 0
    n_event_centred: int = 0
    n_label_independent: int = 0
    n_events_kept: int = 0
    n_events_dropped: int = 0
    n_events_clipped: int = 0
    n_clip_labels_omitted: int = 0
    start_histogram: List[int] = field(default_factory=lambda: [0] * 10)
    length_sum: float = 0.0

    def note_start(self, start: float, duration: float) -> None:
        if duration <= 0:
            return
        idx = min(9, max(0, int(10.0 * start / duration)))
        self.start_histogram[idx] += 1

    def to_dict(self) -> Dict[str, Any]:
        out = dict(self.__dict__)
        out["mean_length_s"] = (self.length_sum / self.n) if self.n else 0.0
        return out


def crop_labels(row: Row, rng: Optional[random.Random] = None, *,
                contract: Optional[Dict[str, Any]] = None,
                stats: Optional[CropStats] = None) -> Row:
    """Return a cropped copy of ``row``.  A row that cannot be cropped is returned unchanged and
    counted in ``stats.n_skipped`` — silently returning a full clip from a "cropped" build is
    how a leak survives an ablation."""
    c = contract or load_contract()
    cfg = c.get("crop") or {}
    lo, hi = [float(x) for x in (cfg.get("length_s") or [2.5, 4.5])]
    rng = rng or random.Random()
    stats = stats if stats is not None else CropStats()

    duration = float(row.clip_duration_s or row.duration_s)
    if (row.schema_id in EXEMPT_SCHEMAS or row.window is not None
            or row.n_clips > 1 or duration <= lo):
        stats.n_skipped += 1
        return row

    L = min(rng.uniform(lo, hi), duration)
    latest = max(0.0, duration - L)

    centred = rng.random() < float(cfg.get("event_centred_fraction", 0.5))
    anchors = [e.anchor for e in row.events if e.anchor is not None and not e.whole_clip]
    if centred and anchors:
        anchor = rng.choice(anchors)
        start = min(latest, max(0.0, anchor - rng.uniform(0.0, 1.0) * L))
        stats.n_event_centred += 1
    else:
        start = rng.uniform(0.0, latest)
        stats.n_label_independent += 1
    end = start + L

    kept: List[Event] = []
    for e in row.events:
        new = _shift(e, start, end, cfg, stats)
        if new is not None:
            kept.append(new)
        else:
            stats.n_events_dropped += 1
    stats.n_events_kept += len(kept)
    stats.n += 1
    stats.length_sum += L
    stats.note_start(start, duration)

    exhaustive = row.exhaustive and row.tier in EXHAUSTIVE_TIERS
    if exhaustive:
        clip_sev = max((int(e.severity) for e in kept if e.severity is not None), default=0)
        dom = next((e.category for e in kept
                    if e.severity is not None and int(e.severity) == clip_sev and clip_sev > 0),
                   None)
    else:
        clip_sev, dom = None, None
        if row.clip_severity is not None or row.dominant_category is not None:
            stats.n_clip_labels_omitted += 1

    designated = None
    if row.designated_index is not None:
        target = row.events[row.designated_index] if 0 <= row.designated_index < len(row.events) \
            else None
        if target is not None:
            for i, e in enumerate(kept):
                if e.flags.get("source_index") == row.designated_index:
                    designated = i
                    break
        if designated is None:
            stats.n_skipped += 1
            return row              # the designated event did not survive: keep the full clip

    out = Row(
        row_id="%s#crop" % row.row_id,
        schema_id=row.schema_id,
        tier=row.tier,
        video_ids=list(row.video_ids),
        video_paths=list(row.video_paths),
        scene_id=row.scene_id,
        generator=row.generator,
        split=row.split,
        cell=row.cell,
        duration_s=round(L, 3),
        clip_duration_s=round(L, 3),
        window=None,
        exhaustive=row.exhaustive,
        weight=row.weight,
        # The supervision level travels with the row: a cropped partial row still supervises
        # `observed` only, and losing that here would build a target the parser rejects.
        supervises_explanation=row.supervises_explanation,
        events=kept,
        clip_severity=clip_sev,
        dominant_category=dom,
        rationale=None if not exhaustive else row.rationale,
        caption=row.caption,
        present=row.present,
        ambiguous=row.ambiguous,
        why_plausible=row.why_plausible,
        implausible=row.implausible,
        prefer=row.prefer,
        explained=row.explained,
        cause_visible=row.cause_visible,
        cause=row.cause,
        gold_alternative=row.gold_alternative,
        designated_index=designated,
        provenance=row.provenance,
        generated_span=row.generated_span,
        flags=dict(row.flags),
        prompt_args=dict(row.prompt_args),
        crop={"start_s": round(start, 3), "length_s": round(L, 3),
              "event_centred": bool(centred and anchors),
              "source_duration_s": round(duration, 3)},
        n_items=row.n_items,
    )
    if out.prompt_args:
        out.prompt_args = _shift_prompt_args(out.prompt_args, start, L)
    # A single-event question needs an event that survived the crop WITH its witness and
    # severity; otherwise the crop has removed the answer and the full clip is kept instead.
    if row.schema_id in ("salient_one", "region_one", "verify_window") and row.events:
        ok = [e for e in out.events if e.t is not None and e.severity is not None]
        target = out.designated() if out.designated_index is not None else None
        if not ok or (out.designated_index is not None
                      and (target is None or target.severity is None)):
            stats.n_skipped += 1
            return row
    return out


def _shift(e: Event, start: float, end: float, cfg: Dict[str, Any],
           stats: CropStats) -> Optional[Event]:
    if e.whole_clip:
        return Event(t=None, span=None, category=e.category, mechanism=e.mechanism,
                     entity=e.entity, explanation=e.explanation, severity=e.severity,
                     whole_clip=True, flags=dict(e.flags))
    anchor = e.anchor
    if anchor is None or not (start <= anchor <= end):
        return None
    span = None
    clipped = False
    if e.span is not None:
        s0, s1 = e.span
        clipped = s0 < start - 1e-9 or s1 > end + 1e-9
        span = (max(s0, start) - start, min(s1, end) - start)
    severity = e.severity
    if clipped and bool(cfg.get("drop_severity_when_clipped", True)):
        severity = None
        stats.n_events_clipped += 1
    flags = dict(e.flags)
    if clipped:
        flags["clipped_by_crop"] = True
    return Event(t=(e.t - start) if e.t is not None else None, span=span, category=e.category,
                 mechanism=e.mechanism, entity=e.entity, explanation=e.explanation,
                 severity=severity, whole_clip=False, flags=flags)


def _shift_prompt_args(args: Dict[str, Any], start: float, length: float) -> Dict[str, Any]:
    """A ``region_one`` question names a time range; on a crop it must name the crop's clock."""
    out = dict(args)
    for key in ("a", "b", "t"):
        if isinstance(out.get(key), (int, float)):
            out[key] = round(min(length, max(0.0, float(out[key]) - start)), 1)
    return out


def index_events(row: Row) -> Row:
    """Stamp each event with its index before cropping, so a designated event can be followed
    through the crop."""
    for i, e in enumerate(row.events):
        e.flags.setdefault("source_index", i)
    return row


__all__ = ["CropStats", "crop_labels", "index_events"]
