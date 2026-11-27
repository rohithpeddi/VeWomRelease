#!/usr/bin/env python
"""Context probes, negative windows and injected-edit contrasts (§2.4, §2.6).

These are the rows that separate "recognises annotated failure signatures" from "responds to the
physical evidence" (§D.3).  All three come from the audited annotation, never from the Physion
free text.

**Context probes.**  An annotated (cause, effect) pair in a *plausible* clip yields TWO windows:
one where the cause is visible and one cropped to exclude it.  The correct answer changes with
the evidence — ``explained: true`` with the cause, ``"uncertain"`` with ``offscreen_interaction``
marked plausible without it.  A model that answers the same way on both halves cannot score on
both, and the *violation-assertion rate* on the cause-cropped half is the failure mode §6.3
reports.  These windows are the one deliberate exception to the crop policy (§2.7).

**Negative windows.**  1.5 s windows of human-verified clean clips, at least 1.0 s from any
annotated event.  ``human_verified`` only: tool silence is not verification and an unaudited
"No Issue" is a weak negative (§2.4, §B.6).

**Injected-edit contrasts.**  A benchmark original and the same clip with a cut, freeze,
reversal or speed ramp inserted by ``scripts/build_artefact_video_floors.py`` (kinds ``edit_*``).
These are ``edit_or_cut`` anomalies, **not** generator glitches: they are flagged, trained at a
small share, and reported separately — never pooled with Physion numbers.  §9.10 is the risk
they carry: enough of them and the model learns "cut = anomaly" on real footage, which is why
the hard-plausible-negative FP rate on clips with real cuts is monitored.

Input: the adjudicated audit (``--audited``), whose shape is the contract the annotation tool
must write:

    {"version": "audited_v1",
     "clips": [{"video_id", "filename", "duration_s", "generator", "scene_id",
                "source": "physion" | "real" | "injected",
                "human_verified_clean": bool,
                "events": [{"t", "span", "category", "mechanism",
                            "entity": {"class", "instance", "entity_id", "aliases"},
                            "severity", "explanation": {...}}],
                "ambiguous_windows": [[a, b], ...],
                "cause_effect_pairs": [{"cause_t", "effect_t", "entity": {...},
                                        "cause_description"}],
                "physion_review": {"verdict": "confirmed|imprecise_time|wrong_category|missed"}}]}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.physics.contracts import EntityRef, Event, Explanation, load_contract  # noqa: E402
from training.physics.rows import Row, write_rows  # noqa: E402

NEGATIVE_WINDOW_S = 1.5
NEGATIVE_CLEARANCE_S = 1.0
PROBE_PAD_S = 0.4


def load_audited(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    clips = doc.get("clips") if isinstance(doc, dict) else doc
    if not isinstance(clips, list):
        raise ValueError("audited file must hold a list of clips")
    return clips


def audited_events(clip: Dict[str, Any]) -> List[Event]:
    out: List[Event] = []
    for raw in clip.get("events") or []:
        ent = raw.get("entity") or {}
        out.append(Event(
            t=(None if raw.get("t") is None else float(raw["t"])),
            span=(tuple(float(x) for x in raw["span"]) if raw.get("span") else None),
            category=str(raw.get("category", "")).upper(),
            mechanism=str(raw.get("mechanism", "")).lower(),
            entity=EntityRef(cls=str(ent.get("class", "")),
                             instance=ent.get("instance"),
                             entity_id=ent.get("entity_id"),
                             aliases=tuple(ent.get("aliases") or ())),
            explanation=(Explanation.from_dict(raw["explanation"])
                         if raw.get("explanation") else None),
            severity=(None if raw.get("severity") is None else int(raw["severity"]))))
    return out


# =================================================================================================
# Context probes
# =================================================================================================

def probe_rows(clip: Dict[str, Any], split: str = "", cell: str = "") -> List[Row]:
    rows: List[Row] = []
    duration = float(clip.get("duration_s") or 0.0)
    for k, pair in enumerate(clip.get("cause_effect_pairs") or []):
        cause_t = float(pair["cause_t"])
        effect_t = float(pair["effect_t"])
        if effect_t <= cause_t:
            continue
        entity = (pair.get("entity") or {}).get("instance") or \
                 (pair.get("entity") or {}).get("class") or "object"

        with_cause = (max(0.0, cause_t - PROBE_PAD_S), min(duration, effect_t + PROBE_PAD_S))
        # The cropped window starts AFTER the cause: what would explain the motion is off screen.
        cropped = (min(duration, cause_t + PROBE_PAD_S), min(duration, effect_t + PROBE_PAD_S))
        if cropped[1] - cropped[0] < 0.4:
            continue

        for half, window, explained, cause_visible in (
                ("with_cause", with_cause, True, True),
                ("cause_cropped", cropped, "uncertain", False)):
            rows.append(Row(
                row_id="%s#probe%d#%s" % (clip["video_id"], k, half),
                schema_id="context_probe",
                tier="R+" if clip.get("source") == "real" else "X",
                video_ids=[clip["video_id"]],
                video_paths=[clip.get("filename", "")],
                scene_id=clip.get("scene_id", ""),
                generator=clip.get("generator", ""),
                split=split, cell=cell,
                clip_duration_s=duration,
                duration_s=round(window[1] - window[0], 3),
                window=window,
                events=[],
                explained=explained,
                cause_visible=cause_visible,
                cause=(pair.get("cause_description") if cause_visible else None),
                gold_alternative=(None if cause_visible else "offscreen_interaction"),
                flags={"negative_source": "human_verified",
                       "probe_pair": "%s#probe%d" % (clip["video_id"], k),
                       "probe_half": half,
                       "crop_exempt": True},         # §2.7: defined by the annotation, not the policy
                prompt_args={"entity": entity,
                             "t": round(effect_t - window[0], 1)}))
    return rows


# =================================================================================================
# Negative windows
# =================================================================================================

def negative_windows(clip: Dict[str, Any], *, window_s: float = NEGATIVE_WINDOW_S,
                     clearance_s: float = NEGATIVE_CLEARANCE_S,
                     split: str = "", cell: str = "") -> List[Row]:
    """1.5 s windows at least 1.0 s from any event, on human-verified clean clips only."""
    if not clip.get("human_verified_clean"):
        return []
    duration = float(clip.get("duration_s") or 0.0)
    events = audited_events(clip)
    busy: List[Tuple[float, float]] = []
    for e in events:
        if e.whole_clip:
            return []
        lo = (e.span[0] if e.span else e.t)
        hi = (e.span[1] if e.span else e.t)
        if lo is None or hi is None:
            continue
        busy.append((lo - clearance_s, hi + clearance_s))
    for a, b in clip.get("ambiguous_windows") or []:
        busy.append((float(a) - clearance_s, float(b) + clearance_s))

    rows: List[Row] = []
    start = 0.0
    idx = 0
    while start + window_s <= duration + 1e-6:
        end = start + window_s
        if not any(not (end <= b0 or b1 <= start) for b0, b1 in busy):
            rows.append(Row(
                row_id="%s#neg%d" % (clip["video_id"], idx),
                schema_id="verify_window",
                tier="R+" if clip.get("source") == "real" else "X0",
                video_ids=[clip["video_id"]],
                video_paths=[clip.get("filename", "")],
                scene_id=clip.get("scene_id", ""),
                generator=clip.get("generator", ""),
                split=split, cell=cell,
                clip_duration_s=duration,
                duration_s=round(window_s, 3),
                window=(round(start, 3), round(end, 3)),
                events=[],
                present=False,
                why_plausible="",
                flags={"negative_source": "human_verified"},
                prompt_args={"a": 0.0, "b": round(window_s, 1)}))
            idx += 1
        start += window_s
    return rows


# =================================================================================================
# Injected-edit contrasts
# =================================================================================================

EDIT_KINDS = ("edit_cut", "edit_freeze", "edit_reverse", "edit_speed_ramp")


def edit_specs(clips: Sequence[Dict[str, Any]], *, kinds: Sequence[str] = EDIT_KINDS,
               limit: int = 0) -> List[Dict[str, Any]]:
    """The render list for ``scripts/build_artefact_video_floors.py --kinds edit_*``.

    This script does not render video; it names which original gets which edit, so the pairing
    is recorded before any pixels move and the contrast row can be built from the sidecar.
    """
    out: List[Dict[str, Any]] = []
    pool = [c for c in clips if c.get("source") == "real" and c.get("human_verified_clean")]
    for i, clip in enumerate(pool if not limit else pool[:limit]):
        kind = kinds[i % len(kinds)]
        out.append({"video_id": clip["video_id"], "filename": clip.get("filename"),
                    "kind": kind, "duration_s": clip.get("duration_s"),
                    "expected_alternative": "edit_or_cut",
                    "flagged": True,
                    "note": "an edit, not a generator glitch: reported separately (§2.4)"})
    return out


def edit_contrast_rows(specs: Sequence[Dict[str, Any]], edited_root: Optional[Path],
                       split: str = "", cell: str = "") -> List[Row]:
    """``contrast`` rows pairing each original with its edited sibling, flagged."""
    rows: List[Row] = []
    for spec in specs:
        edited = (str(Path(edited_root) / spec["kind"] / ("%s.mp4" % Path(
            spec.get("filename") or spec["video_id"]).stem)) if edited_root else "")
        rows.append(Row(
            row_id="%s#%s#contrast" % (spec["video_id"], spec["kind"]),
            schema_id="contrast",
            tier="R+",
            video_ids=[spec["video_id"], "%s#%s" % (spec["video_id"], spec["kind"])],
            video_paths=[spec.get("filename", ""), edited],
            duration_s=float(spec.get("duration_s") or 0.0),
            clip_duration_s=float(spec.get("duration_s") or 0.0),
            split=split, cell=cell,
            events=[],
            implausible="B",
            gold_alternative="edit_or_cut",
            flags={"injected_edit": True, "edit_kind": spec["kind"],
                   "report_separately": True}))
    return rows


# =================================================================================================
# CLI
# =================================================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audited", required=True, help="the adjudicated audit (audited_v1)")
    ap.add_argument("--splits", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--edited-root", default=None,
                    help="where build_artefact_video_floors.py wrote the edit_* clips")
    ap.add_argument("--edit-limit", type=int, default=0)
    args = ap.parse_args(argv)

    clips = load_audited(Path(args.audited))
    video_info: Dict[str, Any] = {}
    if args.splits:
        with open(args.splits, "r", encoding="utf-8") as f:
            video_info = (json.load(f).get("videos") or {})

    probes: List[Row] = []
    negatives: List[Row] = []
    for clip in clips:
        info = video_info.get(clip.get("video_id", "")) or {}
        split, cell = info.get("split", ""), info.get("cell", "")
        probes.extend(probe_rows(clip, split, cell))
        negatives.extend(negative_windows(clip, split=split, cell=cell))

    specs = edit_specs(clips, limit=args.edit_limit)
    edits = edit_contrast_rows(specs, Path(args.edited_root) if args.edited_root else None)

    out = Path(args.out_dir)
    n_p = write_rows(probes, out / "context_probes.jsonl")
    n_n = write_rows(negatives, out / "negative_windows.jsonl")
    n_e = write_rows(edits, out / "edit_contrasts.jsonl")
    with open(out / "edit_specs.json", "w", encoding="utf-8") as f:
        json.dump(specs, f, indent=2)

    report = {"probes": n_p, "probe_pairs": n_p // 2, "negative_windows": n_n,
              "edit_contrasts": n_e, "clips": len(clips),
              "contract": load_contract().get("version"),
              "next": ("render the edits: python scripts/build_artefact_video_floors.py "
                       "--kinds %s --video-ids ..." % " ".join(EDIT_KINDS))}
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
