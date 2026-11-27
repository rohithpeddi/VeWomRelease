"""descriptions.json {stem: text} for every segment of the run (the Planner's dataset description).

Generalises ~/tmp/agentic5/make_descriptions.py (r4.1 pilot) from the 5 pilot stems to every stem
listed in the given files, with the same text: CaptainCook4D step annotations with their error
tags, or the OOPS source-video title, plus the textual ground-truth continuation when one exists.

    python scripts/agentic_full/make_descriptions.py --code $CODE --out $RUN/inputs/descriptions.json \\
        $RUN/inputs/segments_agenda_oops.txt $RUN/inputs/segments_agenda_captaincook.txt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

H = Path(os.environ.get("HOME", "~")).expanduser()
GT = H / "DATASETS" / "VideoWorldOOD" / "TextualAnticipation" / "GroundTruth"
_STEM = re.compile(r"^(ood_([a-z]+)_\d+)_seg\d+_(\d+)p(\d+)_(\d+)p(\d+)$")


def strings(obj: Any, out: List[str]) -> List[str]:
    if isinstance(obj, str) and len(obj) > 12:
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            strings(v, out)
    elif isinstance(obj, list):
        for v in obj:
            strings(v, out)
    return out


def describe(stem: str, oops: Dict[str, Any], cc: Dict[str, Any]) -> str:
    m = _STEM.match(stem)
    if not m:
        return ""
    vid, ds = m.group(1), m.group(2)
    t0, t1 = float(f"{m.group(3)}.{m.group(4)}"), float(f"{m.group(5)}.{m.group(6)}")
    base = stem.split("_seg")[0] + "_seg" + stem.split("_seg")[1].split("_")[0]
    text = ""
    gt = [p for mdl in ("qwen3vl", "gemini31pro") for p in (GT / mdl / ds).glob(f"{base}.json")] if GT.exists() else []
    if gt:
        d = json.loads(gt[0].read_text(encoding="utf-8"))
        text = str((d.get("event_prediction") or {}).get("event") or "").strip() or " ".join(strings(d, [])[:2])
    if ds == "captaincook" and vid in cc:
        steps = [st for st in cc[vid]["step_annotations"] if st["start_time"] <= t1 and st["end_time"] >= t0]
        parts = []
        for st in steps:
            errs = ", ".join(sorted({e["tag"] for e in st.get("errors", [])})) or "no error"
            parts.append(f"{st.get('modified_description') or st.get('description')} [{errs}]")
        step_text = "CaptainCook4D cooking activity %s (%s). Step(s) in this segment: %s" % (
            cc[vid]["activity_id"], "error recording" if cc[vid].get("is_error") else "normal recording",
            " ; ".join(parts))
        return step_text + (" Ground-truth continuation: " + text if text else "")
    if ds == "oops" and vid in oops:
        title = Path(oops[vid]["orig_video_id"]).stem
        return ("OOPS unintentional-action clip from '%s': an everyday action goes wrong at the point of no return."
                % title + (" Ground-truth continuation: " + text if text else ""))
    return text


def main(argv: List[str] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stem_files", nargs="+", type=Path)
    p.add_argument("--code", type=Path, required=True, help="code snapshot with dataloader/annotations")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    ann = args.code / "dataloader" / "annotations"
    oops = {e["video_id"]: e for e in json.loads((ann / "oops_pnr.json").read_text(encoding="utf-8"))}
    cc = {e["video_id"]: e for e in json.loads((ann / "captaincook_pnr.json").read_text(encoding="utf-8"))}
    stems = sorted({s for f in args.stem_files for s in f.read_text(encoding="utf-8").split()})
    out = {s: describe(s, oops, cc) for s in stems}
    empty = [s for s, t in out.items() if not t]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}: {len(out)} stems, {len(empty)} without a description"
          + (f" (e.g. {empty[:3]})" if empty else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
