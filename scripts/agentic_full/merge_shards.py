"""Merge the shard outputs of one frozen-agenda cell into one result file.

    python scripts/agentic_full/merge_shards.py --output OUT/cells/<cell>__<ds>.json \\
        OUT/shards/<cell>__<ds>__s*.json

Reports, fallbacks, skipped segments, anchor gaps and agenda rows are concatenated; candidate
counts are summed; the aggregate is recomputed over the merged reports with the runner's own
``aggregate`` (a mean of shard aggregates would weight shards, not candidates). Shards must share
one evaluator version and one effective config, otherwise the merge refuses.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

SUMMED = ("generated_discovered", "generated_paired", "generated_unpaired", "evaluated",
          "rejected_or_fallback", "skipped_segments", "anchor_gaps", "agendas_built",
          "agendas_loaded", "agendas_failed")


def merge(shards: List[Dict[str, Any]]) -> Dict[str, Any]:
    from evaluation.run_agentic_scoring import aggregate

    if not shards:
        raise SystemExit("no shard outputs to merge")
    versions = {s.get("evaluator_version") for s in shards}
    if len(versions) != 1:
        raise SystemExit(f"shards disagree on the evaluator version: {sorted(map(str, versions))}")
    configs = {json.dumps(s.get("effective_config"), sort_keys=True) for s in shards}
    if len(configs) != 1:
        raise SystemExit("shards disagree on the effective config")
    reports = [r for s in shards for r in s.get("reports", [])]
    fallbacks = [f for s in shards for f in s.get("fallbacks", [])]
    seen = set()
    for r in reports:
        key = (r.get("segment"), r.get("gen_video_id"), r.get("replicate"))
        if key in seen:
            raise SystemExit(f"candidate scored twice across shards: {key}")
        seen.add(key)
    counts: Dict[str, Any] = {}
    for s in shards:
        for k, v in (s.get("candidate_counts") or {}).items():
            if k in SUMMED and isinstance(v, (int, float)):
                counts[k] = counts.get(k, 0) + v
            else:
                counts.setdefault(k, v)            # originals: the same per shard (whole root)
    return {
        "evaluator_version": versions.pop(),
        "effective_config": shards[0].get("effective_config"),
        "candidate_counts": counts,
        "aggregate": aggregate(reports, fallbacks),
        "reports": reports,
        "fallbacks": fallbacks,
        "skipped": [x for s in shards for x in s.get("skipped", [])],
        "anchor_gaps": [x for s in shards for x in s.get("anchor_gaps", [])],
        "agendas": [x for s in shards for x in s.get("agendas", [])],
        "reliability": shards[0].get("reliability"),
        "runtime": {"merged_shards": len(shards),
                    "shards": [s.get("runtime") for s in shards],
                    "wall_s_sum": round(sum((s.get("runtime") or {}).get("wall_s") or 0 for s in shards), 1)},
    }


def main(argv: List[str] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("shards", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    shards = [json.loads(Path(f).read_text(encoding="utf-8")) for f in args.shards]
    out = merge(shards)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    c = out["candidate_counts"]
    print(f"merged {len(shards)} shards -> {args.output}: {c.get('evaluated', 0)} reports, "
          f"{len(out['fallbacks'])} fallbacks, {len(out['skipped'])} skipped segments")
    return 0


if __name__ == "__main__":
    sys.exit(main())
