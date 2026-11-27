"""Compare a validation run of the new server/sharded path with run17 (r4.1, HF, sequential).

    python scripts/agentic_full/compare_r17.py --new $RUN/out --old ~/tmp/agentic5/out17

Per candidate: base and ++ verdicts, RF / PP lower bounds, the VQ interval and the number of
observed checks, old vs new, plus eligibility (skipped segments) and timings. Sampling is unseeded
on both paths, so borderline Verifier readings can differ; the check scores themselves are code and
should agree to rounding.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def lower(rep: Dict[str, Any], construct: str) -> Optional[float]:
    c = (rep.get("constructs") or {}).get(construct) or {}
    iv = c.get("interval")
    return round(iv[0], 3) if iv else None


def interval(rep: Dict[str, Any], construct: str) -> Optional[Tuple[float, float]]:
    c = (rep.get("constructs") or {}).get(construct) or {}
    iv = c.get("interval")
    return (round(iv[0], 2), round(iv[1], 2)) if iv else None


def n_observed(rep: Dict[str, Any]) -> int:
    return sum(1 for ch in rep.get("checks") or [] if ((ch.get("result") or {}).get("status")) == "observed")


def load(d: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for f in sorted(d.glob("*.json")):
        if f.name.startswith("agenda_"):
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        for r in data.get("reports", []):
            out[(r["segment"], r["cell"])] = r
        for s in data.get("skipped", []):
            out[(s["segment"], f.stem + "#skipped")] = {"skipped": s.get("reason")}
    return out


def main(argv: List[str] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    args = p.parse_args(argv)
    new, old = load(args.new), load(args.old)
    keys = sorted(k for k in set(new) | set(old) if not k[1].endswith("#skipped"))
    rows, n_same_v, n_same_vpp, d_rf, d_pp = [], 0, 0, [], []
    for k in keys:
        a, b = old.get(k), new.get(k)
        if a is None or b is None:
            rows.append(f"{k[0][:30]:30s} {k[1]:20s} {'only in ' + ('new' if a is None else 'old')}")
            continue
        va, vb = a["semantic"]["verdict"], b["semantic"]["verdict"]
        pa, pb = (a.get("inquiry") or {}).get("verdict_pp"), (b.get("inquiry") or {}).get("verdict_pp")
        n_same_v += va == vb
        n_same_vpp += pa == pb
        ra, rb = lower(a, "reference_fidelity"), lower(b, "reference_fidelity")
        qa, qb = lower(a, "physical_plausibility"), lower(b, "physical_plausibility")
        if ra is not None and rb is not None:
            d_rf.append(abs(ra - rb))
        if qa is not None and qb is not None:
            d_pp.append(abs(qa - qb))
        rows.append(f"{k[0][:30]:30s} {k[1]:20s} {va:>11s}->{vb:<11s} ++ {str(pa):>11s}->{str(pb):<11s} "
                    f"RF {ra}->{rb}  PP {qa}->{qb}  VQ {interval(a, 'visual_quality')}->{interval(b, 'visual_quality')}  "
                    f"obs {n_observed(a)}->{n_observed(b)}  {b.get('wall_s', '?')}s "
                    f"calls {(b.get('budget_candidate') or {}).get('verifier_calls', '?')}")
    print("\n".join(rows))
    sk_old = sorted({k[0] for k in old if k[1].endswith("#skipped")})
    sk_new = sorted({k[0] for k in new if k[1].endswith("#skipped")})
    both = [k for k in keys if k in new and k in old]
    print(f"\ncandidates: old {sum(1 for k in old if not k[1].endswith('#skipped'))}, "
          f"new {sum(1 for k in new if not k[1].endswith('#skipped'))}, compared {len(both)}")
    print(f"skipped segments: old {sk_old} | new {sk_new} -> {'SAME' if sk_old == sk_new else 'DIFFERENT'}")
    print(f"base verdict agrees on {n_same_v}/{len(both)}, ++ verdict on {n_same_vpp}/{len(both)}")
    if d_rf:
        print(f"|RF lower diff|: max {max(d_rf):.3f}, mean {sum(d_rf) / len(d_rf):.3f}")
    if d_pp:
        print(f"|PP lower diff|: max {max(d_pp):.3f}, mean {sum(d_pp) / len(d_pp):.3f}")
    walls = [new[k].get("wall_s") for k in both if new[k].get("wall_s") is not None]
    if walls:
        print(f"new per-candidate wall: mean {sum(walls) / len(walls):.0f}s, max {max(walls):.0f}s "
              f"(processes ran concurrently; run17 averaged ~445 s per candidate, sequential)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
