"""
The r4.0 validation milestone (setup/AGENTIC_EVALUATION.md §5a.7).

§6.5 already specifies the right experiments; finishing them is worth more than another layer of
evaluator machinery.  This script is the harness for the part that does not need a GPU: it locks a
stratified benchmark sample, compares FOUR systems on identical data, and scores each of them
against independent labels.

    # 1. lock a sample, stratified and holdout-aware, excluding the development segments
    python scripts/agentic_validation_suite.py sample \\
        --timelines ~/OUTPUTS/.../timelines/oops.json --cache-root ~/OUTPUTS/.../VideoWorldOODCache/oops \\
        --output configs/evaluation/agentic_benchmark_sample_oops.json

    # 2. freeze the calibration bank over that sample (§5a.3)
    python scripts/agentic_validation_suite.py write-bank \\
        --sample configs/evaluation/agentic_benchmark_sample_oops.json \\
        --output configs/evaluation/agentic_calibration_bank.yaml

    # 3. compare the systems that were run on it
    python scripts/agentic_validation_suite.py compare \\
        --system full_axis_scorer=results/v4/full_axis.json \\
        --system fixed_check_pool=results/v4/pool.json \\
        --system agent_agenda=results/v4/agent.json \\
        --system agent_agenda_inquiry=results/v4/agent_pp.json \\
        --labels path/to/outcome_labels.json --output results/v4/comparison.json

The four systems (``benchmark.systems`` in ``agentic_v4.yaml``) are the comparison that decides
whether the agent layer earns its cost:

``full_axis_scorer``        the existing scorer: every axis, every frame (``evaluation/run_scoring.py``)
``fixed_check_pool``        a fixed, content-specific pool of checks — no planner
``agent_agenda``            the frozen agent-planned agenda (``run_agentic_scoring``)
``agent_agenda_inquiry``    the same, plus the ``++`` loop (``--inquiry``)

What is measured, per system and per construct, on the SAME rows:

* agreement with independent labels, separately per construct (a construct score is a claim about
  its own question, not about overall quality);
* **confidently wrong** decisions: a decided verdict (or a decided pairwise preference) that
  contradicts the label — the number a benchmark lives or dies by, and the one "fewer abstentions"
  hides;
* abstention and coverage: how much was refused, and how much evidence the rest rested on;
* planner-seed stability (Kendall tau over candidate rankings across seeds), when several seeds
  are supplied;
* cost: model calls and executions per candidate.

``inquiry`` mode scores the ``++`` loop by what it CHANGED — corrected, newly wrong, still
abstaining, and at what cost — because "fewer undecidables" is not a result.

Labels are independent data; this script never derives them from the evaluator's own output. A
labels file is:

    {"outcomes":  {"<segment>|<gen_video_id>": "same" | "different"},
     "pairwise":  [{"segment": s, "a": gid, "b": gid, "construct": c, "winner": "a"|"b"|"tie"}]}
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

logger = logging.getLogger("agentic_validation_suite")

SEM_SAME, SEM_DIFF, SEM_UNDEC = "same_event", "different_outcome", "undecidable"
LABEL_TO_VERDICT = {"same": SEM_SAME, "different": SEM_DIFF, "stalled": SEM_DIFF}


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------


def _load(path: Path) -> Dict[str, Any]:
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f) or {}


def _cluster(stem: str) -> str:
    return str(stem).split("_seg")[0]


def _key(segment: str, gen_video_id: str) -> str:
    return f"{segment}|{gen_video_id}"


def bootstrap_mean(by_source: Dict[str, List[float]], n_boot: int = 500, seed: int = 0) -> Dict[str, Any]:
    """Mean with a SOURCE-VIDEO-level bootstrap: segments of one video are not independent."""
    sources = [s for s, v in by_source.items() if v]
    flat = [x for s in sources for x in by_source[s]]
    if not flat:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0, "n_sources": 0}
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        pick = [rng.choice(sources) for _ in sources]
        vals = [x for s in pick for x in by_source[s]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return {"mean": sum(flat) / len(flat), "ci_low": means[int(0.025 * (n_boot - 1))],
            "ci_high": means[int(0.975 * (n_boot - 1))], "n": len(flat), "n_sources": len(sources)}


def kendall_tau(a: Sequence[str], b: Sequence[str]) -> Optional[float]:
    """Rank correlation of two orderings of the same items (None when under two items)."""
    common = [x for x in a if x in set(b)]
    if len(common) < 2:
        return None
    rank_b = {x: i for i, x in enumerate(b)}
    conc = disc = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            s = (rank_b[common[j]] - rank_b[common[i]])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    total = conc + disc
    return (conc - disc) / total if total else None


# --------------------------------------------------------------------------
# 1. the locked sample
# --------------------------------------------------------------------------


def _stratum(row: Dict[str, Any], axes: Sequence[str]) -> Tuple[str, ...]:
    out = []
    for axis in axes:
        if axis == "dataset":
            out.append(str(row.get("dataset") or str(row.get("stem", "")).split("_")[0]))
        elif axis == "future_duration":
            f = float(row.get("future_s") or 0.0)
            out.append("<1s" if f < 1 else "1-3s" if f < 3 else "3-8s" if f < 8 else ">=8s")
        elif axis == "crowding":
            n = int(row.get("n_tracks") or 0)
            out.append("sparse" if n <= 3 else "busy" if n <= 10 else "crowded")
        else:
            out.append(str(row.get(axis) or "unknown"))
    return tuple(out)


def _sample_rows(timelines: Dict[str, Any], cache_root: Optional[Path]) -> List[Dict[str, Any]]:
    from evaluation.scoring import cache_io

    rows: List[Dict[str, Any]] = []
    for stem, tl in (timelines.get("timelines") or timelines).items():
        if not isinstance(tl, dict):
            continue
        row = {"stem": stem, "future_s": tl.get("future_s"), "n_frames": tl.get("n_frames"),
               "trusted": tl.get("trusted"), "source_video": _cluster(stem),
               "dataset": str(stem).split("_")[0]}
        if cache_root is not None:
            d = None
            root = Path(cache_root)
            if root.is_dir():
                hits = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(stem))
                d = hits[0] if hits else None
            if d is not None:
                tracks = (cache_io.load_tool_data(d, "object_tracker").get("tracks") or {})
                row["n_tracks"] = len(tracks)
                labels = {str(t.get("label", "")) for t in tracks.values() if isinstance(t, dict)}
                row["event_type"] = "person" if any("person" in l or "man" in l or "woman" in l
                                                    for l in labels) else "object"
        rows.append(row)
    return rows


def cmd_sample(args: argparse.Namespace) -> int:
    from evaluation.agentic.manifests import load_manifests

    cfg = load_manifests().benchmark_cfg()
    axes = list(args.stratify_by or cfg.get("stratify_by") or ["dataset", "future_duration"])
    dev = set(args.development or cfg.get("development_segments") or [])
    min_future = float(args.min_future_s)
    rows = _sample_rows(_load(args.timelines), args.cache_root)
    eligible, excluded = [], []
    for r in rows:
        stem = r["stem"]
        if any(stem.startswith(d) for d in dev):
            excluded.append({**r, "why": "development_segment"})
        elif float(r.get("future_s") or 0.0) < min_future:
            excluded.append({**r, "why": "future_too_short"})
        elif args.require_trusted and not r.get("trusted"):
            excluded.append({**r, "why": "timeline_untrusted"})
        else:
            eligible.append(r)
    strata: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in eligible:
        strata["|".join(_stratum(r, axes))].append(r)
    rng = random.Random(args.seed)
    target = int(args.target or cfg.get("target_segments") or 0) or len(eligible)
    per = max(int(args.min_per_stratum or cfg.get("min_segments_per_stratum") or 1),
              target // max(1, len(strata)))
    picked: List[Dict[str, Any]] = []
    for key in sorted(strata):
        pool = sorted(strata[key], key=lambda r: r["stem"])
        rng.shuffle(pool)
        picked.extend(pool[:per])
    picked.sort(key=lambda r: r["stem"])
    payload = {"version": 1, "axes": axes, "min_future_s": min_future, "seed": args.seed,
               "development_segments": sorted(dev),
               "n_eligible": len(eligible), "n_excluded": len(excluded), "n_selected": len(picked),
               "strata": {k: len(v) for k, v in sorted(strata.items())},
               "holdouts": {"source_video": sorted({r["source_video"] for r in picked}),
                            "generator": list(cfg.get("holdouts") or [])},
               "segments": [r["stem"] for r in picked], "rows": picked,
               "excluded": excluded[:200]}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, default=str)
    logger.info("wrote %s", args.output)
    print(json.dumps({k: payload[k] for k in ("n_eligible", "n_excluded", "n_selected", "strata")},
                     indent=1, default=str))
    return 0


# --------------------------------------------------------------------------
# 2. the calibration bank (§5a.3)
# --------------------------------------------------------------------------


def cmd_write_bank(args: argparse.Namespace) -> int:
    import yaml

    stems: List[str] = []
    if args.sample:
        stems = list(_load(args.sample).get("segments") or [])
    elif args.cache_root:
        from evaluation.scoring import cache_io

        stems = sorted({cache_io.stem_of(v) for v in cache_io.discover_videos(Path(args.cache_root))})
    if not stems:
        logger.error("nothing to freeze: pass --sample or --cache-root")
        return 2
    existing = {}
    out = Path(args.output)
    if out.exists():
        with open(out, "r", encoding="utf-8") as f:
            existing = yaml.safe_load(f) or {}
    payload = {"version": int(existing.get("version", 1)) + (1 if existing.get("universe") else 0),
               "allow_derived": bool(existing.get("allow_derived", True)),
               "partners": dict(existing.get("partners") or {}),
               "universe": sorted(set(stems))}
    header = ("# Generated by scripts/agentic_validation_suite.py write-bank (§5a.3).\n"
              "# The universe is FROZEN with this version: changing it changes derived partners,\n"
              "# which is an evaluator version bump and a re-run.\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(header)
        yaml.safe_dump(payload, f, sort_keys=False, default_flow_style=False)
    logger.info("wrote %s (%d segments, version %s)", out, len(payload["universe"]), payload["version"])
    return 0


# --------------------------------------------------------------------------
# 3. the four-system comparison
# --------------------------------------------------------------------------


def _rows_of(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(result.get("reports") or [])


def _verdict(row: Dict[str, Any], variant: str = "") -> str:
    if variant:
        v = ((row.get("variants") or {}).get(variant) or {}).get("semantic") or {}
        if v.get("verdict"):
            return str(v["verdict"])
    return str((row.get("semantic") or {}).get("verdict") or SEM_UNDEC)


def _construct(row: Dict[str, Any], construct: str) -> Optional[Dict[str, Any]]:
    c = (row.get("constructs") or {}).get(construct)
    return c if isinstance(c, dict) else None


def score_system(name: str, result: Dict[str, Any], labels: Dict[str, Any], variant: str = "") -> Dict[str, Any]:
    """Everything one system's rows can say about themselves, against independent labels."""
    rows = _rows_of(result)
    outcomes = dict((labels.get("outcomes") or {}))
    by_source_correct: Dict[str, List[float]] = defaultdict(list)
    by_source_cov: Dict[str, List[float]] = defaultdict(list)
    decided = wrong = abstained = unlabelled = 0
    per_row: List[Dict[str, Any]] = []
    for r in rows:
        seg, gid = str(r.get("segment", "")), str(r.get("gen_video_id", ""))
        src = _cluster(seg)
        verdict = _verdict(r, variant)
        rf = _construct(r, "reference_fidelity") or {}
        cov = rf.get("coverage")
        if isinstance(cov, (int, float)):
            by_source_cov[src].append(float(cov))
        label = LABEL_TO_VERDICT.get(str(outcomes.get(_key(seg, gid), "")).lower())
        entry = {"segment": seg, "gen_video_id": gid, "verdict": verdict, "label": label,
                 "coverage": cov}
        if verdict == SEM_UNDEC:
            abstained += 1
            entry["outcome"] = "abstained"
        elif label is None:
            unlabelled += 1
            entry["outcome"] = "unlabelled"
        else:
            decided += 1
            ok = verdict == label
            wrong += 0 if ok else 1
            by_source_correct[src].append(1.0 if ok else 0.0)
            entry["outcome"] = "correct" if ok else "confidently_wrong"
        per_row.append(entry)
    budget = [(r.get("budget_used") or {}) for r in rows]
    cost = {k: (sum(float(b.get(k) or 0) for b in budget) / len(budget) if budget else None)
            for k in ("planner_calls", "verifier_calls", "executions")}
    return {"system": name, "variant": variant or None, "n_candidates": len(rows),
            "decided": decided, "confidently_wrong": wrong, "abstained": abstained,
            "unlabelled": unlabelled,
            "abstention_rate": (abstained / len(rows)) if rows else None,
            "accuracy_on_decided": bootstrap_mean(by_source_correct),
            "coverage_rf": bootstrap_mean(by_source_cov),
            "cost_per_candidate": cost, "rows": per_row}


def pairwise_agreement(result: Dict[str, Any], labels: Dict[str, Any], construct: str,
                       min_jnd: float = 0.01) -> Dict[str, Any]:
    """Per-construct agreement with human 2AFC preferences, with abstentions kept separate."""
    by_key: Dict[str, Dict[str, Any]] = {}
    for r in _rows_of(result):
        by_key[_key(str(r.get("segment", "")), str(r.get("gen_video_id", "")))] = r
    agree = disagree = abstain = missing = 0
    for item in (labels.get("pairwise") or []):
        if str(item.get("construct")) != construct:
            continue
        seg = str(item.get("segment", ""))
        ra, rb = by_key.get(_key(seg, str(item.get("a")))), by_key.get(_key(seg, str(item.get("b"))))
        ca, cb = (_construct(ra, construct) if ra else None), (_construct(rb, construct) if rb else None)
        if not ca or not cb or ca.get("lower") is None or cb.get("lower") is None:
            missing += 1
            continue
        la, ua = float(ca["lower"]), float(ca.get("upper", ca["lower"]))
        lb, ub = float(cb["lower"]), float(cb.get("upper", cb["lower"]))
        if la > ub + min_jnd:
            pick = "a"
        elif lb > ua + min_jnd:
            pick = "b"
        else:
            abstain += 1
            continue
        winner = str(item.get("winner"))
        if winner == "tie":
            disagree += 1                       # a human tie against a decided preference
        elif winner == pick:
            agree += 1
        else:
            disagree += 1
    total = agree + disagree
    return {"construct": construct, "agree": agree, "disagree": disagree, "abstain": abstain,
            "missing": missing, "agreement": (agree / total) if total else None,
            "decision_rate": (total / (total + abstain)) if (total + abstain) else None}


def seed_stability(results: Sequence[Dict[str, Any]], construct: str = "reference_fidelity") -> Dict[str, Any]:
    """Kendall tau of the candidate ranking across Planner seeds, per segment (§6.5)."""
    rankings: List[Dict[str, List[str]]] = []
    for res in results:
        per_seg: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
        for r in _rows_of(res):
            c = _construct(r, construct)
            if c and c.get("lower") is not None:
                per_seg[str(r.get("segment"))].append((float(c["lower"]), str(r.get("gen_video_id"))))
        rankings.append({seg: [g for _, g in sorted(v, reverse=True)] for seg, v in per_seg.items()})
    taus: List[float] = []
    for i in range(len(rankings)):
        for j in range(i + 1, len(rankings)):
            for seg in set(rankings[i]) & set(rankings[j]):
                t = kendall_tau(rankings[i][seg], rankings[j][seg])
                if t is not None:
                    taus.append(t)
    return {"construct": construct, "n_pairs": len(taus),
            "kendall_tau_mean": (sum(taus) / len(taus)) if taus else None,
            "kendall_tau_min": min(taus) if taus else None}


def inquiry_value(result: Dict[str, Any], labels: Dict[str, Any]) -> Dict[str, Any]:
    """What the ``++`` loop CHANGED, judged against labels (§5.8.6 / §5a.6)."""
    outcomes = dict((labels.get("outcomes") or {}))
    corrected = introduced = still_abstaining = unchanged = unlabelled = 0
    changed: List[Dict[str, Any]] = []
    calls = 0.0
    rows = _rows_of(result)
    for r in rows:
        seg, gid = str(r.get("segment", "")), str(r.get("gen_video_id", ""))
        base, pp = _verdict(r), _verdict(r, "pp")
        rec = r.get("inquiry") or {}
        calls += float(rec.get("verifier_calls") or 0)
        label = LABEL_TO_VERDICT.get(str(outcomes.get(_key(seg, gid), "")).lower())
        if pp == SEM_UNDEC:
            still_abstaining += 1
        if base == pp:
            unchanged += 1
            continue
        if label is None:
            unlabelled += 1
        elif pp == label and base != label:
            corrected += 1
        elif base == label and pp != label:
            introduced += 1
        changed.append({"segment": seg, "gen_video_id": gid, "base": base, "pp": pp,
                        "label": label, "source": rec.get("verdict_source"),
                        "promotions": rec.get("promotions"), "triggers": rec.get("triggered")})
    return {"n_candidates": len(rows), "changed": len(changed), "corrected": corrected,
            "newly_wrong": introduced, "unlabelled_changes": unlabelled, "unchanged": unchanged,
            "still_abstaining": still_abstaining,
            "verifier_calls_per_candidate": (calls / len(rows)) if rows else None,
            "detail": changed[:50],
            "verdict": ("net positive" if corrected > introduced else
                        "net negative" if introduced > corrected else
                        "no measured effect (changes without labels do not count)")}


def cmd_compare(args: argparse.Namespace) -> int:
    labels = _load(args.labels) if args.labels else {}
    if not labels:
        logger.warning("no labels: agreement and confidently-wrong counts cannot be computed")
    systems: Dict[str, Dict[str, Any]] = {}
    for spec in args.system:
        if "=" not in spec:
            logger.error("--system expects name=path, got %r", spec)
            return 2
        name, path = spec.split("=", 1)
        systems[name] = _load(Path(path))
    out: Dict[str, Any] = {"labels": str(args.labels) if args.labels else None,
                           "n_systems": len(systems), "systems": {}, "pairwise": {}, "notes": []}
    versions = {name: res.get("evaluator_version") for name, res in systems.items()}
    out["evaluator_versions"] = versions
    common = None
    for name, res in systems.items():
        keys = {_key(str(r.get("segment")), str(r.get("gen_video_id"))) for r in _rows_of(res)}
        common = keys if common is None else (common & keys)
    out["common_rows"] = len(common or [])
    if common is not None:
        for name, res in systems.items():
            res["reports"] = [r for r in _rows_of(res)
                              if _key(str(r.get("segment")), str(r.get("gen_video_id"))) in common]
    for name, res in systems.items():
        variant = "pp" if name.endswith("inquiry") else ""
        out["systems"][name] = score_system(name, res, labels, variant)
        out["pairwise"][name] = {c: pairwise_agreement(res, labels, c)
                                 for c in ("reference_fidelity", "physical_plausibility", "visual_quality")}
    if args.seeds:
        out["seed_stability"] = seed_stability([_load(Path(p)) for p in args.seeds])
    for name, res in systems.items():
        if any((r.get("variants") or {}).get("pp") for r in _rows_of(res)):
            out.setdefault("inquiry", {})[name] = inquiry_value(res, labels)
    if len(set(v for v in versions.values() if v)) > 1:
        out["notes"].append("systems ran under different evaluator versions: their NUMBERS are not "
                            "comparable; only their agreement with the labels is")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    logger.info("wrote %s", args.output)
    summary = {name: {k: s[k] for k in ("n_candidates", "decided", "confidently_wrong", "abstained")}
               for name, s in out["systems"].items()}
    print(json.dumps({"common_rows": out["common_rows"], "systems": summary,
                      "inquiry": out.get("inquiry", {})}, indent=1, default=str))
    return 0


def cmd_inquiry(args: argparse.Namespace) -> int:
    labels = _load(args.labels) if args.labels else {}
    payload = inquiry_value(_load(args.result), labels)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in payload.items() if k != "detail"}, indent=1, default=str))
    return 0


# --------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sample", help="lock a stratified benchmark sample (§5a.7)")
    s.add_argument("--timelines", type=Path, required=True)
    s.add_argument("--cache-root", type=Path, default=None)
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--min-future-s", type=float, default=1.0)
    s.add_argument("--target", type=int, default=None)
    s.add_argument("--min-per-stratum", type=int, default=None)
    s.add_argument("--stratify-by", nargs="*", default=None)
    s.add_argument("--development", nargs="*", default=None)
    s.add_argument("--require-trusted", action="store_true")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_sample)

    b = sub.add_parser("write-bank", help="freeze the calibration bank universe (§5a.3)")
    b.add_argument("--sample", type=Path, default=None)
    b.add_argument("--cache-root", type=Path, default=None)
    b.add_argument("--output", type=Path, default=Path("configs/evaluation/agentic_calibration_bank.yaml"))
    b.set_defaults(func=cmd_write_bank)

    c = sub.add_parser("compare", help="compare the four systems on identical rows (§5a.7)")
    c.add_argument("--system", action="append", required=True, metavar="name=path")
    c.add_argument("--labels", type=Path, default=None)
    c.add_argument("--seeds", nargs="*", default=None, help="several runs of one system, different Planner seeds")
    c.add_argument("--output", type=Path, required=True)
    c.set_defaults(func=cmd_compare)

    i = sub.add_parser("inquiry", help="score the ++ loop by what it changed (§5a.6)")
    i.add_argument("--result", type=Path, required=True)
    i.add_argument("--labels", type=Path, default=None)
    i.add_argument("--output", type=Path, default=None)
    i.set_defaults(func=cmd_inquiry)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
