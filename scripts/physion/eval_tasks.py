#!/usr/bin/env python
"""Test-set metrics for the Qwen3-VL-8B Physion runs (captioning + anomaly detection).

One function, :func:`score`, used by the standalone evaluation, by the in-training evaluation
and by the tests, so the curve logged during training and the number reported at the end are
the same computation.

    verdict      detection_acc, balanced_acc (clean vs anomalous), anomalous_f1,
                 category_acc (on glitched clips), severity_mae
    salient_one  time_hit (predicted witness within tau of ANY timed gold event),
                 time_cat_hit (same, AND the category matches that event), clip_cat_acc
    contrast     pair_acc (named the glitched clip of a same-scene pair)
    caption      rougeL_f, token_f1 against the Physion caption, len_ratio

Every task also reports ``invalid`` — the fraction of answers the contract parser rejects.  An
invalid answer counts as WRONG in every accuracy above, never as missing: a model that stops
answering must not look more accurate.

Localisation uses the witness only.  The gold entity is a normaliser guess (§2.2), so an
entity gate would measure the normaliser; category-level agreement is reported separately.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.physics import matching as M  # noqa: E402
from training.physics.contracts import load_contract, parse, schema_spec  # noqa: E402
from training.physics.rows import Row, iter_jsonl, read_rows  # noqa: E402

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> List[str]:
    return _WORD.findall((text or "").lower())


def rouge_l(pred: str, ref: str) -> float:
    a, b = _tokens(pred), _tokens(ref)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b):
            cur[j + 1] = prev[j] + 1 if x == y else max(prev[j + 1], cur[j])
        prev = cur
    lcs = prev[-1]
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r) if (p + r) else 0.0


def token_f1(pred: str, ref: str) -> float:
    from collections import Counter
    a, b = Counter(_tokens(pred)), Counter(_tokens(ref))
    common = sum((a & b).values())
    if not common:
        return 0.0
    p, r = common / sum(a.values()), common / sum(b.values())
    return 2 * p * r / (p + r)


_T_ALIASES = ("witness_t", "witness", "time", "timestamp", "t_s", "time_s")


def lenient_text(text: str, schema_id: Optional[str] = None) -> str:
    """Map the common off-contract spellings onto the contract, for the LENIENT score only:
    ``witness_t`` / ``witness`` / ``time`` -> ``t``, a string ``entity`` -> ``{"class": ...}``,
    and drop keys the schema does not know.  It separates "wrote the answer in the wrong format"
    from "got the answer wrong"; the STRICT score stays the reported one."""
    from training.physics.contracts import EVENT_KEYS, extract_json    # noqa: PLC0415
    obj, err = extract_json(text or "")
    if err or not isinstance(obj, dict):
        return text

    def fix_event(e: Any) -> Any:
        if not isinstance(e, dict):
            return e
        e = dict(e)
        if "t" not in e:
            for k in _T_ALIASES:
                if isinstance(e.get(k), (int, float)):
                    e["t"] = e[k]
                    break
        if isinstance(e.get("entity"), str):
            e["entity"] = {"class": e["entity"].split()[-1] if e["entity"].split() else "object",
                           "instance": e["entity"]}
        if "t" not in e and isinstance(e.get("span"), list) and e["span"]:
            e["t"] = e["span"][0]
        # The test never scores the explanation; a malformed one must not hide a correct
        # detection in the lenient view.
        return {k: v for k, v in e.items() if k in EVENT_KEYS and k != "explanation"}

    if isinstance(obj.get("anomalies"), list):
        obj["anomalies"] = [fix_event(e) for e in obj["anomalies"]]
    if isinstance(obj.get("event"), dict):
        obj["event"] = fix_event(obj["event"])
    if schema_id:
        keep = set(schema_spec(schema_id, load_contract()).get("supervised") or [])
        obj = {k: v for k, v in obj.items() if k in keep}
    return json.dumps(obj)


def _parse(row: Row, text: str, contract: Dict[str, Any], lenient: bool = False):
    if lenient:
        text = lenient_text(text, row.schema_id)
    spec = schema_spec(row.schema_id, contract)
    # At test time an explanation is welcome but never required: the question is detection.
    return parse(text or "", schema_id=row.schema_id, duration_s=row.duration_s,
                 contract=contract, explanation=(False if spec.get("explanation") else None))


def _mean(xs: Sequence[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def score(rows: Sequence[Row], preds: Dict[str, str],
          contract: Optional[Dict[str, Any]] = None, *, _lenient: bool = False,
          ) -> Dict[str, Any]:
    """``preds``: row_id -> raw model output.  Returns overall and per-cell metrics under the
    STRICT contract, plus ``headline_lenient`` (the same metrics after :func:`lenient_text`)."""
    c = contract or load_contract()
    tau = float((c.get("matching") or {}).get("tau_s") or 0.5)
    acc: Dict[str, Dict[str, Dict[str, List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list)))

    for row in rows:
        if row.row_id not in preds:
            continue
        p = _parse(row, preds[row.row_id], c, lenient=_lenient)
        for cell in ("all", row.cell or "?"):
            bucket = acc[cell][row.schema_id]
            bucket["invalid"].append(0.0 if p.valid else 1.0)

            if row.schema_id == "verdict":
                gold_anom = int(row.clip_severity or 0) > 0
                pred_sev = int(p.payload.get("severity", 0)) if p.valid else None
                if p.valid:
                    pred_anom = (bool(p.payload["anomalous"]) if "anomalous" in p.payload
                                 else (pred_sev or 0) > 0)
                else:
                    pred_anom = not gold_anom                                    # wrong
                ok = float(pred_anom == gold_anom)
                bucket["detection_acc"].append(ok)
                bucket["acc_anomalous" if gold_anom else "acc_clean"].append(ok)
                bucket["tp"].append(float(pred_anom and gold_anom))
                bucket["fp"].append(float(pred_anom and not gold_anom))
                bucket["fn"].append(float((not pred_anom) and gold_anom))
                if gold_anom:
                    dom = p.payload.get("dominant_category") if p.valid else None
                    bucket["category_acc"].append(float(dom == row.dominant_category))
                    if p.valid:
                        bucket["severity_mae"].append(abs(pred_sev - int(row.clip_severity)))

            elif row.schema_id == "salient_one":
                timed = [g for g in row.events if g.t is not None and not g.whole_clip]
                hit = hit_cat = 0.0
                cat_ok = 0.0
                if p.valid and p.events:
                    e = p.events[0]
                    near = [g for g in timed if M.gold_distance(e.t, g, row.duration_s) <= tau]
                    hit = float(bool(near))
                    hit_cat = float(any(g.category == e.category for g in near))
                    cat_ok = float(e.category == row.dominant_category)
                bucket["time_hit"].append(hit)
                bucket["time_cat_hit"].append(hit_cat)
                bucket["clip_cat_acc"].append(cat_ok)

            elif row.schema_id == "contrast":
                said = p.payload.get("implausible") if p.valid else None
                bucket["pair_acc"].append(float(said == row.implausible))

            elif row.schema_id == "caption":
                text = p.payload.get("caption", "") if p.valid else ""
                bucket["rougeL_f"].append(rouge_l(text, row.caption or ""))
                bucket["token_f1"].append(token_f1(text, row.caption or ""))
                if text:
                    bucket["len_ratio"].append(len(_tokens(text)) /
                                               max(1, len(_tokens(row.caption or ""))))

    out: Dict[str, Any] = {}
    for cell, tasks in acc.items():
        out[cell] = {}
        for task, m in tasks.items():
            res: Dict[str, Any] = {"n": len(m["invalid"]), "invalid": _mean(m["invalid"])}
            if task == "verdict":
                tp, fp, fn = sum(m["tp"]), sum(m["fp"]), sum(m["fn"])
                prec = tp / (tp + fp) if tp + fp else 0.0
                rec = tp / (tp + fn) if tp + fn else 0.0
                res.update(detection_acc=_mean(m["detection_acc"]),
                           acc_clean=_mean(m["acc_clean"]),
                           acc_anomalous=_mean(m["acc_anomalous"]),
                           balanced_acc=_mean([x for x in (_mean(m["acc_clean"]),
                                                           _mean(m["acc_anomalous"]))
                                               if x is not None]),
                           anomalous_f1=round(2 * prec * rec / (prec + rec), 4)
                           if prec + rec else 0.0,
                           category_acc=_mean(m["category_acc"]),
                           severity_mae=_mean(m["severity_mae"]))
            else:
                for k, v in m.items():
                    if k != "invalid":
                        res[k] = _mean(v)
            out[cell][task] = res
    out["headline"] = headline(out.get("all", {}))
    if not _lenient:
        len_res = score(rows, preds, c, _lenient=True)
        out["headline_lenient"] = len_res["headline"]
        out["invalid_lenient"] = {t: v.get("invalid") for t, v in len_res.get("all", {}).items()}
    return out


def headline(all_tasks: Dict[str, Any]) -> Dict[str, Any]:
    """The five numbers a curve is drawn from."""
    g = lambda t, k: (all_tasks.get(t) or {}).get(k)          # noqa: E731
    return {"detect_balanced_acc": g("verdict", "balanced_acc"),
            "category_acc": g("verdict", "category_acc"),
            "localise_time_hit": g("salient_one", "time_hit"),
            "contrast_pair_acc": g("contrast", "pair_acc"),
            "caption_rougeL": g("caption", "rougeL_f")}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--predictions", required=True, help="{row_id, output} jsonl")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rows = read_rows(Path(args.rows))
    preds = {r["row_id"]: r.get("output", "") for r in iter_jsonl(Path(args.predictions))}
    res = score(rows, preds)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
