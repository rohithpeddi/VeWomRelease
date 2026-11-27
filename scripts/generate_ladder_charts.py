#!/usr/bin/env python3
"""Generate the 4 evaluation-ladder charts for the two alternative-metric cases.

Case 1 — Transition channel (edge_deltas): scene-graph column = segment-level
         Transition-Anticipation F1@K (from evaluate_segment_rk.py results).
Case 2 — Gate-free recall: interaction & scene-graph columns = the official
         per-frame recall metrics scored with --gate 0.

Each case produces two charts (Overall WITH event / WITHOUT event), matching
the layout of the existing ladder dashboards: 8 MLLM rows x oops/captaincook,
six method columns interleaved (ZS·ReZS·Casc·ReCasc·Agent·ReAgt), Show toggle
(all / originals / Re-runs), dataset filter, heat cells, per-row best boxed.

Inputs::

    --scores-root   official v2.2 Scores root  (<root>/direct/<src>/summary.csv)
                    -> Case-1 Event + Interaction-F1 + coverage columns
    --delta-json    evaluate_segment_rk.py results.json (delta channel)
    --delta-k       K budget column to chart (default 5)
    --nogate-root   Scores root produced with --gate 0
                    -> Case-2 Event + recall columns + coverage
    --out-dir       output directory for the 4 HTML files

Metric definitions and the study behind them: setup/RESTAR_LADDER_METRICS.md.
CSV columns are un-penalized back to mean-over-produced (x n_universe/n_valid)
so partially-processed Re* methods compare on quality; coverage is shown in
its own column.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

METHOD_ORDER = ["zero_shot", "ReZeroShot", "cascaded", "ReCascaded",
                "agent", "ReAgent"]
MLABEL = {"zero_shot": "ZS", "ReZeroShot": "ReZS", "cascaded": "Casc",
          "ReCascaded": "ReCasc", "agent": "Agent", "ReAgent": "ReAgt"}
SRCS = ["qwen3vl", "gemini31pro"]
DATASETS = ["oops", "captaincook"]


def fnum(r, k):
    try:
        return float(r.get(k))
    except (TypeError, ValueError):
        return None


def load_summary(root: Path, src: str):
    """{(method, model, dataset): row} from <root>/direct/<src>/summary.csv."""
    p = root / "direct" / src / "summary.csv"
    out = {}
    if not p.is_file():
        return out
    for r in csv.DictReader(open(p, encoding="utf-8")):
        out[(r["method"], r["model"], r["dataset"])] = r
    return out


def prod(r, col):
    """Un-penalize a summary column back to mean-over-produced."""
    raw, nv, nu = fnum(r, col), fnum(r, col + "_n"), fnum(r, "n_universe")
    if raw is None:
        return None
    return (raw * nu / nv) if (nv and nu and nv > 0) else raw


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def build_case1(scores, delta, delta_k):
    """rows[src] for Case 1: event / intr F1 (official) / delta F1@K / cov."""
    out = {}
    for src in SRCS:
        summ = scores[src]
        rows = {}
        for (m, mo, ds), r in summ.items():
            if m not in METHOD_ORDER or ds not in DATASETS:
                continue
            entry = ((delta.get("results", {}).get(src, {}) or {})
                     .get(mo, {}).get(ds, {}).get(m) or {})
            dv = (entry.get("delta") or {}).get(str(delta_k))
            rows.setdefault((mo, ds), {})[m] = {
                "event": prod(r, "event_similarity"),
                "intr": prod(r, "interaction_f1"),
                "sg": dv["f1"] if dv else (0.0 if entry else None),
                "cov": fnum(r, "completion"),
            }
        out[src] = rows
    return out


def build_case2(nogate):
    """rows[src] for Case 2: event / intr recall / SG recall (gate 0) / cov."""
    out = {}
    for src in SRCS:
        rows = {}
        for (m, mo, ds), r in nogate[src].items():
            if m not in METHOD_ORDER or ds not in DATASETS:
                continue
            rows.setdefault((mo, ds), {})[m] = {
                "event": prod(r, "event_similarity"),
                "intr": prod(r, "interaction_recall"),
                "sg": mean([prod(r, "scenegraph_node_recall"),
                            prod(r, "scenegraph_triplet_recall")]),
                "cov": fnum(r, "completion"),
            }
        out[src] = rows
    return out


def build_final(nogate, delta, delta_k):
    """rows[src] for the FINAL view: gate-free recall + Transition ΔF1@K."""
    out = build_case2(nogate)
    for src in SRCS:
        for (mo, ds), meth in out[src].items():
            for m, v in meth.items():
                entry = ((delta.get("results", {}).get(src, {}) or {})
                         .get(mo, {}).get(ds, {}).get(m) or {})
                dv = (entry.get("delta") or {}).get(str(delta_k))
                v["trans"] = dv["f1"] if dv else (0.0 if entry else None)
    return out


#: Models excluded from every chart/analysis.
EXCLUDE_MODELS = {"keyevl"}


def serialize(case_rows, mode, ov_keys):
    """Payload with RAW per-cell metric values + the mode's Overall-keys.

    The client computes both the ``quality`` (produced-mean) and
    ``coverage-penalized`` (metric x coverage) views on the fly and recomputes
    Overall from ``ov_keys[mode]`` — so a single payload drives the
    Normalization toggle.  Model order is by agent's WITH-event quality
    overall.  keyevl is excluded everywhere.
    """
    ovk = ov_keys[mode]
    agg, cnt = {}, {}
    for src in SRCS:
        for (mo, ds), meth in case_rows[src].items():
            if mo in EXCLUDE_MODELS:
                continue
            ref = meth.get("agent") or next(iter(meth.values()), None)
            if ref:
                ov = mean([ref.get(k) for k in ov_keys["with"]])
                if ov is not None:
                    agg[mo] = agg.get(mo, 0) + ov
                    cnt[mo] = cnt.get(mo, 0) + 1
    order = sorted(agg, key=lambda k: -agg[k] / cnt[k]) or sorted(
        {mo for src in SRCS for (mo, _d) in case_rows[src]
         if mo not in EXCLUDE_MODELS})

    methods = [m for m in METHOD_ORDER
               if any(m in v for src in SRCS for v in case_rows[src].values())]
    ser = {}
    for src in SRCS:
        lst = []
        for mo in order:
            if mo in EXCLUDE_MODELS:
                continue
            for ds in DATASETS:
                meth = case_rows[src].get((mo, ds))
                if not meth:
                    continue
                row = {"model": mo, "dataset": ds,
                       "m": {m: meth.get(m) for m in methods}}
                lst.append(row)
        ser[src] = lst
    return json.dumps({"data": ser, "methods": methods, "mlabel": MLABEL,
                       "srcs": SRCS, "ovKeys": ovk},
                      separators=(",", ":"))


HTML = r"""<title>__TITLE__</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--ink:#191c22;--muted:#5c6470;--faint:#8b93a1;--line:#e4e7ec;--line2:#eef0f4;
 --accent:__ACCENT__;--accent-soft:__ACCENTSOFT__;--lo:#cf7f6d;--mid:#e4dccb;--hi:#3f9a72;
 --shadow:0 1px 2px rgba(20,24,40,.05),0 8px 24px rgba(20,24,40,.05);
 --mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;--sans:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--panel:#161a20;--ink:#e7eaef;--muted:#9aa3b1;--faint:#6b7280;
 --line:#252b34;--line2:#1d222a;--accent:__ACCENTD__;--accent-soft:#1c2030;--shadow:0 1px 2px rgba(0,0,0,.3),0 10px 30px rgba(0,0,0,.35);}}
:root[data-theme="dark"]{--bg:#0f1115;--panel:#161a20;--ink:#e7eaef;--muted:#9aa3b1;--faint:#6b7280;--line:#252b34;
 --line2:#1d222a;--accent:__ACCENTD__;--accent-soft:#1c2030;--shadow:0 1px 2px rgba(0,0,0,.3),0 10px 30px rgba(0,0,0,.35);}
:root[data-theme="light"]{--bg:#f6f7f9;--panel:#fff;--ink:#191c22;--muted:#5c6470;--faint:#8b93a1;--line:#e4e7ec;
 --line2:#eef0f4;--accent:__ACCENT__;--accent-soft:__ACCENTSOFT__;--shadow:0 1px 2px rgba(20,24,40,.05),0 8px 24px rgba(20,24,40,.05);}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);line-height:1.5}
.wrap{max-width:1240px;margin:0 auto;padding:40px 24px 80px}
header.top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:16px;border-bottom:1px solid var(--line);padding-bottom:20px}
.eyebrow{font-family:var(--mono);font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--accent);font-weight:600;margin:0 0 8px}
h1{font-size:27px;line-height:1.12;margin:0;font-weight:680;letter-spacing:-.02em;max-width:24ch}
.meta{font-family:var(--mono);font-size:12px;color:var(--muted);text-align:right;line-height:1.7}.meta b{color:var(--ink)}
.pill{display:inline-block;font-family:var(--mono);font-size:11px;font-weight:600;color:var(--accent);background:var(--accent-soft);border:1px solid color-mix(in srgb,var(--accent) 30%,transparent);border-radius:999px;padding:3px 11px;margin-top:8px}
.note{color:var(--muted);font-size:13.5px;max-width:88ch;margin:14px 0 2px}.note b{color:var(--ink)}
.controls{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:14px;flex-wrap:wrap;background:color-mix(in srgb,var(--bg) 88%,transparent);backdrop-filter:blur(8px);padding:12px 0;margin:14px 0 2px;border-bottom:1px solid var(--line)}
.controls .lbl{font-family:var(--mono);font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted)}
.seg{display:inline-flex;background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:3px;gap:2px}
.seg button{font:inherit;font-size:13px;border:0;background:transparent;color:var(--muted);padding:5px 13px;border-radius:6px;cursor:pointer;font-family:var(--mono)}
.seg button[aria-pressed="true"]{background:var(--accent);color:#fff;font-weight:600}.seg button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.legend{margin-left:auto;display:flex;align-items:center;gap:8px;font-family:var(--mono);font-size:11px;color:var(--muted)}
.ramp{width:110px;height:9px;border-radius:5px;background:linear-gradient(90deg,var(--lo),var(--mid),var(--hi));border:1px solid var(--line)}
section.block{margin-top:30px}
.block>h2{font-size:19px;font-weight:660;margin:0 0 4px}
figure.tbl{margin:16px 0 0;background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow);overflow:hidden}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
thead tr.grp th{font-family:var(--mono);font-size:10px;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);font-weight:600;padding:8px 6px 3px;text-align:center}
thead tr.grp th.g{border-left:2px solid var(--line)}thead tr.grp th.ovg{color:var(--accent)}
thead tr.sub th{position:sticky;top:0;background:var(--panel);text-align:right;font-weight:600;color:var(--faint);font-family:var(--mono);font-size:10px;padding:2px 6px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
thead tr.sub th.lft{text-align:left}thead tr.sub th.g{border-left:2px solid var(--line)}
tbody td{padding:6px 6px;text-align:right;border-bottom:1px solid var(--line2);white-space:nowrap}
tbody td.mdl{text-align:left;font-weight:600;position:sticky;left:0;background:var(--panel);z-index:1;padding-right:10px}
tbody td.ds{text-align:left;font-family:var(--mono);font-size:10.5px;color:var(--faint)}
td.heat{border-radius:4px;color:var(--cell-ink,inherit)}td.g{border-left:2px solid var(--line)}
td.best{font-weight:750;box-shadow:inset 0 0 0 1.5px color-mix(in srgb,var(--accent) 60%,transparent)}
.foot{margin-top:38px;border-top:1px solid var(--line);padding-top:18px;color:var(--muted);font-size:12.5px}
.foot ul{margin:8px 0 0;padding-left:18px}.foot li{margin:4px 0}.hidden{display:none}
</style>
<div class="wrap">
  <header class="top">
    <div><p class="eyebrow">Video-World-OOD · Textual Anticipation · __CASEEYEBROW__</p>
      <h1>__H1__</h1><div class="pill">__PILL__</div></div>
    <div class="meta">embedding <b>Qwen3-Embedding-4B</b><br>__METAMID__<br>7 MLLMs · oops + captaincook</div>
  </header>
  <p class="note">__NOTE__</p>
  <div class="controls">
    <span class="lbl">Show</span>
    <div class="seg show" role="group" aria-label="Method filter">
      <button data-show="all" aria-pressed="true">all</button><button data-show="orig" aria-pressed="false">originals</button><button data-show="rerun" aria-pressed="false">Re-runs</button>
    </div>
    <span class="lbl">Dataset</span>
    <div class="seg ds" role="group" aria-label="Dataset filter">
      <button data-ds="both" aria-pressed="true">both</button><button data-ds="oops" aria-pressed="false">oops</button><button data-ds="captaincook" aria-pressed="false">captaincook</button>
    </div>
    <span class="lbl">Normalize</span>
    <div class="seg norm" role="group" aria-label="Normalization">
      <button data-norm="quality" aria-pressed="true">quality</button><button data-norm="pen" aria-pressed="false">coverage-penalized</button>
    </div>
    <div class="legend"><span>low</span><span class="ramp" aria-hidden="true"></span><span>high</span><span style="margin-left:6px">· <b style="color:var(--accent)">▢</b> best</span></div>
  </div>
  <div id="report"></div>
  <div class="foot"><b>Notes.</b><ul>__FOOT__</ul></div>
</div>
<script id="payload" type="application/json">__DATA__</script>
<script>
const P=JSON.parse(document.getElementById('payload').textContent);const ALL_M=P.methods,ML=P.mlabel;
const ORIG=["zero_shot","cascaded","agent"],RERUN=["ReZeroShot","ReCascaded","ReAgent"];
const SUBSETS={all:ALL_M,orig:ALL_M.filter(m=>ORIG.includes(m)),rerun:ALL_M.filter(m=>RERUN.includes(m))};
let M=SUBSETS.all,activeDs='both',activeNorm='quality';
const GROUPS=__GROUPS__;const OVKEYS=P.ovKeys;
// metric columns that get scaled by coverage under coverage-penalized (all but cov/ov)
const PENKEYS=GROUPS.map(g=>g[0]).filter(k=>k!=='cov'&&k!=='ov');
const fmt=v=>(v==null?'—':v.toFixed(3).replace(/^0/,'.').replace(/^-0/,'-.'));
function css(v){return getComputedStyle(document.documentElement).getPropertyValue(v).trim();}
function h2r(h){h=h.replace('#','');return[parseInt(h.slice(0,2),16),parseInt(h.slice(2,4),16),parseInt(h.slice(4,6),16)];}
function mix(a,b,t){return a.map((x,i)=>Math.round(x+(b[i]-x)*t));}
function heat(v){const lo=h2r(css('--lo')),mid=h2r(css('--mid')),hi=h2r(css('--hi'));let t=Math.max(0,Math.min(1,(v-0.30)/0.60));
 const rgb=t<0.5?mix(lo,mid,t/0.5):mix(mid,hi,(t-0.5)/0.5);const lum=(0.2126*rgb[0]+0.7152*rgb[1]+0.0722*rgb[2])/255;
 return{bg:`rgb(${rgb.join(',')})`,ink:lum<0.55?'#fff':'#1a1c22'};}
// raw metric with coverage penalty applied (penalized = value x coverage; missing coverage -> 0)
function metricVal(cell,key){if(cell==null)return null;let v=cell[key];if(v==null)return null;
 if(activeNorm==='pen'&&PENKEYS.includes(key)){const c=cell.cov;return c==null?0:v*c;}return v;}
// displayed value for any group key: cov is always raw coverage; ov = mean of OVKEYS' penalized values
function dispVal(cell,key){if(cell==null)return null;if(key==='cov')return cell.cov;
 if(key==='ov'){const vs=OVKEYS.map(k=>metricVal(cell,k)).filter(x=>x!=null);return vs.length?vs.reduce((a,b)=>a+b,0)/vs.length:null;}
 return metricVal(cell,key);}
function tbl(src){
 const rows=P.data[src];if(!rows||!rows.length)return '';
 let grp='<tr class="grp"><th></th><th></th>';GROUPS.forEach(g=>{grp+=`<th class="g${g[0]==='ov'?' ovg':''}" colspan="${M.length}">${g[1]}</th>`;});grp+='</tr>';
 let sub='<tr class="sub"><th class="lft">Model</th><th class="lft">set</th>';GROUPS.forEach(g=>M.forEach((m,mi)=>{sub+=`<th class="${mi===0?'g':''}">${ML[m]}</th>`;}));sub+='</tr>';
 let body='';
 rows.forEach(r=>{let tds=`<td class="mdl">${r.model}</td><td class="ds">${r.dataset==='captaincook'?'cc':'oops'}</td>`;
  GROUPS.forEach(g=>{let mx=-1,best=null;M.forEach(m=>{const v=dispVal(r.m[m],g[0]);if(v!=null&&v>mx){mx=v;best=m;}});
   M.forEach((m,mi)=>{const v=dispVal(r.m[m],g[0]);const h=v==null?null:heat(v);const cls='heat'+(mi===0?' g':'')+(m===best&&v!=null?' best':'');
    const st=h?`style="background:${h.bg};--cell-ink:${h.ink}"`:'';tds+=`<td class="${cls}" ${st}>${fmt(v)}</td>`;});});
  body+=`<tr class="d-${r.dataset}" data-ds="${r.dataset}">${tds}</tr>`;});
 return `<section class="block"><h2>GT: ${src}</h2><figure class="tbl"><div class="scroll"><table><thead>${grp}${sub}</thead><tbody>${body}</tbody></table></div></figure></section>`;}
function applyDs(){document.querySelectorAll('#report tbody tr').forEach(tr=>tr.classList.toggle('hidden',activeDs!=='both'&&tr.dataset.ds!==activeDs));}
function render(){let html='';P.srcs.forEach(src=>{html+=tbl(src);});document.getElementById('report').innerHTML=html;applyDs();}
function seg(sel,fn){document.querySelectorAll(sel+' button').forEach(b=>b.addEventListener('click',()=>{
 document.querySelectorAll(sel+' button').forEach(x=>x.setAttribute('aria-pressed',x===b?'true':'false'));fn(b);}));}
seg('.seg.ds',b=>{activeDs=b.dataset.ds;applyDs();});
seg('.seg.show',b=>{M=SUBSETS[b.dataset.show];render();});
seg('.seg.norm',b=>{activeNorm=b.dataset.norm;render();});
render();
</script>
"""

CASES = {
    "case1": {
        "eyebrow": "Case 1 · transition channel",
        "groups": [["event", "Event"], ["intr", "Intr F1"],
                   ["sg", "Transition ΔF1@__K__"], ["cov", "Cov"],
                   ["ov", "Overall"]],
        "metamid": "gate 0.3 · thr 0.4 · ΔF1@__K__ segment-level",
        "note": ("Scene-graph column = <b>Transition-Anticipation F1@__K__</b>: "
                 "segment-pooled unique edge_deltas (change,s,p,o) in generation "
                 "order, truncated to K=__K__, soft-matched (change op exact; "
                 "s·p·o embedding-gated). Zero-shot's 0.000 is a <b>finding</b>, "
                 "not an artifact: its prompt demands edge_deltas but no model "
                 "emits them zero-shot; decomposition (Casc) does, agentic "
                 "iteration (Agent) does better. Event/Interaction are the "
                 "official v2.2 columns (mean over produced; Cov = coverage)."),
        "foot": ["<li>ΔF1@__K__ from scripts/evaluate_segment_rk.py "
                 "(--channels delta --ks __K__ --gate 0.3 --threshold 0.4); "
                 "other columns from the official v2.2 Scores summary.</li>",
                 "<li>The transition ladder (ReZS &lt; ReCasc &lt; ReAgt) is "
                 "grid-invariant across gate/threshold/K; node &amp; triplet "
                 "channels rank differently — see "
                 "setup/RESTAR_LADDER_METRICS.md.</li>"],
        "with": dict(title="Transitions — overall WITH event",
                     h1="Transition channel · Overall includes Event",
                     pill="Overall = mean(Event, Intr F1, ΔF1@__K__)",
                     accent="#7c3aed", accentsoft="#f1eafe", accentd="#a78bfa"),
        "without": dict(title="Transitions — overall WITHOUT event",
                        h1="Transition channel · Overall excludes Event",
                        pill="Overall = mean(Intr F1, ΔF1@__K__)",
                        accent="#0f766e", accentsoft="#e0f2f0", accentd="#5eead4"),
    },
    "case2": {
        "eyebrow": "Case 2 · gate-free recall",
        "groups": [["event", "Event"], ["intr", "Intr Recall"],
                   ["sg", "SG Recall"], ["cov", "Cov"], ["ov", "Overall"]],
        "metamid": "gate 0 (no per-slot void) · thr 0.5 · per-frame recall",
        "note": ("Interaction and scene-graph columns are the official per-frame "
                 "<b>recall</b> metrics rescored with <b>gate 0</b> — omitted or "
                 "mismatched GT-specified slots get partial credit instead of "
                 "voiding the match. SG Recall = mean(node, triplet). Recall "
                 "rewards coverage of the GT set and does not punish "
                 "over-generation — read it alongside the F1 dashboards, not "
                 "instead of them."),
        "foot": ["<li>Produced by scripts/evaluate_textual_anticipation.py "
                 "--gate 0 into a separate Scores_nogate root (official scorer, "
                 "one flag changed); recall columns un-penalized to mean over "
                 "produced.</li>",
                 "<li>Caveat: recall-family metrics favor higher-volume "
                 "emitters; the ReAgent scene-graph flood benefits directly. "
                 "See setup/RESTAR_LADDER_METRICS.md for the full "
                 "metric-space study.</li>"],
        "with": dict(title="Gate-free recall — overall WITH event",
                     h1="Gate-free recall · Overall includes Event",
                     pill="Overall = mean(Event, Intr Recall, SG Recall)",
                     accent="#b3541e", accentsoft="#f9ede4", accentd="#e8945b"),
        "without": dict(title="Gate-free recall — overall WITHOUT event",
                        h1="Gate-free recall · Overall excludes Event",
                        pill="Overall = mean(Intr Recall, SG Recall)",
                        accent="#1d4ed8", accentsoft="#e7edfd", accentd="#93b4f8"),
    },
    "final": {
        "eyebrow": "Final metrics · recall + transitions",
        "groups": [["event", "Event"], ["intr", "Intr Recall"],
                   ["sg", "SG Recall"], ["trans", "Transition ΔF1@__K__"],
                   ["cov", "Cov"], ["ov", "Overall"]],
        "ov_keys": {"with": ["event", "intr", "sg", "trans"],
                    "without": ["intr", "sg", "trans"]},
        "metamid": "gate 0 recall · ΔF1@__K__ (gate 0.3, thr 0.4)",
        "note": ("<b>Final metric view</b>: gate-free per-frame <b>recall</b> "
                 "for interaction and scene-graph (node+triplet mean) plus the "
                 "segment-level <b>Transition-Anticipation ΔF1@__K__</b> "
                 "(pooled unique edge_deltas, generation-order @K; change op "
                 "exact, s·p·o embedding-gated). Zero-shot's ΔF1 of 0.000 is a "
                 "finding — its prompt demands edge_deltas but no model emits "
                 "them zero-shot; decomposition does, agentic iteration does "
                 "best. <b>Normalize</b> toggle: <i>quality</i> = mean over "
                 "produced segments; <i>coverage-penalized</i> = value x "
                 "coverage, so refused/missing segments count as 0 (÷ the fixed "
                 "GT universe). Cov = coverage; the Cov column stays raw. "
                 "keyevl excluded."),
        "foot": ["<li>Recall columns from evaluate_textual_anticipation.py "
                 "--gate 0 (Scores_nogate); ΔF1@__K__ from "
                 "evaluate_segment_rk.py (--channels delta --gate 0.3 "
                 "--threshold 0.4, paired). Overall averages the available "
                 "columns per cell.</li>",
                 "<li>Recall rewards GT coverage and does not punish "
                 "over-generation; the transition column is balanced and "
                 "budget-capped. Full metric study: "
                 "setup/RESTAR_LADDER_METRICS.md.</li>"],
        "with": dict(title="Final metrics — overall WITH event",
                     h1="Final metrics · Overall includes Event",
                     pill="Overall = mean(Event, Intr Recall, SG Recall, ΔF1@__K__)",
                     accent="#0e7490", accentsoft="#e0f4f8", accentd="#67d5ee"),
        "without": dict(title="Final metrics — overall WITHOUT event",
                        h1="Final metrics · Overall excludes Event",
                        pill="Overall = mean(Intr Recall, SG Recall, ΔF1@__K__)",
                        accent="#9d174d", accentsoft="#fbe7f0", accentd="#f27bab"),
    },
}

DEFAULT_OV_KEYS = {"with": ["event", "intr", "sg"], "without": ["intr", "sg"]}


def emit(case_key, case_rows, out_dir: Path, delta_k=5):
    spec = CASES[case_key]
    ov_keys = spec.get("ov_keys", DEFAULT_OV_KEYS)
    paths = []
    for mode in ("with", "without"):
        v = spec[mode]
        html = (HTML
                .replace("__DATA__", serialize(case_rows, mode, ov_keys))
                .replace("__GROUPS__", json.dumps(spec["groups"]))
                .replace("__CASEEYEBROW__", spec["eyebrow"])
                .replace("__METAMID__", spec["metamid"])
                .replace("__NOTE__", spec["note"])
                .replace("__FOOT__", "".join(spec["foot"]))
                .replace("__TITLE__", v["title"]).replace("__H1__", v["h1"])
                .replace("__PILL__", v["pill"])
                .replace("__ACCENTSOFT__", v["accentsoft"])
                .replace("__ACCENTD__", v["accentd"])
                .replace("__ACCENT__", v["accent"])
                .replace("__K__", str(delta_k)))
        path = out_dir / f"ta_{case_key}_{mode}_event.html"
        path.write_text(html, encoding="utf-8")
        paths.append(path)
        print("wrote", path)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--scores-root", default=None,
                    help="Official v2.2 Scores root (Case 1 event/intr/cov).")
    ap.add_argument("--delta-json", default=None,
                    help="evaluate_segment_rk.py results.json (Case 1).")
    ap.add_argument("--delta-k", type=int, default=5)
    ap.add_argument("--nogate-root", default=None,
                    help="Scores root produced with --gate 0 (Case 2).")
    ap.add_argument("--out-dir", default="outputs/TextualAnticipation/charts")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []

    if args.scores_root and args.delta_json:
        scores = {src: load_summary(Path(args.scores_root), src) for src in SRCS}
        delta = json.load(open(args.delta_json, encoding="utf-8"))
        made += emit("case1", build_case1(scores, delta, args.delta_k),
                     out_dir, args.delta_k)
    else:
        print("case1 skipped (needs --scores-root and --delta-json)")

    if args.nogate_root:
        nogate = {src: load_summary(Path(args.nogate_root), src) for src in SRCS}
        made += emit("case2", build_case2(nogate), out_dir, args.delta_k)
        if args.delta_json:
            delta = json.load(open(args.delta_json, encoding="utf-8"))
            made += emit("final", build_final(nogate, delta, args.delta_k),
                         out_dir, args.delta_k)
    else:
        print("case2 skipped (needs --nogate-root)")

    if not made:
        print("Nothing generated — pass the inputs for at least one case.")


if __name__ == "__main__":
    main()
