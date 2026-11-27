"""Scheduler of the full frozen-agenda run on any number of PBS jobs: Group A first, then Group B.

    python scripts/agentic_full/scheduler.py --run $RUN --end EPOCH plan          # once (coordinator)
    python scripts/agentic_full/scheduler.py --run $RUN --end EPOCH coordinator   # one per run
    python scripts/agentic_full/scheduler.py --run $RUN --end EPOCH ia-worker  --wid W
    python scripts/agentic_full/scheduler.py --run $RUN --end EPOCH gpu-worker --wid W --url URL
    python scripts/agentic_full/scheduler.py --run $RUN status

``node_driver.sh`` starts all of these inside a job. Phases, in priority order:

    agenda_A   Phase A on the Group A stems                  open when INPUTS_A
    score_A    Phase B, all 16 rows x Group A stems           open when DONE_agenda_A, IA_gen_A, VALIDATE_OK
    agenda_B   Phase A on the Group B stems not in Group A   open when INPUTS_B
    score_B    Phase B, the 12 open rows x B-only stems       open when DONE_agenda_B, IA_gen_B, VALIDATE_OK

INPUTS_<g> = instance_appearance on the originals and anchors of group <g> + its PP floors. Only the
coordinator stats the shared file system per task; workers read one gate file per decision and list
two directories per claim attempt.

Claims are atomic ``mkdir``s under ``$RUN/claims/<stage>/<tid>``. A running task touches its ``owner``
file every minute; the coordinator lists claims whose owner went quiet for 10 minutes (a job that hit
its walltime) in ``gates/STALE_<phase>``, and the next free worker takes them over with an atomic
rename. A worker that is stopped (walltime, Ctrl-C) or whose server died gives its task back at once
(``.released.*``) without counting an attempt. A task that fails writes ``claims/<stage>/<tid>/failed``;
the coordinator re-queues it after RETRY_AFTER_S, up to MAX_TRIES attempts (``retries/<stage>/<tid>``),
and only a task out of attempts counts as finished for the gates. A score shard that skipped segments
for a missing agenda is a failure (``missing_agenda``). Once its agenda phase is DONE it is scored again
if any missing agenda exists now, and otherwise accepted with its gaps (done marker
``agendas-missing:N``); the coordinator re-checks done score shards at every start. So every run resumes where the last one
stopped: agendas are kept per segment, score results per task, instance_appearance per video. Workers
stop claiming when their job has less than ``MIN_LEFT`` seconds left.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
CODE = HERE.parent.parent
for _p in (str(CODE), str(CODE / "scripts"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PHASES = ("agenda_A", "score_A", "agenda_B", "score_B")
IA_TAGS = ("oa_A", "gen_A", "oa_B", "gen_B")
OPEN_RULES = {"agenda_A": ("INPUTS_A",),
              "score_A": ("DONE_agenda_A", "IA_gen_A", "VALIDATE_OK"),
              "agenda_B": ("INPUTS_B",),
              "score_B": ("DONE_agenda_B", "IA_gen_B", "VALIDATE_OK")}
MIN_LEFT = {"agenda": 900, "score": 1800, "ia": 300}
STALE_S = 600
MAX_TRIES = 3          # attempts per task; the coordinator re-queues a failure until then
RETRY_AFTER_S = 300    # a failed task waits this long before it is re-queued
HEARTBEAT_S = 60
TICK_S = 60.0
TSV_COLS = ("tid", "cell", "ds", "setting", "generator", "gen_fps", "gen_cache", "gen_videos", "ids_file", "shard")
HOST = socket.gethostname().split(".")[0]
DEFAULT_GEN_FPS = "16"     # run_agentic_scoring's --gen-fps default (agenda rows with gen_fps '-')


def fps_key(x: Any) -> str:
    return f"{float(x):g}"

_child: Optional[subprocess.Popen] = None
_stop = threading.Event()


def _on_term(signum, frame):  # noqa: ARG001
    _stop.set()
    if _child is not None and _child.poll() is None:
        _child.terminate()
    raise SystemExit(128 + signum)


def log(msg: str) -> None:
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def stage_of(phase: str) -> str:
    return phase.split("_")[0]


# --------------------------------------------------------------------------
# shared state
# --------------------------------------------------------------------------


class Run:
    def __init__(self, root: Path, end: float):
        self.root, self.end = root, end
        self.gates = root / "gates"

    def left(self) -> float:
        return self.end - time.time()

    def gate(self, name: str) -> bool:
        return (self.gates / name).exists()

    def set_gate(self, name: str, on: bool = True, text: str = "") -> bool:
        """Returns True when the gate changed."""
        p = self.gates / name
        if on and not p.exists():
            self.gates.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f".{name}.{os.getpid()}")
            tmp.write_text(text or time.strftime("%F %T") + "\n")
            os.replace(tmp, p)
            return True
        if not on and p.exists():
            try:
                p.unlink()
            except FileNotFoundError:
                pass
            return True
        return False

    def gate_lines(self, name: str) -> List[str]:
        try:
            return (self.gates / name).read_text().split()
        except FileNotFoundError:
            return []

    def claims(self, stage: str) -> Path:
        return self.root / "claims" / stage

    def done(self, stage: str) -> Path:
        return self.root / "done" / stage


def listdir(p: Path) -> Set[str]:
    try:
        return set(os.listdir(p))
    except FileNotFoundError:
        return set()


def age(p: Path) -> Optional[float]:
    try:
        return time.time() - p.stat().st_mtime
    except FileNotFoundError:
        return None


def is_stale(d: Path) -> bool:
    a = age(d / "owner")
    if a is None:
        a = age(d)
    return a is not None and a > STALE_S


def try_claim(cl: Path, tid: str, wid: str, takeover: bool = False) -> Optional[Path]:
    """Atomic claim; with ``takeover`` an abandoned claim (owner quiet > STALE_S) is renamed away first."""
    d = cl / tid
    note = f"{wid} {HOST} {time.strftime('%F %T')}"
    if takeover:
        if (d / "failed").exists() or not is_stale(d):
            return None
        try:
            os.rename(d, cl / f".stale.{tid}.{wid}.{int(time.time())}")
        except OSError:
            return None
        note += " takeover"
    try:
        d.mkdir()
    except FileExistsError:
        return None
    except FileNotFoundError:
        cl.mkdir(parents=True, exist_ok=True)
        try:
            d.mkdir()
        except FileExistsError:
            return None
    (d / "owner").write_text(note + "\n")
    return d


def release(cl: Path, claim: Path, tid: str, wid: str, why: str) -> None:
    """Give a claim back at once, without counting an attempt (the job or its server went away)."""
    try:
        (claim / "released").write_text(f"{why} {time.strftime('%F %T')} {wid}\n")
        os.rename(claim, cl / f".released.{tid}.{wid}.{int(time.time())}")
    except OSError:
        pass                                   # left as is, it goes stale and is taken over


def tries(run: "Run", stage: str, tid: str) -> int:
    """How many times the coordinator re-queued this task after a failure."""
    try:
        return int((run.root / "retries" / stage / tid).read_text().split()[0])
    except (FileNotFoundError, ValueError, IndexError):
        return 0


def failed_for_good(run: "Run", stage: str, tid: str, d: Path) -> bool:
    return (d / "failed").exists() and tries(run, stage, tid) + 1 >= MAX_TRIES


def requeue_failed(run: "Run", stage: str, tid: str, d: Path, ready: bool = True) -> bool:
    """Move a failed claim aside so the task can be claimed again (attempts < MAX_TRIES, after
    RETRY_AFTER_S, and once ``ready``). Its log and output stay; the next attempt overwrites them."""
    f = d / "failed"
    a = age(f)
    if a is None or a < RETRY_AFTER_S or not ready or failed_for_good(run, stage, tid, d):
        return False
    n = tries(run, stage, tid) + 1
    try:
        why = f.read_text().strip()[:200]
    except OSError:
        why = "?"
    _write_atomic(run.root / "retries" / stage / tid, f"{n} {time.strftime('%F %T')} {why}\n")
    try:
        os.rename(d, run.claims(stage) / f".failed.{tid}.{n}.{int(time.time())}")
    except OSError:
        return False
    log(f"re-queued {stage}/{tid} (attempt {n + 1} of {MAX_TRIES}): {why}")
    return True


def group_of(tid: str) -> str:
    m = re.search(r"__([A-Z])_s\d+of\d+$", tid)
    return m.group(1) if m else "A"


def missing_agendas(out: Path) -> List[str]:
    """Segments a score shard skipped because their frozen agenda was not there (an agenda task
    that failed): the shard is incomplete, not done."""
    try:
        data = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(s.get("segment", "?")) for s in data.get("skipped", []) if s.get("reason") == "no_frozen_agenda"]


def agenda_gaps(run: "Run", t: Dict[str, str]) -> Tuple[List[str], List[str]]:
    """For a score task's shard: (missing agendas that exist now, missing agendas still absent).
    Looks under the shard's own evaluator version, where the scoring run searched."""
    out = run.root / "shards" / "score" / f"{t['tid']}.json"
    try:
        data = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], []
    ver = str(data.get("evaluator_version") or "")
    now, absent = [], []
    for s in data.get("skipped", []):
        if s.get("reason") != "no_frozen_agenda":
            continue
        stem = str(s.get("segment", ""))
        d = run.root / "agendas" / t["ds"] / "agentic" / ver / stem
        (now if ver and stem and any(n.startswith("agenda_frozen_") for n in listdir(d)) else absent).append(stem)
    return now, absent


class Heartbeat:
    def __init__(self, path: Path):
        self.path, self.ev = path, threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.ev.wait(HEARTBEAT_S):
            try:
                os.utime(self.path)
            except OSError:
                pass

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *exc):
        self.ev.set()


def read_tasks(path: Path) -> List[Dict[str, str]]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        rows.append(dict(zip(TSV_COLS, line.split("\t"))))
    return rows


def read_ia_jobs(path: Path) -> List[Tuple[str, str, str, str, List[str]]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        idx, tag, cr, vr, ids = line.split("\t")
        out.append((idx, tag, cr, vr, ids.split()))
    return out


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------


def _stems(p: Path) -> List[str]:
    return [s for s in p.read_text(encoding="utf-8").split() if s] if p.exists() else []


def check_versions(run: Run) -> bool:
    """Every score task must look for agendas under a version that some agenda task freezes them
    under (gen_fps is part of the version). Writes stage/versions.txt; False on a mismatch."""
    from concurrent.futures import ThreadPoolExecutor

    def ver(t: Dict[str, str]) -> Optional[str]:
        a = runner_args(run, t, "http://127.0.0.1:1", Path(os.devnull)) + ["--dry-run"]
        out = subprocess.run(a, cwd=str(CODE), capture_output=True, text=True,
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        m = re.search(r"^evaluator_version: (\S+)", out.stdout, re.M)
        return m.group(1) if m else None

    probes: Dict[Tuple[str, str, str, str], Dict[str, str]] = {}
    for g in "AB":
        for kind in ("agenda", "score"):
            for t in read_tasks(run.root / "tasks" / f"{kind}_{g}.tsv"):
                fps = t["gen_fps"] if t["gen_fps"] not in ("", "-") else DEFAULT_GEN_FPS
                probes.setdefault((g, kind, t["ds"], fps_key(fps)), t)
    with ThreadPoolExecutor(max_workers=8) as ex:
        found = dict(zip(probes, ex.map(ver, probes.values())))
    ok, lines = True, []
    for (g, kind, ds, fps), v in sorted(found.items()):
        if kind != "score":
            continue
        have = {found[k] for k in found if k[0] == g and k[1] == "agenda" and k[2] == ds}
        good = v is not None and v in have
        ok &= good
        lines.append(f"{g} {ds} gen_fps={fps}: score {v} agenda sets {sorted(x for x in have if x)} {'ok' if good else 'MISMATCH'}")
    _write_atomic(run.root / "stage" / "versions.txt", "\n".join(lines) + "\n")
    for l in lines:
        log("version " + l)
    return ok


def cmd_plan(args, run: Run) -> int:
    import make_tasks as mt
    from evaluation.scoring import cache_io

    root, inputs, tasks, stage = run.root, run.root / "inputs", run.root / "tasks", run.root / "stage"
    H = Path(os.environ.get("HOME", "~")).expanduser()
    for d in (tasks, stage, run.gates):
        d.mkdir(parents=True, exist_ok=True)

    A = {ds: _stems(inputs / f"segments_group_A_{ds}.txt") for ds in mt.DATASETS}
    B = {ds: _stems(inputs / f"segments_group_B_{ds}.txt") for ds in mt.DATASETS}
    if not any(A.values()):
        log("FATAL: no inputs/segments_group_A_*.txt; run make_tasks.py first")
        return 1
    Bo = {ds: sorted(set(B[ds]) - set(A[ds])) for ds in mt.DATASETS}
    ids_file = {}
    for g, src in (("A", A), ("B", Bo)):
        for ds in mt.DATASETS:
            f = inputs / f"segments_agenda_{g}_{ds}.txt"
            if not f.exists() or args.force:
                f.write_text("\n".join(src[ds]) + "\n", encoding="utf-8")
            ids_file[(g, ds)] = f
    log("stems: " + ", ".join(f"{g}/{ds}={len(src[ds])}" for g, src in (("A", A), ("B-only", Bo)) for ds in mt.DATASETS))

    rows = mt.cells(False)
    header = "#" + "\t".join(TSV_COLS) + "\n"

    def agenda_lines(g: str) -> List[str]:
        """One agenda set per (dataset, gen_fps) that the group's score cells use: gen_fps is part
        of the evaluator version, which keys where an agenda is frozen and where scoring looks for
        it. The default-fps set keeps the plain ``agenda__`` ids (run 1 built it under them)."""
        out = []
        for ds in mt.DATASETS:
            n = len(_stems(ids_file[(g, ds)]))
            if not n:
                continue
            k = max(1, math.ceil(n / args.agenda_per))
            fps_set = sorted({fps_key(r["gen_fps"]) for r in rows if g in r["groups"] and r["ds"] == ds},
                             key=lambda x: (x != DEFAULT_GEN_FPS, float(x))) or [DEFAULT_GEN_FPS]
            for fps in fps_set:
                pre, col = ("agenda", "-") if fps == DEFAULT_GEN_FPS else (f"agenda{fps}", fps)
                out += [f"{pre}__{ds}__{g}_s{i:03d}of{k:03d}\tagenda\t{ds}\t-\t-\t{col}\t-\t-\t{ids_file[(g, ds)]}\t{i}/{k}"
                        for i in range(k)]
        return out

    def score_lines(g: str) -> List[str]:
        tiers: Dict[int, List[List[str]]] = {}
        for r in rows:
            if g not in r["groups"]:
                continue
            n = len(_stems(ids_file[(g, r["ds"])]))
            if not n:
                continue
            tier = 0 if r["family"] == "closed" else (1 if r["setting"] in ("baseline", "detection_text") else 2)
            k = max(1, math.ceil(n / args.score_per))
            tiers.setdefault(tier, []).append([
                f"{r['cell']}__{r['ds']}__{g}_s{i:03d}of{k:03d}\t{r['cell']}\t{r['ds']}\t{r['setting']}\t{r['generator']}\t"
                f"{r['gen_fps']}\t{r['gen_cache']}\t{r['gen_videos']}\t{ids_file[(g, r['ds'])]}\t{i}/{k}"
                for i in range(k)])
        out = []
        for tier in sorted(tiers):          # round-robin over the rows of a tier: every cell fills early
            lists = tiers[tier]
            for j in range(max(len(x) for x in lists)):
                out += [x[j] for x in lists if j < len(x)]
        return out

    grown: List[str] = []                       # phases that got tasks appended (their DONE gates reopen)
    for ph, fn in (("agenda_A", lambda: agenda_lines("A")), ("score_A", lambda: score_lines("A")),
                   ("agenda_B", lambda: agenda_lines("B")), ("score_B", lambda: score_lines("B"))):
        f = tasks / f"{ph}.tsv"
        if f.exists() and not args.force:
            have = {t["tid"] for t in read_tasks(f)}
            new = [l for l in fn() if l.split("\t", 1)[0] not in have]
            if new:                              # e.g. agenda sets for more gen_fps values, or new cells
                _write_atomic(f, f.read_text(encoding="utf-8") + "".join(l + "\n" for l in new))
                grown.append(ph)
                log(f"{ph}: kept {len(have)} tasks, added {len(new)} -> {f}")
            else:
                log(f"{ph}: kept existing {f} ({len(have)} tasks)")
            continue
        lines = fn()
        _write_atomic(f, header + "".join(l + "\n" for l in lines))
        log(f"{ph}: {len(lines)} tasks -> {f}")

    # calibration views (the r4.1 pilot's Cosmos3 24 fps anchors)
    C = Path(os.environ.get("C", H / "OUTPUTS" / "VideoWorldOOD" / "VideoWorldOODCache"))
    anchor_cache = Path(os.environ.get("ANCHOR_CACHE", C / "anchors"))
    anchor_videos = Path(os.environ.get("ANCHOR_VIDEOS", H / "OUTPUTS" / "VideoWorldOOD" / "anchors"))
    for ds in mt.DATASETS:
        for role in ("ceiling", "floor_frozen"):
            for base, src in ((root / "cal" / ds, anchor_cache / role / ds), (root / "calvids" / ds, anchor_videos / role / ds)):
                base.mkdir(parents=True, exist_ok=True)
                link = base / role
                if not link.is_symlink():
                    link.symlink_to(src)

    # descriptions for every agenda stem
    desc = inputs / "descriptions.json"
    if not desc.exists() or args.force:
        files = [str(ids_file[(g, ds)]) for g in "AB" for ds in mt.DATASETS]
        rc = subprocess.call([sys.executable, str(HERE / "make_descriptions.py"), "--code", str(CODE),
                              "--out", str(desc), *files], cwd=str(CODE))
        log(f"descriptions rc={rc} -> {desc}")

    # instance_appearance chunks, in gate order. An existing chunk list is kept; cache roots it does not
    # cover yet (cells added since) get their chunks appended under new ids.
    jobs = stage / "ia_jobs.tsv"
    old = read_ia_jobs(jobs) if jobs.exists() and not args.force else []
    SEGS = H / "DATASETS" / "VideoWorldOOD" / "segments"
    sets = {g: {ds: set(src[ds]) for ds in mt.DATASETS} for g, src in (("A", A), ("B", Bo))}
    bases = {g: {ds: {cache_io.seg_base_of(s) for s in sets[g][ds]} for ds in mt.DATASETS} for g in "AB"}

    def group_of(name: str, ds: str, allowed: str) -> Optional[str]:
        st, b = cache_io.stem_of(name), cache_io.seg_base_of(name)
        for g in "AB":
            if g in allowed and (st in sets[g][ds] or b in bases[g][ds]):
                return g
        return None

    roots = []
    for ds in mt.DATASETS:
        roots.append(("oa", ds, C / ds, SEGS / ds, "AB"))
        for role in ("ceiling", "floor_frozen"):
            roots.append(("oa", ds, anchor_cache / role / ds, anchor_videos / role / ds, "AB"))
    for r in rows:
        roots.append(("gen", r["ds"], Path(r["gen_cache"]), Path(r["gen_videos"]), r["groups"]))
    if jobs.exists() and not args.force:
        known = {str(Path(j[2])) for j in old}
        roots = [x for x in roots if str(x[2]) not in known]
        if not roots:
            log(f"ia: kept existing {jobs} ({len(old)} chunks)")
            return _finish_plan(run, grown)
    bucket: Dict[str, List[Tuple[Path, Path, List[str]]]] = {t: [] for t in IA_TAGS}
    tally: Counter = Counter()
    for kind, ds, cr, vr, allowed in roots:
        if not cr.is_dir():
            log(f"ia: missing root {cr}")
            continue
        sel: Dict[str, List[str]] = {"A": [], "B": []}
        for name in cache_io.discover_videos(cr):
            g = group_of(name, ds, allowed)
            if g is None:
                continue
            if (cr / name / "instance_appearance.json").exists():
                tally[f"{kind}_{g}:cached"] += 1
                continue
            sel[g].append(name)
        for g in "AB":
            if sel[g]:
                bucket[f"{kind}_{g}"].append((cr, vr, sel[g]))
                tally[f"{kind}_{g}:todo"] += len(sel[g])
    lines, idx = [], (1 + max(int(j[0][2:]) for j in old)) if old else 0
    tags_added = set()
    for tag in IA_TAGS:
        for cr, vr, names in bucket[tag]:
            for i in range(0, len(names), args.ia_chunk):
                lines.append(f"ia{idx:05d}\t{tag}\t{cr}\t{vr}\t{' '.join(names[i:i + args.ia_chunk])}")
                tags_added.add(tag)
                idx += 1
    if old:
        if lines:
            _write_atomic(jobs, jobs.read_text(encoding="utf-8") + "".join(l + "\n" for l in lines))
        log(f"ia: kept {len(old)} chunks, added {len(lines)} for {len(roots)} new cache roots -> {jobs}; "
            f"dirs {dict(sorted(tally.items()))}")
        for tag in sorted(tags_added):           # scoring of the group waits for the new chunks
            if run.set_gate(f"IA_{tag}", False):
                log(f"gate IA_{tag} -> False until the {tag} chunks added now are done")
        return _finish_plan(run, grown)
    _write_atomic(jobs, "#idx\ttag\tcache_root\tvideo_root\tids\n" + "".join(l + "\n" for l in lines))
    log(f"ia: {len(lines)} chunks -> {jobs}; dirs {dict(sorted(tally.items()))}")
    return _finish_plan(run, grown)


def _finish_plan(run: Run, grown: Sequence[str] = ()) -> int:
    """Version check, then PLANNED. A mismatch sets VERSION_MISMATCH, which keeps scoring closed.
    Phases that got tasks appended lose their DONE / EXHAUSTED / OPEN gates here, before PLANNED, so a
    worker that starts on the new task lists never sees a stale "all done"; the coordinator sets them
    again from the task files."""
    for ph in grown:
        for g in (f"DONE_{ph}", f"EXHAUSTED_{ph}", f"OPEN_{ph}"):
            if run.set_gate(g, False):
                log(f"gate {g} -> False ({ph} has new tasks)")
    if check_versions(run):
        run.set_gate("VERSION_MISMATCH", False)
    else:
        run.set_gate("VERSION_MISMATCH", text="see stage/versions.txt\n")
        log("VERSION_MISMATCH: a score cell would look for agendas no agenda task writes; scoring stays closed")
    run.set_gate("PLANNED")
    return 0


# --------------------------------------------------------------------------
# coordinator
# --------------------------------------------------------------------------


def _floors(run: Run, g: str) -> str:
    import build_artefact_floors as baf
    import make_tasks as mt
    from evaluation.scoring import cache_io

    out = []
    for ds in mt.DATASETS:
        stems = set(_stems(run.root / "inputs" / f"segments_agenda_{g}_{ds}.txt"))
        bases = {cache_io.seg_base_of(s) for s in stems}
        cal, vids = run.root / "cal" / ds, run.root / "calvids" / ds
        tally: Counter = Counter()
        ceiling = cal / "ceiling"
        for cdir in sorted(p for p in ceiling.iterdir() if p.is_dir()):
            if cache_io.stem_of(cdir.name) not in stems and cache_io.seg_base_of(cdir.name) not in bases:
                continue
            for role in baf.ROLES:
                try:
                    tally[f"{role}:{baf.build_floor_dir(cdir, role, cal / role / cdir.name, k=3)}"] += 1
                except Exception as e:  # noqa: BLE001
                    tally[f"{role}:error:{type(e).__name__}"] += 1
        if (vids / "ceiling").is_dir():
            for v in sorted((vids / "ceiling").glob("*.mp4")):
                for role in baf.ROLES:
                    (vids / role).mkdir(parents=True, exist_ok=True)
                    dst = vids / role / v.name
                    if not dst.exists() and not dst.is_symlink():
                        baf._link(v.resolve(), dst)
        out.append(f"{ds}: {dict(sorted(tally.items()))}")
    return " | ".join(out)


def _accept_gaps(run: Run, tid: str, absent: List[str], claim: Path) -> None:
    """A score shard whose missing agendas can no longer be built counts as done; its skipped list
    records the segments without an agenda (reason no_frozen_agenda)."""
    _write_atomic(run.done("score") / tid,
                  f"accepted {time.strftime('%F %T')} agendas-missing:{len(absent)} {' '.join(absent[:20])}\n")
    try:
        os.replace(claim / "failed", claim / "accepted")
    except OSError:
        pass
    log(f"accepted score/{tid}: {len(absent)} segments have no agenda after the agenda phase")


def phase_state(run: Run, ph: str, tasks: List[Dict[str, str]]) -> Tuple[int, int, int, List[str]]:
    """(done, failed for good, in flight or waiting for a retry, stale tids). Re-queues failures
    that have attempts left. A score task that lacked agendas waits until its agenda phase is DONE
    (every agenda task done or failed for good); then it is scored again if any of its missing
    agendas exists now, and otherwise accepted as it is (the evaluator is frozen, so an agenda
    that failed for good stays missing)."""
    st = stage_of(ph)
    done_set, claimed = listdir(run.done(st)), listdir(run.claims(st))
    done = failed = flying = 0
    stale: List[str] = []
    for t in tasks:
        tid = t["tid"]
        if tid in done_set:
            done += 1
        elif tid in claimed:
            d = run.claims(st) / tid
            if (d / "failed").exists():
                why = ""
                try:
                    why = (d / "failed").read_text()
                except OSError:
                    pass
                if st == "score" and why.startswith("missing_agenda"):
                    if not run.gate(f"DONE_agenda_{group_of(tid)}"):
                        flying += 1                  # its agendas may still come
                        continue
                    now, absent = agenda_gaps(run, t)
                    if absent and not now:
                        _accept_gaps(run, tid, absent, d)
                        done += 1
                        continue
                if failed_for_good(run, st, tid, d):
                    failed += 1
                    continue
                flying += 1
                requeue_failed(run, st, tid, d)
            elif is_stale(d):
                stale.append(tid)
            else:
                flying += 1
    return done, failed, flying, stale


def ia_state(run: Run, jobs) -> Dict[str, List[int]]:
    """{tag: [done, failed, in flight, total]} and writes gates/STALE_ia."""
    done_set, claimed = listdir(run.done("ia")), listdir(run.claims("ia"))
    out = {t: [0, 0, 0, 0] for t in IA_TAGS}
    stale = []
    for idx, tag, *_ in jobs:
        s = out[tag]
        s[3] += 1
        if idx in done_set:
            s[0] += 1
        elif idx in claimed:
            d = run.claims("ia") / idx
            if (d / "failed").exists():
                if failed_for_good(run, "ia", idx, d):
                    s[1] += 1
                else:
                    s[2] += 1
                    requeue_failed(run, "ia", idx, d)
            elif is_stale(d):
                stale.append(idx)
            else:
                s[2] += 1
    _write_atomic(run.gates / "STALE_ia", "\n".join(stale) + "\n")
    return out


def repair_done_scores(run: Run, tasks: Dict[str, List[Dict[str, str]]]) -> None:
    """Once per coordinator start. A score task that an older worker marked done may have skipped
    segments whose agenda was missing (its agenda task had failed); such a task goes back to the
    queue as a ``missing_agenda`` failure and is retried once its agenda phase is DONE."""
    dn, cl = run.done("score"), run.claims("score")
    n_ok = n_back = 0
    for ph in PHASES:
        if stage_of(ph) != "score":
            continue
        for t in tasks[ph]:
            tid = t["tid"]
            m = dn / tid
            try:
                note = m.read_text()
            except FileNotFoundError:
                continue
            if "agendas-ok" in note:
                continue
            if "agendas-missing" in note:            # accepted with gaps: score again only if they filled
                now, _ = agenda_gaps(run, t)
                if not now:
                    continue
                miss = now
            else:
                miss = missing_agendas(run.root / "shards" / "score" / f"{tid}.json")
            if not miss:
                _write_atomic(m, note.rstrip("\n") + " agendas-ok\n")
                n_ok += 1
                continue
            d = cl / tid
            d.mkdir(parents=True, exist_ok=True)
            f = d / "failed"
            f.write_text(f"missing_agenda: {' '.join(miss[:50])} ({len(miss)}) [found at coordinator start]\n")
            past = time.time() - RETRY_AFTER_S - 1
            os.utime(f, (past, past))
            os.rename(m, dn / f".requeued.{tid}.{int(time.time())}")
            n_back += 1
    log(f"done score tasks checked for missing agendas: {n_ok} complete, {n_back} back in the queue")


def cmd_coordinator(args, run: Run) -> int:
    jobs = read_ia_jobs(run.root / "stage" / "ia_jobs.tsv")
    tasks = {ph: read_tasks(run.root / "tasks" / f"{ph}.tsv") for ph in PHASES}
    log(f"coordinator on {HOST}: {len(jobs)} ia chunks; " + ", ".join(f"{ph} {len(t)}" for ph, t in tasks.items()))
    repair_done_scores(run, tasks)
    st = {"audits": {}, "last_status": 0.0}
    while not _stop.is_set():
        if coordinator_tick(run, jobs, tasks, st):
            return 0
        if run.left() < 60:
            log("coordinator walltime reached")
            return 0
        _stop.wait(TICK_S)
    return 0


def coordinator_tick(run: Run, jobs, tasks, st) -> bool:
    """One pass over the shared state; True when every phase is done."""
    audits = st["audits"]
    for _ in (0,):
        ia = ia_state(run, jobs)
        for tag, (d, f, fl, n) in ia.items():
            if d + f < n:
                continue
            if f > max(3, 0.02 * n):
                if run.set_gate(f"HOLD_IA_{tag}", text=f"{f} of {n} chunks failed; see logs/ia\n"):
                    log(f"HOLD: {tag} has {f}/{n} failed chunks")
                continue
            if tag.startswith("gen") and run.set_gate(f"IA_{tag}"):
                log(f"gate IA_{tag} ({d} done, {f} failed of {n})")
        for g in "AB":
            d, f, fl, n = ia[f"oa_{g}"]
            if d + f >= n and not run.gate(f"HOLD_IA_oa_{g}") and not run.gate(f"INPUTS_{g}"):
                t0 = time.time()
                summary = _floors(run, g)
                run.set_gate(f"INPUTS_{g}", text=summary + "\n")
                log(f"gate INPUTS_{g}: floors in {time.time() - t0:.0f}s: {summary}")
        states = {}
        for ph in PHASES:
            d, f, fl, stale = phase_state(run, ph, tasks[ph])
            n = len(tasks[ph])
            states[ph] = (d, f, fl, len(stale), n)
            _write_atomic(run.gates / f"STALE_{ph}", "\n".join(stale) + "\n")
            if run.set_gate(f"DONE_{ph}", d + f >= n):
                log(f"gate DONE_{ph} -> {run.gate(f'DONE_{ph}')} ({d} done, {f} failed of {n})")
            run.set_gate(f"EXHAUSTED_{ph}", d + f + fl >= n)
        for ph in PHASES:
            ok = all(run.gate(x) for x in OPEN_RULES[ph])
            if stage_of(ph) == "score" and run.gate("VERSION_MISMATCH"):
                ok = False
            if run.set_gate(f"OPEN_{ph}", ok):
                log(f"gate OPEN_{ph} -> {run.gate(f'OPEN_{ph}')}")
        for g in "AB":
            if run.gate(f"IA_gen_{g}") and run.gate(f"INPUTS_{g}") and g not in audits:
                out = open(run.root / "stage" / f"audit_{g}.txt", "w")
                audits[g] = subprocess.Popen([sys.executable, str(HERE / "audit_inputs.py"), "--run", str(run.root),
                                              "--write-missing"], cwd=str(CODE), stdout=out, stderr=subprocess.STDOUT)
                log(f"audit started -> stage/audit_{g}.txt")
        if time.time() - st["last_status"] > 300:
            st["last_status"] = time.time()
            ia_txt = " ".join(f"{t} {v[0]}/{v[3]}" + (f" (fail {v[1]})" if v[1] else "") for t, v in ia.items())
            ph_txt = " ".join(f"{ph} {s[0]}/{s[4]}" + (f" fail {s[1]}" if s[1] else "") + (f" run {s[2]}" if s[2] else "")
                              + (f" stale {s[3]}" if s[3] else "") for ph, s in states.items())
            gates = " ".join(sorted(p.name for p in run.gates.iterdir() if p.name[0].isupper() and not p.name.startswith(("STALE", "EXHAUSTED"))))
            log(f"STATUS ia[{ia_txt}] tasks[{ph_txt}] gates[{gates}]")
            _write_atomic(run.root / "stage" / "status.txt",
                          f"{time.strftime('%F %T')}\nia: {ia_txt}\ntasks: {ph_txt}\ngates: {gates}\n")
        if all(run.gate(f"DONE_{ph}") for ph in PHASES):
            log("all phases done")
            return True
    return False


# --------------------------------------------------------------------------
# workers
# --------------------------------------------------------------------------


def _next_claim(run: Run, ph: str, tasks: List[Dict[str, str]], wid: str) -> Optional[Tuple[Dict[str, str], Path]]:
    st = stage_of(ph)
    cl = run.claims(st)
    done_set, claimed = listdir(run.done(st)), listdir(cl)
    for t in tasks:
        if t["tid"] in done_set or t["tid"] in claimed:
            continue
        d = try_claim(cl, t["tid"], wid)
        if d is not None:
            return t, d
    by_id = {t["tid"]: t for t in tasks}
    for tid in run.gate_lines(f"STALE_{ph}"):
        if tid in by_id and tid not in done_set:
            d = try_claim(cl, tid, wid, takeover=True)
            if d is not None:
                return by_id[tid], d
    return None


def server_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def runner_args(run: Run, t: Dict[str, str], url: str, out: Path) -> List[str]:
    env = os.environ
    ds = t["ds"]
    a = [sys.executable, "-m", "evaluation.run_agentic_scoring",
         "--config", "configs/evaluation/evaluation_pragya.yaml",
         "--model-key", "qwen38_27b", "--model-backend", "server", "--server-url", url,
         "--served-model-name", env.get("SERVED", "qwen38_27b"),
         "--original-cache", f"{env['C']}/{ds}", "--calibration-cache", str(run.root / "cal" / ds),
         "--calibration-videos", str(run.root / "calvids" / ds),
         "--segments-root", f"{env['FRAMES']}/{ds}", "--video-root", f"{env['SEGS']}/{ds}",
         "--descriptions", str(run.root / "inputs" / "descriptions.json"),
         "--cache-root", str(run.root / "agendas" / ds),
         "--video-ids-file", t["ids_file"], "--shard", t["shard"], "--rng-per-segment",
         "--max-refine-rounds", "0", "--inquiry", "--output", str(out)]
    if t["cell"] == "agenda":
        a.append("--agenda-only")
        if t.get("gen_fps", "-") not in ("", "-"):   # the agenda set of one gen_fps (see agenda_lines)
            a += ["--gen-fps", t["gen_fps"]]
    else:
        a += ["--generated-cache", t["gen_cache"], "--generated-videos", t["gen_videos"],
              "--generator", t["generator"], "--setting", t["setting"], "--gen-fps", t["gen_fps"], "--require-frozen"]
    return a


def cmd_gpu_worker(args, run: Run) -> int:
    global _child
    while not run.gate("PLANNED"):           # the coordinator's plan writes the task files
        if run.left() < MIN_LEFT["agenda"] or _stop.is_set():
            return 0
        _stop.wait(TICK_S / 2)
    tasks = {ph: read_tasks(run.root / "tasks" / f"{ph}.tsv") for ph in PHASES}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=os.environ.get("OMP_PER_WORKER", "1"),
               MKL_NUM_THREADS=os.environ.get("OMP_PER_WORKER", "1"))
    n_ok = n_fail = 0
    idle_since = None
    time.sleep(random.uniform(0, TICK_S / 3))
    while not _stop.is_set():
        if all(run.gate(f"DONE_{ph}") for ph in PHASES):
            log(f"{args.wid}: all phases done ({n_ok} ok, {n_fail} failed)")
            return 0
        if run.left() < min(MIN_LEFT["agenda"], MIN_LEFT["score"]):
            log(f"{args.wid}: walltime guard ({run.left():.0f}s left); {n_ok} ok, {n_fail} failed")
            return 0
        if not server_ok(args.url):
            t0 = time.time()
            while not server_ok(args.url) and time.time() - t0 < 600 and not _stop.is_set():
                time.sleep(30)
            if not server_ok(args.url):
                log(f"{args.wid}: server {args.url} down for 10 min; exiting")
                return 1
        got = None
        for ph in PHASES:
            if (not run.gate(f"OPEN_{ph}") or run.gate(f"DONE_{ph}")
                    or run.left() < MIN_LEFT[stage_of(ph)]):
                continue
            if run.gate(f"EXHAUSTED_{ph}") and not run.gate_lines(f"STALE_{ph}"):
                continue
            got = _next_claim(run, ph, tasks[ph], args.wid)
            if got:
                break
        if not got:
            idle_since = idle_since or time.time()
            _stop.wait(TICK_S + random.uniform(0, TICK_S / 4))
            continue
        if idle_since:
            log(f"{args.wid}: idle {time.time() - idle_since:.0f}s")
            idle_since = None
        t, claim = got
        st = "agenda" if t["cell"] == "agenda" else "score"
        out = run.root / "shards" / st / f"{t['tid']}.json"
        logf = run.root / "logs" / st / f"{t['tid']}.log"
        out.parent.mkdir(parents=True, exist_ok=True)
        logf.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            with Heartbeat(claim / "owner"), open(logf, "a") as lf:
                lf.write(f"# {args.wid} {HOST} {time.strftime('%F %T')}\n")
                lf.flush()
                child = subprocess.Popen(runner_args(run, t, args.url, out), cwd=str(CODE), env=env,
                                         stdout=lf, stderr=subprocess.STDOUT)
                _child = child
                rc = child.wait()
                _child = None
        except SystemExit:                       # SIGTERM (walltime) or Ctrl-C: give the task back
            release(run.claims(st), claim, t["tid"], args.wid, "worker stopped")
            raise
        dt = time.time() - t0
        if not (rc == 0 and out.exists() and out.stat().st_size > 0):
            # the job or its server went away: not the task's fault, so no attempt is counted
            why = ("worker stopping" if _stop.is_set() else f"killed by signal {-rc}" if rc < 0
                   else "server down" if not server_ok(args.url) else "")
            if why:
                release(run.claims(st), claim, t["tid"], args.wid, why)
                log(f"{args.wid}: {t['tid']} released after {dt:.0f}s ({why}, rc={rc})")
                continue
            (claim / "failed").write_text(f"rc={rc} {time.strftime('%F %T')} {args.wid}\n")
            n_fail += 1
            log(f"{args.wid}: {t['tid']} FAILED rc={rc} after {dt:.0f}s (log {logf})")
            continue
        miss = missing_agendas(out) if st == "score" else []
        if miss:
            (claim / "failed").write_text(f"missing_agenda: {' '.join(miss[:50])} ({len(miss)}) "
                                          f"{time.strftime('%F %T')} {args.wid}\n")
            n_fail += 1
            log(f"{args.wid}: {t['tid']} incomplete after {dt:.0f}s: {len(miss)} segments without an agenda")
            continue
        run.done(st).mkdir(parents=True, exist_ok=True)
        (run.done(st) / t["tid"]).write_text(f"{args.wid} {HOST} {dt:.0f}s" + (" agendas-ok" if st == "score" else "") + "\n")
        n_ok += 1
        log(f"{args.wid}: {t['tid']} ok {dt:.0f}s")
    return 0


def cmd_ia_worker(args, run: Run) -> int:
    from evaluation.tools import instance_appearance as ia

    if hasattr(os, "nice"):
        try:
            os.nice(19)
        except OSError:
            pass
    jobs_path = run.root / "stage" / "ia_jobs.tsv"
    while not (jobs_path.exists() and run.gate("PLANNED")):
        if run.left() < MIN_LEFT["ia"] or _stop.is_set():
            return 0
        time.sleep(30)
    jobs = read_ia_jobs(jobs_path)
    if getattr(args, "tags", None):            # e.g. --tags oa_B,gen_B on a job with little time left
        keep = set(args.tags.split(","))
        jobs = [j for j in jobs if j[1] in keep]
    cl, dn = run.claims("ia"), run.done("ia")
    dn.mkdir(parents=True, exist_ok=True)
    n = 0
    time.sleep(random.uniform(0, TICK_S / 6))
    while not _stop.is_set():
        if run.left() < MIN_LEFT["ia"]:
            log(f"{args.wid}: walltime guard after {n} chunks")
            return 0
        done_set, claimed = listdir(dn), listdir(cl)
        if not [j for j in jobs if j[0] not in done_set and not (j[0] in claimed and failed_for_good(run, "ia", j[0], cl / j[0]))]:
            log(f"{args.wid}: no chunk left after {n}")
            return 0
        pick = None
        for job in jobs:
            if job[0] in done_set or job[0] in claimed:
                continue
            d = try_claim(cl, job[0], args.wid)
            if d is not None:
                pick = (job, d)
                break
        if pick is None:
            for idx in run.gate_lines("STALE_ia"):
                job = next((j for j in jobs if j[0] == idx), None)
                if job and idx not in done_set:
                    d = try_claim(cl, idx, args.wid, takeover=True)
                    if d is not None:
                        pick = (job, d)
                        break
        if pick is None:
            _stop.wait(1.5 * TICK_S + random.uniform(0, TICK_S / 2))
            continue
        (idx, tag, cr, vr, names), claim = pick
        t0, tally = time.time(), Counter()
        try:
            with Heartbeat(claim / "owner"):
                for name in names:
                    d = Path(cr) / name
                    if not (d / "object_tracker.json").exists():
                        tally["no_tracker"] += 1
                        continue
                    _, meta = ia._load(d, "object_detector")
                    video = ia.resolve_video(d, Path(vr), meta)
                    if video is None:
                        tally["video_not_found"] += 1
                        continue
                    try:
                        tally[ia.build_one(d, video)] += 1
                    except Exception as e:  # noqa: BLE001
                        tally[f"error:{type(e).__name__}"] += 1
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            (claim / "failed").write_text(f"{type(e).__name__}: {e}\n")
            log(f"{args.wid}: {idx} {tag} FAILED {type(e).__name__}: {e}")
            continue
        (dn / idx).write_text(json.dumps({"tag": tag, "root": cr, "tally": tally, "s": round(time.time() - t0)}) + "\n")
        n += 1
        log(f"{args.wid}: {idx} {tag} {dict(tally)} {time.time() - t0:.0f}s")
    return 0


def cmd_status(args, run: Run) -> int:
    print((run.root / "stage" / "status.txt").read_text() if (run.root / "stage" / "status.txt").exists() else "no status yet")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--end", type=float, default=time.time() + 7 * 86400, help="job expiry (epoch seconds)")
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--agenda-per", type=int, default=2)
    pl.add_argument("--score-per", type=int, default=6)
    pl.add_argument("--ia-chunk", type=int, default=10)
    pl.add_argument("--force", action="store_true")
    sub.add_parser("coordinator")
    w = sub.add_parser("gpu-worker")
    w.add_argument("--wid", required=True)
    w.add_argument("--url", required=True)
    i = sub.add_parser("ia-worker")
    i.add_argument("--wid", required=True)
    i.add_argument("--tags", default=None, help="only these chunk tags, comma-separated (default: all)")
    sub.add_parser("status")
    args = p.parse_args(argv)
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    run = Run(args.run, args.end)
    fn = {"plan": cmd_plan, "coordinator": cmd_coordinator, "gpu-worker": cmd_gpu_worker,
          "ia-worker": cmd_ia_worker, "status": cmd_status}[args.cmd]
    return fn(args, run)


if __name__ == "__main__":
    sys.exit(main())
