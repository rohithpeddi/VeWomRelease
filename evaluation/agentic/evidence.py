"""
Evidence ids, A/B blinding, evidence frames and frame sources for the
Verifier (§3.2; review finding 6).

Every distilled fact becomes an ``EvidenceRecord`` with a stable eid
``{side}:{tool}:{objects}:t={t:.2f}``. Frames shown to the Verifier get
their own records (``orig:frame:global:t=…``) so they can be cited. Stage
1 sees a blinded copy (``A:…`` / ``B:…``, ``side`` withheld); the
Controller keeps the mapping and applies it to the parsed output before
storage. The frame grid is rendered in the SAME A/B order as the facts.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

DISPLAY_ORDERS = ("gen_left", "orig_left")


@dataclass
class EvidenceRecord:
    eid: str
    side: str                       # orig | gen
    tool: str
    objects: List[str] = field(default_factory=list)
    t_s: Optional[float] = None
    value: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def blinded(self, letter: str) -> "EvidenceRecord":
        _, _, rest = self.eid.partition(":")
        return EvidenceRecord(eid=f"{letter}:{rest}", side="", tool=self.tool,
                              objects=list(self.objects), t_s=self.t_s, value=self.value)

    def render(self) -> str:
        val = self.value if isinstance(self.value, str) else json.dumps(self.value, default=str)
        return f"[{self.eid}] {val}"


def make_eid(side: str, tool: str, objects: Sequence[str], t_s: Optional[float]) -> str:
    objs = "__".join(str(o) for o in objects) if objects else "global"
    t = "t=all" if t_s is None else f"t={float(t_s):.2f}"
    return f"{side}:{tool}:{objs}:{t}"


def record(side: str, tool: str, objects: Sequence[str], t_s: Optional[float], value: Any) -> EvidenceRecord:
    return EvidenceRecord(eid=make_eid(side, tool, objects, t_s), side=side, tool=tool,
                          objects=list(objects), t_s=t_s, value=value)


def records_from_summary(side: str, tool: str, summary: Any, fps: float = 0.0,
                         pnr_frame: int = 0, max_records: int = 40) -> List[EvidenceRecord]:
    """Best-effort flattening of a distilled tool summary into evidence records."""
    out: List[EvidenceRecord] = []

    def _t(frame: Any) -> Optional[float]:
        try:
            return (int(frame) - pnr_frame) / fps if fps > 0 else float(frame)
        except (TypeError, ValueError):
            return None

    if isinstance(summary, dict):
        for key, val in summary.items():
            if len(out) >= max_records:
                break
            if isinstance(val, dict) and str(key).lstrip("-").isdigit():
                for obj, v in val.items():
                    objs = str(obj).split("__") if "__" in str(obj) else [str(obj)]
                    out.append(record(side, tool, objs, _t(key), v))
            elif isinstance(val, list) and str(key).lstrip("-").isdigit():
                for v in val:
                    objs = [str(v.get("label", "?"))] if isinstance(v, dict) else []
                    out.append(record(side, tool, objs, _t(key), v))
            elif isinstance(val, (list, dict)) and key in ("at_decision_point", "new_in_window", "lost_in_window"):
                items = val.items() if isinstance(val, dict) else enumerate(val)
                for k2, v2 in items:
                    objs = str(k2).split("__") if isinstance(k2, str) and "__" in k2 else (
                        [str(v2.get("label"))] if isinstance(v2, dict) and v2.get("label") else [])
                    out.append(record(side, tool, objs, None, {key: v2}))
            else:
                out.append(record(side, tool, [str(key)], None, val))
    elif isinstance(summary, list):
        for i, v in enumerate(summary[:max_records]):
            objs = [str(v.get("label"))] if isinstance(v, dict) and v.get("label") else []
            out.append(record(side, tool, objs, _t(v.get("frame")) if isinstance(v, dict) else None, v))
    else:
        out.append(record(side, tool, [], None, summary))
    return out[:max_records]


def _relations_at(tool: str, data: Dict[str, Any], frame: int) -> Set[Tuple[str, str, str]]:
    """(subject, relation, object) triples held at one frame of a frame-keyed relation cache."""
    out: Set[Tuple[str, str, str]] = set()
    if tool in ("scene_graph_builder", "scene_graph_builder_vlm"):
        g = (data.get("frame_graphs") or {}).get(str(frame)) or {}
        for e in g.get("edges") or []:
            if not isinstance(e, dict):
                continue
            s, p, o = e.get("source_label") or e.get("source"), e.get("relation") or e.get("type"), e.get("target_label") or e.get("target")
            if s and p and o:
                out.add((str(s).lower(), str(p).lower(), str(o).lower()))
    elif tool == "spatial_relation":
        rels = (data.get("frame_relations") or {}).get(str(frame)) or {}
        if isinstance(rels, dict):
            for pair, code in rels.items():
                if code == "DC" or "__" not in str(pair):
                    continue
                a, b = str(pair).split("__", 1)
                out.add((a.lower(), str(code), b.lower()))
    return out


def relation_timeline_records(side: str, tool: str, data: Dict[str, Any], frames: Sequence[int],
                              fps: float = 0.0, pnr_frame: int = 0, max_records: int = 40) -> List[EvidenceRecord]:
    """One record per relation with the spans (seconds after the PNR) over which it held.

    The anticipation summariser returns a decision-point STATE (the latest requested frame); a
    tempo-free semantic comparison (§5.6.1) needs every relation the future ever showed, with
    when it held, so the Verifier reads the same evidence the set metrics score. Spans are
    built over the SAMPLED frames: a relation seen at consecutive sampled frames is one span.
    """
    frames = sorted({int(f) for f in frames})
    if not frames or not data:
        return []

    def _t(f: int) -> float:
        return round((f - pnr_frame) / fps, 2) if fps > 0 else float(f)

    spans: Dict[Tuple[str, str, str], List[List[float]]] = {}
    open_at: Dict[Tuple[str, str, str], float] = {}
    prev: Set[Tuple[str, str, str]] = set()
    last_seen: Dict[Tuple[str, str, str], float] = {}
    for f in frames:
        cur = _relations_at(tool, data, f)
        for rel in cur - prev:
            open_at[rel] = _t(f)
        for rel in cur:
            last_seen[rel] = _t(f)
        for rel in prev - cur:
            spans.setdefault(rel, []).append([open_at.pop(rel), last_seen[rel]])
        prev = cur
    for rel, t0 in open_at.items():
        spans.setdefault(rel, []).append([t0, last_seen[rel]])
    out: List[EvidenceRecord] = []
    for rel, ss in sorted(spans.items(), key=lambda kv: (kv[1][0][0], kv[0])):
        s, p, o = rel
        out.append(record(side, tool, [s, o], ss[0][0],
                          {"relation": p, "holds_s": ss, "sampled_frames": len(frames),
                           "note": f"{s} {p} {o} from {ss[0][0]:.2f}s to {ss[-1][1]:.2f}s after the PNR"
                                   + (f" ({len(ss)} spans)" if len(ss) > 1 else "")}))
    if len(out) > max_records:
        out = out[:max_records]
    return out


def global_cache_records(side: str, tool: str, data: Dict[str, Any]) -> List[EvidenceRecord]:
    """Scalar records for caches without per-object structure (vbench, pixel, clip, vjepa)."""
    if not data:
        return [record(side, tool, [], None, "cache missing")]
    out: List[EvidenceRecord] = []
    if tool in ("vbench",) or tool.startswith("vbench_"):
        scores = data.get("scores") if isinstance(data.get("scores"), dict) else data
        for k, v in list(scores.items())[:20]:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append(record(side, tool, [str(k)], None, round(float(v), 4)))
    elif tool == "pixel_metrics":
        for k in ("lpips_future_mean", "ssim_future_mean", "num_pairs"):
            if data.get(k) is not None:
                out.append(record(side, tool, [k], None, data[k]))
        b = data.get("boundary") or {}
        for k, v in b.items():
            out.append(record(side, tool, ["boundary", str(k)], None, v))
    elif tool in ("clip_extractor", "vjepa2_extractor"):
        out.append(record(side, tool, [], None, {"num_frames": data.get("num_frames"),
                                                 "frame_interval": data.get("frame_interval"),
                                                 "window_stride_s": data.get("window_stride_s")}))
    else:
        out.append(record(side, tool, [], None, {k: v for k, v in list(data.items())[:10]
                                                 if isinstance(v, (int, float, str))}))
    return out


def frame_records(side: str, frames: Sequence[int], fps: float, pnr_frame: int) -> List[EvidenceRecord]:
    """One citable record per frame shown to the Verifier."""
    out = []
    for f in frames:
        t = (int(f) - pnr_frame) / fps if fps > 0 else None
        out.append(record(side, "frame", [], t, f"frame {int(f)} shown"))
    return out


# --------------------------------------------------------------------------
# Blinding
# --------------------------------------------------------------------------


def random_display_order(rng: Optional[random.Random] = None) -> str:
    rng = rng or random.Random()
    return rng.choice(DISPLAY_ORDERS)


def blind(records_orig: Iterable[EvidenceRecord], records_gen: Iterable[EvidenceRecord],
          display_order: str) -> Tuple[List[EvidenceRecord], List[EvidenceRecord], Dict[str, str]]:
    """Return (records A, records B, blinded eid -> real eid)."""
    if display_order not in DISPLAY_ORDERS:
        raise ValueError(f"display_order must be one of {DISPLAY_ORDERS}")
    a_src, b_src = (records_gen, records_orig) if display_order == "gen_left" else (records_orig, records_gen)
    mapping: Dict[str, str] = {}
    a_out, b_out = [], []
    for letter, src, dst in (("A", a_src, a_out), ("B", b_src, b_out)):
        for r in src:
            br = r.blinded(letter)
            mapping[br.eid] = r.eid
            dst.append(br)
    return a_out, b_out, mapping


def unblind(cites: Iterable[str], mapping: Dict[str, str]) -> List[str]:
    return [mapping.get(c, c) for c in cites]


def shown_eids(*record_lists: Iterable[EvidenceRecord]) -> Set[str]:
    return {r.eid for lst in record_lists for r in lst}


def render_records(records: Iterable[EvidenceRecord], max_chars: int = 4000) -> str:
    lines = [r.render() for r in records]
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 15] + "\n…[truncated]"
    return text


# --------------------------------------------------------------------------
# Frame sources and evidence grids
# --------------------------------------------------------------------------


class FrameSource:
    """Returns image paths for (side, native frame index); None when unavailable."""

    def frame(self, side: str, frame_index: int) -> Optional[Path]:  # pragma: no cover - interface
        return None

    @property
    def available(self) -> bool:
        return False


class VideoFrameSource(FrameSource):
    """Extract frames from the two mp4 files with OpenCV into a cache directory.

    Frames are decoded SEQUENTIALLY (grab up to the index, then read), never by seeking:
    ``CAP_PROP_POS_FRAMES`` seeks trust the container's frame count, which variable-frame-rate
    originals over-report, and past a point every seek silently fails — on OOPS 6369 only 73 of
    the original's 120 frames could be served that way, so no evidence grid showed the end of the
    original (fourteenth review). A request for an earlier frame reopens the file.
    """

    def __init__(self, orig_video: Optional[Path], gen_video: Optional[Path], out_dir: Path):
        self.paths = {"orig": Path(orig_video) if orig_video else None, "gen": Path(gen_video) if gen_video else None}
        self.out_dir = Path(out_dir)
        self._caps: Dict[str, Any] = {}
        self._pos: Dict[str, int] = {}          # index of the next frame the capture will deliver
        self._last: Dict[str, int] = {}         # largest index known to decode (-1: none), per side

    @property
    def available(self) -> bool:
        return all(p is not None and p.exists() for p in self.paths.values())

    def _open(self, side: str):
        import cv2  # noqa: WPS433

        cap = cv2.VideoCapture(str(self.paths[side]))
        self._caps[side], self._pos[side] = cap, 0
        return cap

    def frame(self, side: str, frame_index: int) -> Optional[Path]:
        video = self.paths.get(side)
        if video is None or not video.exists():
            return None
        frame_index = int(frame_index)
        out = self.out_dir / side / f"{frame_index:06d}.jpg"
        if out.exists():
            return out
        if frame_index > self._last.get(side, 10 ** 9):
            return None                                   # known to be past the decodable end
        try:
            import cv2  # noqa: WPS433
        except ImportError:
            return None
        cap = self._caps.get(side)
        if cap is None or frame_index < self._pos.get(side, 0):
            cap = self._open(side)
        pos = self._pos[side]
        while pos < frame_index:
            if not cap.grab():
                self._last[side] = pos - 1
                self._pos[side] = pos
                return None
            pos += 1
        ok, img = cap.read()
        if not ok or img is None:
            self._last[side] = pos - 1
            self._pos[side] = pos
            return None
        self._pos[side] = pos + 1
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
        return out

    def last_decodable(self, side: str, hi: int) -> int:
        """The largest index <= ``hi`` that decodes, found by ONE forward pass of grabs."""
        if side in self._last and self._last[side] < hi:
            return self._last[side]
        video = self.paths.get(side)
        if video is None or not video.exists():
            return -1
        try:
            import cv2  # noqa: WPS433
        except ImportError:
            return -1
        cap = cv2.VideoCapture(str(video))
        n = 0
        try:
            while n <= hi and cap.grab():
                n += 1
        finally:
            cap.release()
        if n <= hi:
            self._last[side] = n - 1
        return min(hi, n - 1)


def max_decodable(source: FrameSource, side: str, hi: int, lo: int = 0) -> int:
    """The largest frame index <= ``hi`` the source can serve (binary search; -1 when none).
    VFR-truncated files decode fewer frames than their caches claim (§5.8: ``frames_unavailable``)."""
    if hi < lo:
        return -1
    if hasattr(source, "last_decodable"):
        return int(source.last_decodable(side, hi))     # one forward pass; no seeking
    if source.frame(side, hi) is not None:
        return hi
    a, b = lo, hi                                       # invariant: b undecodable
    if source.frame(side, a) is None:
        return -1
    while b - a > 1:
        m = (a + b) // 2
        if source.frame(side, m) is not None:
            a = m
        else:
            b = m
    return a


def actor_box(tracker: Dict[str, Any], labels: Sequence[str], frame: int, tol: int = 3,
              track_id: Optional[str] = None) -> Optional[List[float]]:
    """The focal actor's box at (or within ``tol`` frames of) ``frame``; None when it is not visible.

    With ``track_id`` — the frozen actor of §5a.2 on the original, its match on the candidate — the
    crop follows THAT object.  Without one it falls back to the largest box of a focal class, which
    is the heuristic §5a.2 exists to replace: on a crowd it picks a different person on each side,
    and the Verifier then compares two strangers.
    """
    from evaluation.scoring.common import canonical_label

    want = {canonical_label(l) for l in labels if l}
    best, best_area = None, 0.0
    for tid, tr in (tracker.get("tracks") or {}).items():
        if not isinstance(tr, dict):
            continue
        if track_id is not None:
            if str(tid) != str(track_id):
                continue
        elif canonical_label(str(tr.get("label") or tid)) not in want:
            continue
        for pt in tr.get("trajectory") or []:
            if not isinstance(pt, dict) or not pt.get("visible", True) or pt.get("bbox") is None:
                continue
            f = pt.get("frame")
            if not isinstance(f, (int, float)) or abs(int(f) - frame) > tol:
                continue
            b = [float(x) for x in pt["bbox"][:4]]
            area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            if area > best_area:
                best, best_area = b, area
    return best


def evidence_grid_with_crops(rows: Sequence[Tuple[Path, Optional[Sequence[float]], Path, Optional[Sequence[float]]]],
                             display_order: str, out_path: Path, cache_wh: Dict[str, Tuple[float, float]],
                             tile: int = 320, pad: float = 0.15) -> Optional[Path]:
    """Like ``evidence_grid`` with an actor crop beside each frame: per row, side A frame, side A
    crop, side B frame, side B crop. Boxes are in the cache's pixel space (``cache_wh`` per side)
    and are scaled to the frame image; a missing box gives a grey tile."""
    try:
        from PIL import Image  # noqa: WPS433
    except ImportError:
        return None
    if not rows:
        return None

    def _crop(img: "Image.Image", box: Optional[Sequence[float]], side: str) -> "Image.Image":
        if box is None:
            return Image.new("RGB", (tile, tile), (64, 64, 64))
        cw, ch = cache_wh.get(side) or (img.width, img.height)
        sx, sy = img.width / max(1.0, float(cw)), img.height / max(1.0, float(ch))
        x0, y0, x1, y1 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
        w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
        x0, y0 = max(0.0, x0 - pad * w), max(0.0, y0 - pad * h)
        x1, y1 = min(img.width, x1 + pad * w), min(img.height, y1 + pad * h)
        c = img.crop((int(x0), int(y0), max(int(x0) + 1, int(x1)), max(int(y0) + 1, int(y1))))
        c.thumbnail((tile, tile))
        return c

    out_rows = []
    for orig_p, orig_box, gen_p, gen_box in rows:
        try:
            oi, gi = Image.open(orig_p).convert("RGB"), Image.open(gen_p).convert("RGB")
        except (OSError, ValueError):
            continue
        oc, gc = _crop(oi, orig_box, "orig"), _crop(gi, gen_box, "gen")
        oi.thumbnail((tile, tile)); gi.thumbnail((tile, tile))
        tiles = [gi, gc, oi, oc] if display_order == "gen_left" else [oi, oc, gi, gc]
        out_rows.append(tiles)
    if not out_rows:
        return None
    h = sum(max(t.height for t in r) for r in out_rows)
    canvas = Image.new("RGB", (4 * tile, h), (0, 0, 0))
    y = 0
    for r in out_rows:
        for i, t in enumerate(r):
            canvas.paste(t, (i * tile, y))
        y += max(t.height for t in r)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def sample_pairs(pairs: Sequence[Tuple[int, int]], n: int) -> List[Tuple[int, int]]:
    """Evenly spaced aligned pairs (at most n)."""
    if not pairs or n <= 0:
        return []
    if len(pairs) <= n:
        return list(pairs)
    idx = [round(i * (len(pairs) - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
    seen, out = set(), []
    for i in idx:
        if i not in seen:
            seen.add(i); out.append(pairs[i])
    return out


def evidence_grid(frame_pairs: Sequence[Tuple[Path, Path]], display_order: str, out_path: Path,
                  tile: int = 320) -> Optional[Path]:
    """Render aligned (orig, gen) frame pairs as one image: left column = side A, right = side B."""
    try:
        from PIL import Image  # noqa: WPS433
    except ImportError:
        return None
    if not frame_pairs:
        return None
    rows = []
    for orig_p, gen_p in frame_pairs:
        left, right = (gen_p, orig_p) if display_order == "gen_left" else (orig_p, gen_p)
        try:
            li = Image.open(left).convert("RGB"); ri = Image.open(right).convert("RGB")
        except (OSError, ValueError):
            continue
        li.thumbnail((tile, tile)); ri.thumbnail((tile, tile))
        rows.append((li, ri))
    if not rows:
        return None
    h = sum(max(l.height, r.height) for l, r in rows)
    canvas = Image.new("RGB", (2 * tile, h), (0, 0, 0))
    y = 0
    for l, r in rows:
        canvas.paste(l, (0, y)); canvas.paste(r, (tile, y))
        y += max(l.height, r.height)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
