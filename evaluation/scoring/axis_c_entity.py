"""
Axis C — Entity fidelity (paired, object-centric).

Metrics
-------
- ``object_presence_f1`` : F1 between the object label sets of the original
  post-PNR window and the generated video, with explicit
  ``hallucination_rate`` (generated-only labels) and ``vanishing_rate``
  (original-only labels).
- ``geometric_agreement`` : per aligned frame and common label, bbox-center
  distance (normalised by image diagonal proxy) and scale drift
  |log(area_gen / area_orig)|.
- ``visibility_agreement`` : per-object visibility flag agreement on
  point-tracker tracks (re-keyed by bare label).
- ``material_agreement`` : fraction of matching material properties per
  common object.
- ``size_3d_agreement`` : min/max ratio of fused 3D OBB volumes per common
  label (boxer_3d_obbs).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from evaluation.scoring.alignment import pair_index_arrays
from evaluation.scoring.common import (
    bbox_area,
    bbox_center,
    bbox_iou,
    greedy_match,
    norm_label,
    rekey_by_label,
    safe_mean,
)
from evaluation.scoring.context import VideoPairContext

_MATERIAL_CATEGORICAL = ("rigidity", "transparency", "surface", "friction", "material_type")


def _labels_in_window(detector_data: Dict[str, Any], min_frame: int,
                      end_frame: int) -> Set[str]:
    labels: Set[str] = set()
    for k, dets in (detector_data.get("frame_detections", {}) or {}).items():
        try:
            fi = int(k)
        except (TypeError, ValueError):
            continue
        if fi < min_frame or fi >= end_frame:
            continue
        for det in dets or []:
            labels.add(norm_label(det.get("label", "")))
    labels.discard("")
    return labels


def _image_diag(detector_data: Dict[str, Any]) -> float:
    """Image-diagonal proxy from the largest observed bbox extent."""
    best = 0.0
    for dets in (detector_data.get("frame_detections", {}) or {}).values():
        for det in dets or []:
            bb = det.get("bbox_2d")
            if bb:
                best = max(best, float(bb[2]), float(bb[3]))
    return float(np.hypot(best, best)) if best > 0 else 1000.0


def _dets_by_class(dets: List[Dict[str, Any]]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = defaultdict(list)
    for i, det in enumerate(dets or []):
        lbl = norm_label(det.get("label", ""))
        if lbl and det.get("bbox_2d"):
            out[lbl].append(i)
    return out


def match_instances(
    orig_dets: List[Dict[str, Any]],
    gen_dets: List[Dict[str, Any]],
    min_iou: Optional[float] = 0.1,
    image_diag: Optional[float] = None,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """One-to-one instance matching within each semantic class.

    With ``min_iou`` set, instances are matched on bbox IoU (Hungarian via
    scipy when available, greedy fallback) and pairs below the floor are
    rejected. With ``min_iou=None``, matching minimises the normalised
    bbox-center distance instead (``image_diag`` required) so displaced
    but corresponding instances still pair up.

    Returns ``(matches, unmatched_orig, unmatched_gen)`` where matches are
    ``(orig_idx, gen_idx, iou)`` detection-list indices.
    """
    o_by = _dets_by_class(orig_dets)
    g_by = _dets_by_class(gen_dets)
    matches: List[Tuple[int, int, float]] = []
    unmatched_o: List[int] = []
    unmatched_g: List[int] = []
    for lbl in set(o_by) | set(g_by):
        oi = o_by.get(lbl, [])
        gi = g_by.get(lbl, [])
        if not oi or not gi:
            unmatched_o.extend(oi)
            unmatched_g.extend(gi)
            continue
        iou_mat = np.zeros((len(oi), len(gi)))
        for r, i in enumerate(oi):
            for c, j in enumerate(gi):
                iou_mat[r, c] = bbox_iou(
                    orig_dets[i]["bbox_2d"], gen_dets[j]["bbox_2d"]
                )
        if min_iou is not None:
            score, floor = iou_mat, float(min_iou)
        else:
            diag = float(image_diag or 1000.0)
            dist = np.zeros_like(iou_mat)
            for r, i in enumerate(oi):
                for c, j in enumerate(gi):
                    co = bbox_center(orig_dets[i]["bbox_2d"])
                    cg = bbox_center(gen_dets[j]["bbox_2d"])
                    dist[r, c] = np.hypot(co[0] - cg[0], co[1] - cg[1]) / diag
            score, floor = 1.0 - np.minimum(dist, 1.0), 1e-9
        try:
            from scipy.optimize import linear_sum_assignment  # noqa: PLC0415
            rows, cols = linear_sum_assignment(-score)
            pairs = [(int(r), int(c)) for r, c in zip(rows, cols)
                     if score[r, c] > floor]
        except ImportError:
            pairs = greedy_match(score, min_score=floor)
        used_r = {r for r, _ in pairs}
        used_c = {c for _, c in pairs}
        matches.extend(
            (oi[r], gi[c], float(iou_mat[r, c])) for r, c in pairs
        )
        unmatched_o.extend(oi[r] for r in range(len(oi)) if r not in used_r)
        unmatched_g.extend(gi[c] for c in range(len(gi)) if c not in used_c)
    return matches, unmatched_o, unmatched_g


def compute(ctx: VideoPairContext) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    orig_det = ctx.orig("object_detector")
    gen_det = ctx.gen("object_detector")

    # -- Presence / hallucination / vanishing --------------------------------
    # Windows follow the comparison mode: post-PNR original vs
    # post-context generated (future_only), or whole videos (full_video).
    gen_min = ctx.align.window_start_gen
    orig_labels = _labels_in_window(orig_det, *ctx.align.frame_bounds("orig"))
    gen_labels = _labels_in_window(gen_det, *ctx.align.frame_bounds("gen"))
    detector_available = all("frame_detections" in data and not data.get("error")
                             for data in (orig_det, gen_det))
    if not detector_available:
        metrics["object_presence_f1"] = {"score": None, "status": "missing",
                                           "reason": "detector extraction missing or failed"}
    elif orig_labels or gen_labels:
        inter = orig_labels & gen_labels
        precision = len(inter) / len(gen_labels) if gen_labels else 0.0
        recall = len(inter) / len(orig_labels) if orig_labels else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        metrics["object_presence_f1"] = {
            "score": f1,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "hallucination_rate": round(1.0 - precision, 4),
            "vanishing_rate": round(1.0 - recall, 4),
            "hallucinated": sorted(gen_labels - orig_labels),
            "vanished": sorted(orig_labels - gen_labels),
        }
    else:
        metrics["object_presence_f1"] = {"score": None, "reason": "no detections"}

    # -- Geometric agreement --------------------------------------------------
    center_norm = float(ctx.param("center_error_norm", 0.25))  # fraction of diag → score 0
    diag = ctx.image_diagonal("orig") or ctx.image_diagonal("gen")
    diag_source = "metadata" if diag else "bbox_proxy"
    if not diag:
        diag = _image_diag(orig_det)
    center_errs: List[float] = []
    scale_drifts: List[float] = []
    orig_fd = orig_det.get("frame_detections", {}) or {}
    gen_fd = gen_det.get("frame_detections", {}) or {}
    for o, g in ctx.align.pairs:
        od = orig_fd.get(str(o), []) or []
        gd = gen_fd.get(str(g), []) or []
        # Instance-aware pairing: within each class, match by nearest
        # center so repeated objects (cup_0, cup_1, two people) compare
        # against their true counterpart rather than the first detection.
        matched, _, _ = match_instances(od, gd, min_iou=None, image_diag=diag)
        for i, j, _iou in matched:
            bo, bg = od[i]["bbox_2d"], gd[j]["bbox_2d"]
            co, cg = bbox_center(bo), bbox_center(bg)
            center_errs.append(float(np.hypot(co[0] - cg[0], co[1] - cg[1])) / diag)
            ao, ag = bbox_area(bo), bbox_area(bg)
            if ao > 1 and ag > 1:
                scale_drifts.append(abs(float(np.log(ag / ao))))
    if center_errs:
        mean_err = float(np.mean(center_errs))
        mean_drift = float(np.mean(scale_drifts)) if scale_drifts else 0.0
        # exp(-err/norm) rather than a linear clamp: typical mean center
        # errors (~0.45 of the diagonal) sit past a 0.25 linear clamp,
        # which zeroed the term for ~95% of clips and left the metric a
        # near-constant. The exponential keeps orderings past the norm.
        metrics["geometric_agreement"] = {
            "score": 0.5 * float(np.exp(-mean_err / center_norm))
            + 0.5 * float(np.exp(-mean_drift)),
            "mean_center_error_frac": round(mean_err, 4),
            "mean_scale_drift_log": round(mean_drift, 4),
            "num_samples": len(center_errs),
            "diag_source": diag_source,
        }
    else:
        metrics["geometric_agreement"] = {"score": None, "reason": "no co-visible labels"}

    # -- Instance IoU + per-class count MAE -----------------------------------
    iou_floor = float(ctx.param("instance_iou_floor", 0.1))
    inst_ious: List[float] = []
    n_unmatched_o = 0
    n_unmatched_g = 0
    count_errs: List[float] = []
    covered_frames = 0
    for o, g in ctx.align.pairs:
        if str(o) not in orig_fd or str(g) not in gen_fd:
            continue
        covered_frames += 1
        od = orig_fd.get(str(o), []) or []
        gd = gen_fd.get(str(g), []) or []
        if not od and not gd:
            continue
        oc = Counter(
            norm_label(d.get("label", "")) for d in od if d.get("label")
        )
        gc = Counter(
            norm_label(d.get("label", "")) for d in gd if d.get("label")
        )
        for lbl in set(oc) | set(gc):
            count_errs.append(abs(oc.get(lbl, 0) - gc.get(lbl, 0)))
        matched, um_o, um_g = match_instances(od, gd, min_iou=iou_floor)
        inst_ious.extend(iou for _, _, iou in matched)
        n_unmatched_o += len(um_o)
        n_unmatched_g += len(um_g)
    metrics["instance_iou"] = {
        "score": (sum(inst_ious) / (len(inst_ious) + 0.5 * (n_unmatched_o + n_unmatched_g)))
        if len(inst_ious) + n_unmatched_o + n_unmatched_g else None,
        "matched_mean_iou": safe_mean(inst_ious),
        "evidence_coverage": covered_frames / max(1, len(ctx.align.pairs)),
        "num_matched": len(inst_ious),
        "num_unmatched_orig": n_unmatched_o,
        "num_unmatched_gen": n_unmatched_g,
    }
    if count_errs:
        count_mae = float(np.mean(count_errs))
        metrics["count_mae"] = {
            "score": float(np.exp(-count_mae)),
            "count_mae": round(count_mae, 4),
            "num_samples": len(count_errs),
        }
    else:
        metrics["count_mae"] = {"score": None, "reason": "no detections"}
    metrics["count_mae"]["evidence_coverage"] = covered_frames / max(1, len(ctx.align.pairs))

    # -- Visibility agreement (point tracker) --------------------------------
    orig_pt = rekey_by_label(ctx.orig("point_tracker").get("object_tracks", {}) or {})
    gen_pt = rekey_by_label(ctx.gen("point_tracker").get("object_tracks", {}) or {})
    vis_o_rows, vis_g_rows = pair_index_arrays(
        ctx.align,
        orig_interval=ctx.tool_interval("orig", "point_tracker"),
        gen_interval=ctx.tool_interval("gen", "point_tracker"),
    )
    vis_scores = []
    for lbl in set(orig_pt) & set(gen_pt):
        ov = np.array(orig_pt[lbl].get("visibility", []))
        gv = np.array(gen_pt[lbl].get("visibility", []))
        if ov.size == 0 or gv.size == 0:
            continue
        ov = ov.reshape(ov.shape[0], -1)  # (T,) -> (T, 1); (T, N) unchanged
        gv = gv.reshape(gv.shape[0], -1)
        n = min(ov.shape[1], gv.shape[1])
        if vis_o_rows.size:
            mask = (vis_o_rows < ov.shape[0]) & (vis_g_rows < gv.shape[0])
            o_rows, g_rows = vis_o_rows[mask], vis_g_rows[mask]
            if o_rows.size == 0:
                continue
            ov, gv = ov[o_rows][:, :n], gv[g_rows][:, :n]
        else:
            t = min(ov.shape[0], gv.shape[0])
            ov, gv = ov[:t, :n], gv[:t, :n]
        vis_scores.append(float(np.mean(ov.astype(bool) == gv.astype(bool))))
    metrics["visibility_agreement"] = {
        "score": safe_mean(vis_scores),
        "num_objects": len(vis_scores),
    }

    # -- Material agreement ----------------------------------------------------
    orig_mat = rekey_by_label(ctx.orig("material_classifier").get("object_materials", {}) or {})
    gen_mat = rekey_by_label(ctx.gen("material_classifier").get("object_materials", {}) or {})
    per_obj = []
    for lbl in set(orig_mat) & set(gen_mat):
        om, gm = orig_mat[lbl], gen_mat[lbl]
        checks, matches = 0, 0
        for prop in _MATERIAL_CATEGORICAL:
            if prop in om and prop in gm:
                checks += 1
                matches += int(str(om[prop]).lower() == str(gm[prop]).lower())
        ro, rg = om.get("restitution_estimate"), gm.get("restitution_estimate")
        if isinstance(ro, (int, float)) and isinstance(rg, (int, float)):
            checks += 1
            matches += int(abs(ro - rg) <= 0.2)
        if checks:
            per_obj.append(matches / checks)
    metrics["material_agreement"] = {
        "score": safe_mean(per_obj),
        "num_objects": len(per_obj),
    }

    # -- 3D size agreement (fused OBB volumes) ---------------------------------
    orig_obb = rekey_by_label(ctx.orig("boxer_3d_obbs").get("fused_obbs", {}) or {})
    gen_obb = rekey_by_label(ctx.gen("boxer_3d_obbs").get("fused_obbs", {}) or {})
    vol_scores = []
    for lbl in set(orig_obb) & set(gen_obb):
        eo = orig_obb[lbl].get("extents")
        eg = gen_obb[lbl].get("extents")
        if eo and eg:
            vo = float(np.prod(np.abs(eo)))
            vg = float(np.prod(np.abs(eg)))
            if vo > 1e-9 and vg > 1e-9:
                vol_scores.append(min(vo, vg) / max(vo, vg))
    metrics["size_3d_agreement"] = {
        "score": safe_mean(vol_scores),
        "num_objects": len(vol_scores),
    }

    complete_clips = all(ctx.align.frame_bounds(side) == (0, n) for side, n in
                         (("orig", ctx.align.orig_num_frames),
                          ("gen", ctx.align.gen_num_frames)))
    if not complete_clips:
        for name in ("material_agreement", "size_3d_agreement"):
            metrics[name]["whole_clip_score"] = metrics[name].get("score")
            metrics[name].update(score=None, status="missing",
                                 reason="whole-clip summary cannot be restricted to common window")

    return metrics
