"""Official-style 3D scoring (DSC, NSD) as used for the paper's medical tables.

Port of the research scorer (``scripts/eval_medical.py inference.method=precomputed`` -> ``per_class_metrics``), which
follows the CVPR 2025 BiomedSegFM evaluation (``CVPR25_text_eval.py``: Dice per label, NSD at 2 mm tolerance with the
surface-distance code in ``surface_distance.py``):

  * axis     : the slicing axis is moved to dim 0 with BiomedParse's ``get_axis`` rule (shape-based) for image, GT and
               prediction; the spacing list is permuted the same way. Spacing is used in the order stored in the npz
               (CVPR files: NIfTI (x, y, z) zooms while arrays are (z, y, x); this is how the official evaluation reads
               them, and how every paper number was computed).
  * per class: for EVERY class id of the prompt list (not only those present):
               GT present            -> DSC = Dice, NSD = surface Dice @ 2 mm (0 if nothing predicted);
               GT absent, predicted  -> DSC = 0, NSD = undefined (None);
               GT absent, not pred.  -> both undefined (None).
               Values are rounded to 4 decimals (as stored in the results json).
  * summary  : mean over all defined (volume, class) values ("per_class" aggregation of the paper's tables).
The case-level ``DSC``/``NSD`` of the official script (mean over GT-present labels, absent-but-predicted ignored) is
also reported per volume (``global``).
"""
import json
import math
import os

import numpy as np

from .surface_distance import compute_surface_dice_at_tolerance, compute_surface_distances


def get_axis(shape):
    """BiomedParse ``utils.get_axis``: slicing axis of a 3D volume from its shape."""
    diff_ratio = [2 * abs(shape[1] - shape[2]) / (shape[1] + shape[2]),
                  2 * abs(shape[0] - shape[2]) / (shape[0] + shape[2]),
                  2 * abs(shape[0] - shape[1]) / (shape[0] + shape[1])]
    if diff_ratio[0] < 0.5:
        return 0
    return int(np.argmin(shape))


def align(imgs_shape, vol, spacing=None):
    axis = get_axis(imgs_shape)
    out = np.moveaxis(vol, axis, 0)
    if spacing is not None:
        spacing = list(spacing)
        spacing = [spacing[axis]] + [s for i, s in enumerate(spacing) if i != axis]
    return out, spacing


def dice(gt, pred):
    s = gt.sum() + pred.sum()
    if s == 0:
        return np.nan
    return 2 * (gt & pred).sum() / s


def nsd(gt, pred, spacing, tolerance=2.0):
    if gt.sum() > 0 and pred.sum() > 0:
        return compute_surface_dice_at_tolerance(compute_surface_distances(gt, pred, spacing_mm=spacing), tolerance)
    return 0.0 if gt.sum() > 0 else np.nan


def _r(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) or np.isnan(x) else round(float(x), 4)


def score_volume(seg, gts, spacing, class_names, imgs_shape=None, tolerance=2.0):
    """Per-class DSC / NSD of one volume. seg, gts: label volumes in the image geometry; class_names {id: name}.
    Returns {"per_class": {name: {"class_id", "DSC", "NSD"}}, "global": {"DSC", "NSD"}}."""
    if seg.shape != gts.shape:
        raise ValueError(f"prediction {seg.shape} vs GT {gts.shape}")
    shape = imgs_shape or gts.shape
    g, sp = align(shape, gts, spacing)
    s, _ = align(shape, seg)
    g, s = g.astype(np.int64), s.astype(np.int64)
    per = {}
    for cid, name in class_names.items():
        gc, pc = g == cid, s == cid
        per[name] = {"class_id": int(cid), "DSC": _r(dice(gc, pc)), "NSD": _r(nsd(gc, pc, sp, tolerance))}
    present = set(np.unique(g)[1:].tolist()) & set(int(c) for c in class_names)
    dl = [dice(g == i, s == i) for i in present]
    nl = [compute_surface_dice_at_tolerance(compute_surface_distances(g == i, s == i, spacing_mm=sp), tolerance)
          for i in present]
    glob = {"DSC": _r(np.nanmean(dl)) if dl else None, "NSD": _r(np.nanmean(nl)) if nl else None}
    return {"per_class": per, "global": glob}


def summarize(results):
    """results: {case: score_volume(...)} -> {"DSC", "NSD", "n_cases", "per_class_mean": {name: {"DSC", "NSD"}}}."""
    vals = {"DSC": [], "NSD": []}
    by_class = {}
    for r in results.values():
        for name, m in r["per_class"].items():
            for k in ("DSC", "NSD"):
                if m[k] is not None:
                    vals[k].append(m[k])
                    by_class.setdefault(name, {"DSC": [], "NSD": []})[k].append(m[k])
    mean = lambda x: float(np.mean(x)) if x else None   # noqa: E731
    return {"DSC": mean(vals["DSC"]), "NSD": mean(vals["NSD"]), "n_cases": len(results),
            "per_class_mean": {n: {k: mean(v[k]) for k in v} for n, v in by_class.items()}}


def load_results_json(path):
    """Results json of the research scorer (``<dataset>_results.json``) -> {case: {"per_class": {name: {...}}}}."""
    with open(path) as f:
        cases = json.load(f)["cases_results"]
    out = {}
    for case, r in cases.items():
        out[case] = {"per_class": {n: {"class_id": c.get("class_id"), "DSC": c["metrics"]["DSC"], "NSD": c["metrics"]["NSD"]}
                                   for n, c in r["per_class_metrics"].items()},
                     "global": {k: r["global_metrics"].get(k) for k in ("DSC", "NSD")}}
    return out


def write_results_json(path, results, modality="", class_names=None):
    """Same layout as the research scorer's json (cases_results -> per_class_metrics -> metrics)."""
    data = {"modality": modality, "cases_num": len(results), "cases_results": {}}
    for case, r in results.items():
        data["cases_results"][case] = {
            "classes_present": [m["class_id"] for m in r["per_class"].values()],
            "global_metrics": dict(r["global"]),
            "per_class_metrics": {n: {"class_id": m["class_id"], "metrics": {"DSC": m["DSC"], "NSD": m["NSD"]}}
                                  for n, m in r["per_class"].items()}}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
