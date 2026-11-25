"""Volumes, labels, prompts and clicks for the Medical-SAM3 path.

Volume convention (CVPR 2025 BiomedSegFM npz): ``imgs`` uint8 [D, H, W] (slices along axis 0), ``gts`` uint8 [D, H, W]
(0 = background, class ids as in the prompts), ``spacing`` = voxel size in NIfTI (x, y, z) order (stored as is; the
official scoring uses it in that order, see ``metrics.py``).

Modality presets (exactly the paper's data preparation, ``scripts/prepare_raos.py`` / ``scripts/prepare_mriseg.py``):
  ``ct_abdomen`` : clip to [-160, 240] HU (level 40, width 400), round((x + 160) / 400 * 255) -> uint8; the NIfTI array
                   (x, y, z) is transposed to (z, y, x) without reorientation (RAOS).
  ``mri``        : reorient to LPS, clip to the volume's [0.5, 99.5] percentiles, round(scaled * 255) -> uint8, transpose
                   to (z, y, x); spacing = voxel size along the reoriented axes (MRISegmenter).
Medical-SAM3 then uses each uint8 slice as it is (grey -> RGB, resized to 504 px by the model).
"""
import json
import os

import numpy as np

# ToothFairy2 (dental CBCT): the paper's 14 label groups (left/right merged, teeth by jaw and type; label 40 and
# anything else outside the groups -> background). Prompts: class_names.json of the shipped packs.
TOOTHFAIRY2_GROUPS = {1: [1], 2: [2], 3: [3, 4], 4: [5, 6], 5: [7], 6: [8, 9, 10], 7: [11, 12, 21, 22], 8: [13, 23],
                      9: [14, 15, 24, 25], 10: [16, 17, 18, 26, 27, 28], 11: [31, 32, 41, 42], 12: [33, 43],
                      13: [34, 35, 44, 45], 14: [36, 37, 38, 46, 47, 48]}

_ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "class_names.json")   # = assets/packs_medical/class_names.json
DATASET_KEYS = {"raos": "RAOS", "mrisegmenter": "MRISEG", "mriseg": "MRISEG", "toothfairy2": "ToothFairy2"}


def class_names(dataset):
    """{class id: prompt} used in the paper for RAOS / MRISegmenter / ToothFairy2 (first prompt per class)."""
    key = DATASET_KEYS.get(dataset.lower(), dataset)
    with open(_ASSETS) as f:
        d = json.load(f)
    return {int(k): v for k, v in d[key].items()}


def remap_groups(gts, groups):
    """GT relabelled to merged group ids (labels outside every group -> background)."""
    if not groups:
        return gts
    out = np.zeros_like(gts)
    for g, ids in groups.items():
        out[np.isin(gts, ids)] = g
    return out


def label_groups(dataset):
    return TOOTHFAIRY2_GROUPS if DATASET_KEYS.get(dataset.lower(), dataset) == "ToothFairy2" else None


# --------------------------------------------------------------------------------------------------------- volume I/O
def load_npz(path, gt_path=None):
    """(imgs, gts or None, spacing list) from a CVPR-style npz (gts from ``gt_path`` if the image npz has none)."""
    with np.load(path, allow_pickle=True) as z:
        imgs = z["imgs"]
        gts = z["gts"] if "gts" in z.files else None
        spacing = z["spacing"].tolist() if "spacing" in z.files else [1.0, 1.0, 1.0]
    if gts is None and gt_path is not None:
        with np.load(gt_path, allow_pickle=True) as z:
            gts = z["gts"]
    return imgs, gts, spacing


def save_npz(path, segs):
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, segs=segs)
    os.replace(tmp, path)


def preprocess(array_xyz, preset):
    """Intensity preset on a float array (any axis order) -> uint8 (same order). See the module docstring."""
    x = np.asarray(array_xyz, dtype=np.float32)
    if preset == "ct_abdomen":
        lo, hi = -160.0, 240.0
        return np.round((np.clip(x, lo, hi) - lo) / (hi - lo) * 255).astype(np.uint8)
    if preset == "mri":
        lo, hi = np.percentile(x, [0.5, 99.5])
        return np.round((np.clip(x, lo, hi) - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
    raise ValueError(f"unknown preset {preset!r} (ct_abdomen | mri)")


def load_nifti(image_path, label_path=None, preset="ct_abdomen", reorient=None, max_label=None):
    """NIfTI image (+ label) -> (imgs uint8 [z, y, x], gts uint8 or None, spacing (x, y, z)), as the paper's converters.
    reorient: None = preset default (ct_abdomen: no reorientation, as RAOS; mri: LPS, as MRISegmenter).
    max_label: labels < 0 or > max_label -> background (MRISegmenter: 33, dropping ribs / vertebrae 34-62)."""
    import nibabel as nib
    from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
    im = nib.load(image_path) if isinstance(image_path, (str, os.PathLike)) else image_path   # path or nibabel image
    lb = (nib.load(label_path) if isinstance(label_path, (str, os.PathLike)) else label_path) if label_path is not None \
        else None
    if reorient is None:
        reorient = preset == "mri"
    a = np.asarray(im.dataobj, dtype=np.float32)
    lab = np.asarray(lb.dataobj) if lb is not None else None
    if reorient:
        t = ornt_transform(io_orientation(im.affine), axcodes2ornt(("L", "P", "S")))
        a = apply_orientation(a, t)
        lab = apply_orientation(lab, t) if lab is not None else None
        aff = im.affine @ nib.orientations.inv_ornt_aff(t, im.shape[:3])
        spacing = np.sqrt((aff[:3, :3] ** 2).sum(0)).astype(np.float64)
    else:
        spacing = np.asarray(im.header.get_zooms()[:3], dtype=np.float64)
    imgs = preprocess(a, preset).transpose(2, 1, 0)
    if lab is not None and max_label is not None:
        lab = lab.astype(np.int32)
        lab[(lab < 0) | (lab > max_label)] = 0
    gts = None if lab is None else lab.astype(np.uint8).transpose(2, 1, 0)
    return imgs, gts, spacing.tolist()


# -------------------------------------------------------------------------------------------------- slices and clicks
def class_slices(gts, c):
    return np.flatnonzero((gts == c).any(axis=(1, 2)))


def middle_slices(gts, class_ids):
    """{class: zs[len(zs) // 2]} on the slices containing the class (the paper's support slice)."""
    out = {}
    for c in class_ids:
        zs = class_slices(gts, c)
        if len(zs):
            out[c] = int(zs[len(zs) // 2])
    return out


def clicks_for(gts, class_ids, seed=0):
    """One random positive click per (class, slice containing it): {(c, z): (x, y)}. One RandomState(seed) draws over
    classes in the given order, slices ascending (identical to the research code; the middle-slice click of a class
    therefore depends on all earlier draws)."""
    rng = np.random.RandomState(seed)
    out = {}
    for c in class_ids:
        for z in class_slices(gts, c):
            ys, xs = np.nonzero(gts[z] == c)
            i = rng.randint(len(ys))
            out[(c, int(z))] = (float(xs[i]), float(ys[i]))
    return out


def middle_clicks(gts, class_ids, seed=0):
    ck = clicks_for(gts, class_ids, seed)
    mid = middle_slices(gts, class_ids)
    return {(c, z): p for (c, z), p in ck.items() if mid.get(c) == z}


SUPPORT_SLICES = ("middle", "three", "all")


def support_clicks(gts, class_ids, seed=0, slices="middle"):
    """Support (class, slice) pairs with their seeded click: ``slices`` = "middle" (the paper: ``middle_clicks``),
    "three" (the slices at 25 / 50 / 75 % of the class's z-extent, ``zs[n // 4], zs[n // 2], zs[3 * n // 4]``; the
    middle one is the paper's), or "all" (every slice containing the class). Clicks always come from ``clicks_for``
    (one RandomState over all slices), so a slice gets the same click under every option."""
    if slices == "middle":
        return middle_clicks(gts, class_ids, seed)
    if slices not in SUPPORT_SLICES:
        raise ValueError(f"slices must be one of {SUPPORT_SLICES}")
    ck = clicks_for(gts, class_ids, seed)
    if slices == "all":
        return ck
    keep = {}
    for c in class_ids:
        zs = class_slices(gts, c)
        n = len(zs)
        if n:
            keep[c] = {int(zs[n // 4]), int(zs[n // 2]), int(zs[3 * n // 4])}
    return {(c, z): p for (c, z), p in ck.items() if z in keep.get(c, ())}
