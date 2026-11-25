"""MoCA-Mask helpers for examples/moca_example.py and the demo: data layout, the paper's support frames, SAM3's default
output as a soft map (the paper's prediction PNGs), and the paper's scoring (SLT-Net video-average protocol).

No torch at import time: the scoring part (``score_dir``) also runs in a separate environment that has only numpy, Pillow
and (optionally) py_sod_metrics (``pip install pysodmetrics``; it pulls opencv-python-headless, scikit-image, scikit-learn).

Data layout (docs/DATA.md): the official MoCA-Mask zip of SLT-Net unpacked so that
    <root>/TrainDataset_per_sq/<video>/{Imgs/<frame>.jpg, GT/<frame>.png}     71 training videos
    <root>/TestDataset_per_sq/<video>/{Imgs/<frame>.jpg, GT/<frame>.png}      16 test videos, 745 annotated frames
"""
import glob
import os

import numpy as np
from PIL import Image

PROMPT = "animal"
DEFAULT_ROOT = os.path.join("data", "moca", "MoCA_Video")


def resolve_root(root):
    """Accept the MoCA_Video folder itself or a folder that contains it."""
    root = os.path.expanduser(root)
    if os.path.isdir(os.path.join(root, "MoCA_Video", "TestDataset_per_sq")):
        root = os.path.join(root, "MoCA_Video")
    if not os.path.isdir(os.path.join(root, "TestDataset_per_sq")):
        raise SystemExit(f"{root}: no TestDataset_per_sq/ - pass --moca_root (or CMAS_MOCA_ROOT) pointing to the unpacked "
                         "MoCA_Video folder of the official MoCA-Mask zip (docs/DATA.md)")
    return root


def frame_image(root, split, video, gt_path):
    """Image file of an annotated frame (same stem as its GT png)."""
    stem = os.path.splitext(os.path.basename(gt_path))[0]
    hits = sorted(glob.glob(os.path.join(root, split, video, "Imgs", stem + ".*")))
    if not hits:
        raise SystemExit(f"no image for {gt_path}")
    return hits[0]


def train_pairs(root, k=5, seed=42):
    """The paper's support frames: the first k videos of the seed-42 permutation of TrainDataset_per_sq (sorted names),
    the middle annotated frame of each (= the research code's moca_steer.train_pairs). [(video, image path, gt path)]."""
    split = "TrainDataset_per_sq"
    seqs = sorted(os.listdir(os.path.join(root, split)))
    order = np.random.RandomState(seed).permutation(len(seqs))
    out = []
    for i in order[:k]:
        s = seqs[i]
        gts = sorted(glob.glob(os.path.join(root, split, s, "GT", "*.png")))
        g = gts[len(gts) // 2]
        out.append((s, frame_image(root, split, s, g), g))
    return out


def test_frames(root, videos=None):
    """{video: [(frame stem, image path, gt path)]} of the annotated test frames (sorted)."""
    split = "TestDataset_per_sq"
    vids = sorted(os.listdir(os.path.join(root, split)))
    if videos:
        missing = [v for v in videos if v not in vids]
        if missing:
            raise SystemExit(f"unknown test videos {missing}; available: {vids}")
        vids = [v for v in vids if v in videos]
    out = {}
    for v in vids:
        gts = sorted(glob.glob(os.path.join(root, split, v, "GT", "*.png")))
        out[v] = [(os.path.splitext(os.path.basename(g))[0], frame_image(root, split, v, g), g) for g in gts]
    return out


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def load_gt(path, size=None):
    """GT png -> bool (> 127, as the paper's scorer); resized (nearest) to size=(w, h) if given and different."""
    g = Image.open(path).convert("L")
    if size is not None and g.size != tuple(size):
        g = g.resize(tuple(size), Image.NEAREST)
    return np.asarray(g) > 127


# ---------------------------------------------------------------------------------------------------- predictions
def soft_default_map(sam, out, state):
    """SAM3's default output as a probability map: pixel-wise max of the mask probabilities of the instances with score
    > 0.5 (0 where there is none). Thresholding it at 0.5 gives exactly ``Prediction.mask``. This is the map the paper
    saved (as uint8, ``to_uint8``) and scored with the SOD metrics."""
    import torch
    import torch.nn.functional as F
    sc = sam.scores(out)[0]
    keep = sc > sam.score_threshold
    h, w = state["original_height"], state["original_width"]
    if not keep.any():
        return torch.zeros(h, w, device=sc.device)
    probs = F.interpolate(out["pred_masks"][0][keep].unsqueeze(1), (h, w), mode="bilinear", align_corners=False).sigmoid()
    return probs[:, 0].float().amax(0)


def to_uint8(prob):
    """The research code's PNG encoding: (clip(p, 0, 1) * 255) truncated to uint8 (so > 127 means p >= 128/255)."""
    return (np.clip(prob, 0, 1) * 255).astype(np.uint8)


def run_frame(sam, image, prompt, steerer=None, state=None):
    """Text-only (or steered) SAM3 on one frame -> (Prediction, soft map float32 numpy)."""
    import contextlib
    import torch
    state = state if state is not None else sam.encode(image)
    ctx = steerer.on(prompt) if steerer is not None else contextlib.nullcontext()
    with ctx, torch.inference_mode():
        out = sam.ground(state, prompt)
        pred = sam.postprocess(out, state)
        soft = soft_default_map(sam, out, state).cpu().numpy()
    return pred, soft


# ---------------------------------------------------------------------------------------------------- scoring
def dice(pred, gt):
    """Binary Dice; 1.0 if both are empty (the paper's Dice@0.5 rule)."""
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    tot = int(pred.sum()) + int(gt.sum())
    return float(2 * int((pred & gt).sum()) / tot) if tot else 1.0


def video_average(per_frame):
    """per_frame: {video: [value per frame]} -> (mean over videos of the per-video means, {video: mean})."""
    per_video = {v: float(np.mean(x)) for v, x in per_frame.items() if len(x)}
    return float(np.mean(list(per_video.values()))) if per_video else float("nan"), per_video


def sod_available():
    try:
        import py_sod_metrics  # noqa: F401
        return True
    except ImportError:
        return False


def sod_scores(pairs):
    """S_alpha, F_beta^w, E_phi (mean curve), MAE, mDice / mIoU (mean over 256 thresholds) of [(pred uint8, gt uint8)] with
    py_sod_metrics, as the paper's scripts/moca_score.py. None if py_sod_metrics is not installed."""
    try:
        import py_sod_metrics as M
    except ImportError:
        return None
    S, WF, E, MAE = M.Smeasure(), M.WeightedFmeasure(), M.Emeasure(), M.MAE()
    FV = M.FmeasureV2(metric_handlers={"dice": M.DICEHandler(with_dynamic=True, with_adaptive=False),
                                       "iou": M.IOUHandler(with_dynamic=True, with_adaptive=False)})
    for pr, gt in pairs:
        for m in (S, WF, E, MAE, FV):
            m.step(pred=pr, gt=gt)
    fv = FV.get_results()
    return {"S_alpha": float(S.get_results()["sm"]), "F_beta_w": float(WF.get_results()["wfm"]),
            "E_phi": float(E.get_results()["em"]["curve"].mean()), "MAE": float(MAE.get_results()["mae"]),
            "mDice": float(fv["dice"]["dynamic"].mean()), "mIoU": float(fv["iou"]["dynamic"].mean())}


def score_dir(root, maps_dir, masks_dir=None, videos=None, sod=True):
    """Score one arm. maps_dir/<video>/<frame>.png = uint8 soft maps (the paper's format); masks_dir (optional) = binary
    default-output masks. Dice@0.5 per frame (from masks_dir if given, else maps > 127), mean per video, then over videos
    (SLT-Net protocol, as Table 2); empty-frame fraction; SOD metrics per video then averaged (if py_sod_metrics is
    installed and sod=True). Missing predictions count as empty."""
    frames = test_frames(root, videos)
    d05, d05_map, empty, sod_v = {}, {}, {}, {}
    use_sod = sod and sod_available()
    for v, fr in frames.items():
        pairs = []
        for stem, _, g in fr:
            gt8 = np.asarray(Image.open(g).convert("L"))
            p = os.path.join(maps_dir, v, stem + ".png")
            pr8 = np.asarray(Image.open(p).convert("L")) if os.path.exists(p) else np.zeros_like(gt8)
            if pr8.shape != gt8.shape:
                pr8 = np.asarray(Image.fromarray(pr8).resize(gt8.shape[::-1], Image.BILINEAR))
            if masks_dir:
                q = os.path.join(masks_dir, v, stem + ".png")
                b = np.asarray(Image.open(q).convert("L")) > 127 if os.path.exists(q) else np.zeros(gt8.shape, bool)
            else:
                b = pr8 > 127
            d05.setdefault(v, []).append(dice(b, gt8 > 127))
            d05_map.setdefault(v, []).append(dice(pr8 > 127, gt8 > 127))
            empty.setdefault(v, []).append(float(not b.any()))
            if use_sod:
                pairs.append((pr8, gt8))
        if use_sod:
            sod_v[v] = sod_scores(pairs)
    res = {"videos": len(frames), "frames": sum(map(len, frames.values()))}
    res["Dice@0.5"], res["Dice@0.5_per_video"] = video_average(d05)
    res["Dice@0.5_from_uint8_maps"] = video_average(d05_map)[0]
    res["empty_frames"] = float(np.mean([x for e in empty.values() for x in e]))
    if use_sod:
        for k in next(iter(sod_v.values())):
            res[k] = float(np.mean([s[k] for s in sod_v.values()]))
    elif sod:
        res["sod_metrics"] = "skipped: py_sod_metrics not installed (pip install pysodmetrics)"
    res["per_frame_dice"] = d05
    return res
