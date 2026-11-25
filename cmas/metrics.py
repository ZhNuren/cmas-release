"""Mask metrics used by CMAS."""
import numpy as np
import torch


def dice(pred, gt):
    """Dice of two boolean masks (torch or numpy); 1.0 if both are empty. Used for the site-search proxy."""
    if torch.is_tensor(pred):
        den = int(pred.sum()) + int(gt.sum())
        return float(2 * int((pred & gt).sum()) / den) if den else 1.0
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    den = int(pred.sum()) + int(gt.sum())
    return float(2 * int((pred & gt).sum()) / den) if den else 1.0


def smooth_dice(pred, gt, smooth=1e-5):
    """(2 |P & G| + s) / (|P| + |G| + s) on boolean numpy masks; used to pick the best click-optimisation step."""
    pred, gt = np.asarray(pred), np.asarray(gt)
    return float((2.0 * (pred * gt).sum() + smooth) / (pred.sum() + gt.sum() + smooth))


def iou(pred, gt):
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    u = int((pred | gt).sum())
    return float((pred & gt).sum() / u) if u else 1.0
