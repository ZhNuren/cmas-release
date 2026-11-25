"""Optimised click: the cross-modal teacher signal of CMAS.

One positive click at a random pixel of the support mask, run with the text prompt; a perturbation delta on the
click's prompt tokens (point token + geometry CLS token, [2, 1, 256]) is optimised with Adam to minimise the soft
Dice between SAM3's merged default output and the mask. The activations of the best step (by hard Dice) are kept.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import smooth_dice


@dataclass
class ClickOptConfig:
    steps: int = 40
    lr: float = 0.1
    score_threshold: float = 0.5   # instances merged into the soft output (top-1 if none passes)
    seed: int = 0                  # np.random.RandomState(seed) draws the click pixel


def merged_probs(mask_logits, scores, score_threshold=0.5):
    """Pixel-wise max of the instance probabilities with score >= threshold (the top-1 instance if none)."""
    probs = torch.sigmoid(mask_logits)
    keep = scores >= score_threshold
    if keep.sum() == 0:
        keep = scores >= scores.max()
    return probs[keep].amax(dim=0)


def random_click(mask, rng):
    ys, xs = np.nonzero(mask)
    i = rng.randint(len(ys))
    return [[float(xs[i]), float(ys[i])]]


def optimize_click(sam, capture, prompt_delta, state, prompt, mask, cfg=ClickOptConfig()):
    """state: from ``sam.encode(image, differentiable=True)``; mask: bool numpy [H, W] (non-empty).
    Returns (best Dice, activations {part: tensor} at the best step or None if no step had Dice > 0, click)."""
    click = random_click(mask, np.random.RandomState(cfg.seed))
    h, w = state["original_height"], state["original_width"]
    delta = torch.zeros(2, 1, sam.model.geometry_encoder.d_model, device=sam.device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=cfg.lr)
    gt = torch.as_tensor(mask, dtype=torch.float32, device=sam.device)
    best, acts = 0.0, None
    prompt_delta.delta = delta
    try:
        with torch.inference_mode(False), torch.enable_grad():
            for _ in range(cfg.steps):
                opt.zero_grad()
                out = sam.ground(state, prompt, points=click, labels=[1])
                logits = F.interpolate(out["pred_masks"][0].unsqueeze(1), (h, w), mode="bilinear",
                                       align_corners=False).squeeze(1)
                merged = merged_probs(logits, sam.scores(out)[0], cfg.score_threshold)
                loss = 1.0 - (2.0 * (merged * gt).sum() + 1e-5) / (merged.sum() + gt.sum() + 1e-5)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    d = smooth_dice((merged.float() > 0.5).cpu().numpy(), mask)
                    if d > best:
                        best, acts = d, capture.snapshot()
    finally:
        prompt_delta.delta = None
    return best, acts, click[0]
