"""Collection: per annotated support, v = act(text + optimised click) - act(text) at every candidate part."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from .click_opt import ClickOptConfig, optimize_click
from .hooks import ActivationCapture, PromptDelta
from .metrics import smooth_dice
from .sites import SITES, all_parts


def rms(x):
    return float(x.float().pow(2).mean().sqrt())


@dataclass
class Support:
    """One annotated support: an image and the binary mask of the class ``prompt`` in it."""
    prompt: str
    image: np.ndarray                 # [H, W, 3] uint8
    mask: np.ndarray                  # [H, W] bool
    name: str = ""
    # filled by collect_support
    valid: bool = False               # False if the mask is empty or no optimisation step reached Dice > 0
    v: Optional[Dict[str, torch.Tensor]] = None    # part -> fp16 CPU tensor
    arms: Optional[Dict[str, float]] = None         # part -> rms of the text-only activation
    base_dice: Optional[float] = None               # text-only default output vs mask
    opt_dice: Optional[float] = None                # best optimised-click step vs mask
    click: Optional[List[float]] = None
    info: dict = field(default_factory=dict)


def downscale(image, mask, max_side):
    """Longer side <= max_side (image bilinear, mask nearest). The click optimisation upsamples all 200 instance
    masks to image size with gradients, so very large photos need this on a single GPU."""
    h, w = mask.shape
    if not max_side or max(h, w) <= max_side:
        return image, mask
    s = max_side / max(h, w)
    size = (round(w * s), round(h * s))
    im = np.asarray(Image.fromarray(image).resize(size, Image.BILINEAR))
    m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127
    return im, m


class Collector:
    """Holds the hooks; call ``collect(support)`` per support, ``close()`` at the end."""

    def __init__(self, sam, sites=SITES, cfg=ClickOptConfig(), max_side=None):
        self.sam, self.cfg, self.max_side = sam, cfg, max_side
        self.parts = all_parts(sites)
        self.capture = ActivationCapture(sam.model, self.parts)
        self.delta = PromptDelta(sam.model)

    def collect(self, s: Support):
        s.image, s.mask = downscale(np.asarray(s.image), np.asarray(s.mask, bool), self.max_side)
        if not s.mask.any():
            s.valid, s.v, s.arms, s.base_dice, s.opt_dice = False, None, None, None, None
            return s
        state = self.sam.encode(s.image, differentiable=True)
        with torch.no_grad():
            out = self.sam.ground(state, s.prompt)
            a = self.capture.snapshot()   # text-only activations
            base = self.sam.postprocess(out, state, with_top1=False).mask.cpu().numpy()
        s.base_dice = smooth_dice(base, s.mask)
        best, pos, click = optimize_click(self.sam, self.capture, self.delta, state, s.prompt, s.mask, self.cfg)
        s.opt_dice, s.click, s.valid = best, click, pos is not None
        s.v = {k: (pos[k] - a[k]).half().cpu() for k in self.parts} if pos is not None else None
        s.arms = {k: rms(a[k]) for k in self.parts}
        del state, a, pos
        return s

    def close(self):
        self.capture.remove()
        self.delta.remove()


def collect_supports(sam, supports, sites=SITES, cfg=ClickOptConfig(), max_side=None, log=print):
    c = Collector(sam, sites, cfg, max_side)
    try:
        for k, s in enumerate(supports):
            c.collect(s)
            if log:
                log(f"support {k + 1}/{len(supports)} {s.prompt!r} {s.name}: text-only Dice "
                    f"{s.base_dice if s.base_dice is None else round(s.base_dice, 3)} -> optimised click "
                    f"{s.opt_dice if s.opt_dice is None else round(s.opt_dice, 3)}" + ("" if s.valid else " (not usable)"))
    finally:
        c.close()
    return supports
