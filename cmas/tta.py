"""Test-time adaptation (TTA) with per-case steering vectors on SAM3's image model: the 2D counterpart of
``cmas.medical.build.case_vector`` / ``mean_case_vector`` (and of the research script tta_case_vectors_moca.py).

No optimisation and no mask: a user clicks on the object in one or a few frames (images) of the case (e.g. a video).
Per annotated frame f and class c:

    v_f = act(text + clicks) - act(text)          at the parts of the steering site (one SAM3 forward each)

with all clicks of that frame in ONE point prompt (labels 1 positive / 0 negative). The class's case vector is the
mean over its annotated frames, V_c = mean_f v_f, with rms_a = mean_f rms(a_f) (a_f = text-only activation) and
rms_v = rms(V_c), joint over the site's parts as in the CMAS alpha rule. At test time alpha * V_c is added at the site
on every text-only forward of class c, exactly like a CMAS class vector.

Strength (``tta_pack``):
  * alpha=<float>  (e.g. the site / alpha of a CMAS pack built for the same kind of data): alpha * V_c for every class;
  * alpha=None     magnitude-matching rule per class: alpha_c = rms_a(c) / rms_v(c) (each class's own rms ratio).
The result is a regular ``SteeringPack`` (vectors stored pre-scaled with pack alpha 1.0 when the alphas differ per
class), so ``Steerer`` / ``predict`` apply it unchanged.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

from .hooks import ActivationCapture
from .search import joint_rms, rms
from .sites import DEFAULT_SITE, check_site, site_parts
from .steer import SteeringPack


@dataclass
class CaseVector:
    prompt: str
    site: str
    v: Dict[str, torch.Tensor]           # part -> fp32 tensor (CPU), mean over the annotated frames
    rms_a: float                         # mean over frames of the joint rms of the text-only activation
    rms_v: float                         # joint rms of v
    frames: List = field(default_factory=list)      # frame keys, in the order given
    preds: Dict = field(default_factory=dict)       # frame key -> Prediction of text + clicks (SAM3 default + top-1)

    @property
    def alpha_rule(self):
        """magnitude-matching strength of this class alone: rms(a) / rms(v)."""
        return self.rms_a / self.rms_v if self.rms_v > 1e-8 else None


def _rows(site, acts):
    """Row counts for the joint rms (= cmas.search._rows: decoder.i.block = 200 query rows + 1 presence row)."""
    ps = site_parts(site)
    return [acts[p].shape[0] if len(ps) > 1 else 1 for p in ps]


def case_vector(sam, image_or_state, prompt, points, labels=None, site=DEFAULT_SITE):
    """v = act(text + clicks) - act(text) at ``site`` on one image. points [[x, y], ...] in pixels of the image, labels
    1 / 0 (default all positive). Returns (v {part: fp32 CPU tensor}, rms_a, rms_v, Prediction of the text + clicks pass)."""
    check_site(site)
    if not len(points):
        raise ValueError("case_vector needs at least one click")
    ps = site_parts(site)
    state = image_or_state if isinstance(image_or_state, dict) else sam.encode(image_or_state)
    cap = ActivationCapture(sam.model, ps)
    try:
        with torch.inference_mode():
            sam.ground(state, prompt)
            a0 = {p: cap.acts[p].float().clone() for p in ps}
            out = sam.ground(state, prompt, points=points, labels=labels)
            a1 = {p: cap.acts[p].float().clone() for p in ps}
            pred = sam.postprocess(out, state)
    finally:
        cap.remove()
    v = {p: (a1[p] - a0[p]).cpu() for p in ps}
    rows = _rows(site, a0)
    return v, joint_rms([rms(a0[p]) for p in ps], rows), joint_rms([rms(v[p]) for p in ps], rows), pred


def mean_case_vector(sam, frames, prompt, site=DEFAULT_SITE):
    """frames: {key: (image or encoded state, points, labels)} of one class -> CaseVector (V = mean of the per-frame v,
    rms_a = mean of the per-frame rms(a), rms_v = rms(V)). One frame gives exactly ``case_vector``."""
    if not frames:
        raise ValueError(f"no annotated frame for {prompt!r}")
    vs, ras, preds = [], [], {}
    for k, (im, pts, labs) in frames.items():
        v, ra, _, pred = case_vector(sam, im, prompt, pts, labs, site)
        vs.append(v); ras.append(ra); preds[k] = pred
    ps = site_parts(site)
    V = {p: sum(v[p] for v in vs) / len(vs) for p in ps}
    rv = joint_rms([rms(V[p]) for p in ps], _rows(site, V))
    return CaseVector(prompt, site, V, float(np.mean(ras)), rv, list(frames), preds)


def tta_pack(case_vectors: List[CaseVector], alpha: Optional[float] = None, info=None):
    """SteeringPack applying alpha * V_c per class. alpha None -> per-class magnitude-matching alpha (rms_a / rms_v of that class)."""
    if not case_vectors:
        raise ValueError("no case vectors")
    site = case_vectors[0].site
    if any(cv.site != site for cv in case_vectors):
        raise ValueError("all case vectors must share one site")
    alphas = {cv.prompt: (float(alpha) if alpha is not None else cv.alpha_rule) for cv in case_vectors}
    inf = {"kind": "tta_case_vectors", "alpha_rule": "given" if alpha is not None else "per-class rms(a)/rms(v)",
           "alphas": alphas, "frames": {cv.prompt: [str(f) for f in cv.frames] for cv in case_vectors},
           "rms_a": {cv.prompt: cv.rms_a for cv in case_vectors}, "rms_v": {cv.prompt: cv.rms_v for cv in case_vectors}}
    inf.update(info or {})
    if alpha is not None:   # one alpha: store V unscaled, like a CMAS pack
        return SteeringPack(site, float(alpha), {cv.prompt: dict(cv.v) for cv in case_vectors}, inf)
    vec = {cv.prompt: {p: a * x for p, x in cv.v.items()} for cv in case_vectors
           if (a := alphas[cv.prompt]) is not None}
    return SteeringPack(site, 1.0, vec, inf)
