"""Steering pack (site, alpha, class vectors) and test-time application.

At test time CMAS is a text-only SAM3 forward with alpha * V_c added at the chosen site on every forward."""
import contextlib
import datetime
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch

from .hooks import AddVectors
from .search import SITES, loo_search, mean_vector, task_alpha, valid_by_class, vstats
from .sites import DEFAULT_SITE, check_site, site_parts

PACK_FORMAT = "cmas-pack-v1"


@dataclass
class SteeringPack:
    site: Optional[str]                                  # None: no steering (text-only)
    alpha: Optional[float]
    vectors: Dict[str, Dict[str, torch.Tensor]]          # prompt -> part -> V_c (fp32, CPU, unscaled)
    info: dict = field(default_factory=dict)

    @property
    def prompts(self):
        return list(self.vectors)

    def scaled(self, prompt):
        """{part: alpha * V_c} for a prompt (None if the pack does not steer it)."""
        if self.site is None or self.alpha is None or prompt not in self.vectors:
            return None
        return {p: self.alpha * v for p, v in self.vectors[prompt].items()}

    def save(self, path, half=False, prompts=None):
        """half=True stores the vectors in fp16 (half the size; loaded back as fp32). prompts: keep only these classes
        (site and alpha stay those of the whole task; only the prompted class's vector is used at test time)."""
        keep = self.vectors if prompts is None else {c: self.vectors[c] for c in prompts}
        vec = {c: {k: (v.half() if half else v) for k, v in parts.items()} for c, parts in keep.items()}
        torch.save({"format": PACK_FORMAT, "site": self.site, "alpha": self.alpha, "vectors": vec,
                    "info": self.info}, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        if d.get("format") != PACK_FORMAT:
            raise ValueError(f"{path} is not a CMAS steering pack")
        vec = {c: {k: v.float() for k, v in parts.items()} for c, parts in d["vectors"].items()}   # fp16 packs -> fp32
        return cls(d["site"], d["alpha"], vec, d.get("info", {}))


def build_pack(task, site, r=1.0, info=None):
    """Pack for a fixed site from collected supports: V_c = mean v of c's valid supports, alpha by the task rule."""
    if site is None:
        return SteeringPack(None, None, {}, dict(info or {}))
    check_site(site)
    st = vstats(task, [site])[site]
    alpha = task_alpha(st, r)
    vectors = {c: {p: mean_vector(recs, p) for p in site_parts(site)} for c, recs in valid_by_class(task).items() if recs}
    if alpha is None:
        site, vectors = None, {}
    inf = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "r": r,
           "supports": {c: [s.name for s in ss] for c, ss in task.items()},
           "valid_supports": {c: len(v) for c, v in valid_by_class(task).items()},
           "rms_a_mean": float(sum(st["rms_a"]) / max(1, len(st["rms_a"]))), "rms_V": dict(st["rms_V"])}
    inf.update(info or {})
    return SteeringPack(site, alpha, vectors, inf)


def build_cmas(sam, task, sites=SITES, min_supports=3, default_site=DEFAULT_SITE, chunk=5, log=print):
    """Collected task -> (pack, SearchResult or None). LOO site search if some class has >= min_supports valid
    supports, otherwise ``default_site``."""
    n = max([len(v) for v in valid_by_class(task).values()] or [0])
    if n == 0:
        raise ValueError("no usable support (empty masks or failed click optimisation)")
    if n >= min_supports:
        res = loo_search(sam, task, sites, chunk=chunk, log=log)
        info = {"site_rule": "loo", "loo_gain": res.gain, "ranking": res.ranking[:10],
                "best_site_if_negative": None if res.site else (res.ranking[0]["site"] if res.ranking else None)}
        return build_pack(task, res.site, info=info), res
    return build_pack(task, default_site, info={"site_rule": f"default (< {min_supports} supports)"}), None


class Steerer:
    """Context manager / hook holder applying a pack. Usage::

        steerer = Steerer(sam, pack)
        with steerer.on(prompt):
            pred = sam.predict(state, prompt)
    """

    def __init__(self, sam, pack: SteeringPack):
        self.sam, self.pack = sam, pack
        self.hooks = AddVectors(sam.model, site_parts(pack.site)) if pack.site else None

    @contextlib.contextmanager
    def on(self, prompt):
        sv = self.pack.scaled(prompt) if self.hooks else None
        if sv:
            self.hooks.plan = {p: [(None, v.to(self.sam.device))] for p, v in sv.items()}
        try:
            yield sv is not None
        finally:
            if self.hooks:
                self.hooks.plan = {}

    def remove(self):
        if self.hooks:
            self.hooks.remove()


def predict(sam, image_or_state, prompt, steerer: Optional[Steerer] = None):
    """Text-only SAM3 prediction, steered if a Steerer is given (and has a vector for the prompt)."""
    state = image_or_state if isinstance(image_or_state, dict) else sam.encode(image_or_state)
    if steerer is None:
        return sam.predict(state, prompt)
    with steerer.on(prompt):
        return sam.predict(state, prompt)
