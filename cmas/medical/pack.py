"""Medical steering packs: one site + one alpha per dataset, one alpha-scaled vector per class.

File format (``torch.load(..., weights_only=False)``), shared with the shipped ``assets/packs_medical/*.pt`` and the
research code's ``vec.pt``:
    {"target": site, "r": 1.0, "alpha": float, "rms_a", "rms_v", "volumes": [support volumes],
     "vectors": {class_id: tensor [1, 1296, 256]}                      # single-part site, ALPHA-SCALED
               or {class_id: {part: tensor}} with "parts": [...]        # decoder.{i}.block (queries + presence)
     "kind": "cmas_text" | "reverse_click", "dataset", "names": {class_id: prompt} (optional), "format", ...}
The stored vectors already include alpha: at test time ``vectors[c]`` is added as is (alpha * V_c), on every detector
forward of class c (text-only for ``cmas_text``, click-only for ``reverse_click``).
"""
import contextlib
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch

from ..hooks import AddVectors
from ..sites import check_site, site_parts

FORMAT = "cmas-medical-vec-v1"


@dataclass
class MedicalPack:
    site: Optional[str]
    alpha: Optional[float]
    vectors: Dict[int, Dict[str, torch.Tensor]]      # class id -> part -> alpha * V_c (fp32, CPU)
    kind: str = "cmas_text"
    names: Dict[int, str] = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        site = d.get("target")
        if site is not None:
            check_site(site)
        vec = {}
        for c, x in (d.get("vectors") or {}).items():
            parts = x if isinstance(x, dict) else {site: x}
            vec[int(c)] = {p: v.float() for p, v in parts.items()}
        names = {int(k): v for k, v in (d.get("names") or {}).items()}
        info = {k: v for k, v in d.items() if k not in ("target", "alpha", "vectors", "kind", "names")}
        return cls(site, d.get("alpha"), vec, d.get("kind", "cmas_text"), names, info)

    def save(self, path, half=False):
        single = self.site is not None and len(site_parts(self.site)) == 1
        vec = {}
        for c, parts in self.vectors.items():
            parts = {p: (v.half() if half else v) for p, v in parts.items()}
            vec[c] = parts[self.site] if single else parts
        d = dict(self.info)
        d.update({"target": self.site, "alpha": self.alpha, "vectors": vec, "kind": self.kind, "names": self.names,
                  "format": FORMAT + (" (fp16 alpha-scaled vectors, load as fp32)" if half else " (alpha-scaled vectors)")})
        if not single and self.site is not None:
            d["parts"] = site_parts(self.site)
        torch.save(d, path)


class MedicalSteerer:
    """Adds ``pack.vectors[c]`` at the pack's site on every forward of the detector while class c is active.
    Use ``segment_volume(..., on_class=steerer.set_class)``; ``off()`` afterwards (or ``with steerer:``)."""

    def __init__(self, msam3, pack: MedicalPack):
        self.pack, self.device = pack, msam3.device
        self.hooks = AddVectors(msam3.detector, site_parts(pack.site)) if pack.site else None

    def set_class(self, c):
        if self.hooks is None:
            return
        v = self.pack.vectors.get(int(c))
        self.hooks.plan = {p: [(None, x.to(self.device))] for p, x in v.items()} if v else {}

    def off(self):
        if self.hooks is not None:
            self.hooks.plan = {}

    def remove(self):
        if self.hooks is not None:
            self.hooks.remove()
            self.hooks = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    @contextlib.contextmanager
    def on(self, c):
        self.set_class(c)
        try:
            yield
        finally:
            self.off()
