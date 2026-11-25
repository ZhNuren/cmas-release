"""Forward hooks on SAM3: activation capture, additive steering, and the prompt-token perturbation."""
import torch

from .sites import resolve_part


def _by_module(parts):
    groups = {}
    for p in parts:
        groups.setdefault(p.module, []).append(p)
    return groups


class ActivationCapture:
    """Records the activations of the given parts on every forward (detached, kept on the device)."""

    def __init__(self, model, part_names):
        self.parts = [resolve_part(n) for n in part_names]
        self.names = [p.name for p in self.parts]
        self.acts = {}
        modules = dict(model.named_modules())
        self.handles = [modules[m].register_forward_hook(self._hook(ps)) for m, ps in _by_module(self.parts).items()]

    def _hook(self, parts):
        def hook(module, inputs, output):
            for p in parts:
                self.acts[p.name] = (output if p.slot is None else output[p.slot]).detach()
        return hook

    def snapshot(self):
        return {k: v.clone() for k, v in self.acts.items()}

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class AddVectors:
    """Adds vectors to part outputs.

    ``plan`` = {part name: [(batch index or None, vector)]}. Index None adds the vector to the whole activation
    (broadcast over the prompt batch: the normal test-time case); an integer j adds it to batch element j only
    (used to score many sites in one batched forward). An empty plan leaves the model untouched."""

    def __init__(self, model, part_names):
        self.parts = [resolve_part(n) for n in part_names]
        self.plan = {}
        modules = dict(model.named_modules())
        self.handles = [modules[m].register_forward_hook(self._hook(ps)) for m, ps in _by_module(self.parts).items()]

    def _hook(self, parts):
        def hook(module, inputs, output):
            if not self.plan:
                return output
            out = list(output) if isinstance(output, (tuple, list)) else None
            for p in parts:
                items = self.plan.get(p.name)
                if not items:
                    continue
                x = output if out is None else out[p.slot]
                cloned = False
                for j, vec in items:
                    vec = vec.to(device=x.device, dtype=x.dtype)
                    if j is None:
                        x = x + vec
                    else:
                        if not cloned:
                            x, cloned = x.clone(), True
                        x.narrow(p.batch_dim, j, 1).add_(vec)
                if out is None:
                    output = x
                else:
                    out[p.slot] = x
            return output if out is None else type(output)(out)
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class PromptDelta:
    """Adds ``delta`` ([T, 1, C]) to the output tokens of SAM3's geometry (prompt) encoder.

    With one positive click the geometry encoder emits two tokens: the point token and the CLS token
    appended last, so a [2, 1, 256] delta perturbs both."""

    def __init__(self, model):
        self.delta = None
        self.handle = model.geometry_encoder.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if self.delta is None:
            return output
        embeds, mask = output
        return embeds + self.delta.to(embeds.dtype), mask

    def remove(self):
        self.handle.remove()
