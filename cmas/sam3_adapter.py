"""Thin wrapper around SAM3's official image model and ``Sam3Processor``.

Everything CMAS needs from SAM3:
  * ``encode``  : image -> backbone state (the official ``Sam3Processor.set_image``; optionally detached from
                  inference mode so it can be used in a differentiable forward),
  * ``ground``  : raw grounding outputs for text, text + clicks, and B copies of a text prompt in one batch,
  * ``postprocess`` / ``predict`` : SAM3's default output (union of instances with score > 0.5, mask
                  probability > 0.5; identical to ``Sam3Processor.set_text_prompt``) plus the top-1 instance.

Precision: CMAS runs SAM3 in fp32. At the pinned commit (6dbb02b), SAM3's ViT ``Mlp`` calls a fused bf16 kernel
(``sam3.perflib.fused.addmm_act``) whose bf16 output then meets an fp32 ``fc2`` -> "mat1 and mat2 must have the same
dtype" unless the whole process runs under bf16 autocast (as SAM3's example notebook does). ``load_sam3_image_model``
therefore replaces that forward by the plain fp32 one (fc1 -> GELU -> fc2, identical to timm's ``Mlp``), which is
the setup all CMAS results were produced with (verified: identical outputs to the research environment).
"""
import types
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _fp32_mlp_forward(self, x):
    x = self.fc1(x)
    x = self.act(x)
    x = self.drop1(x)
    x = self.norm(x)
    x = self.fc2(x)
    x = self.drop2(x)
    return x


def patch_vit_mlp_fp32(model):
    """Replace the fused bf16 forward of every ViT ``Mlp`` by the plain fp32 forward. Returns the number patched."""
    from sam3.model import vitdet
    n = 0
    for m in model.modules():
        if isinstance(m, vitdet.Mlp):
            m.forward = types.MethodType(_fp32_mlp_forward, m)
            n += 1
    return n


def load_sam3_image_model(checkpoint, device="cuda", bpe_path=None):
    """SAM3 image model from a local checkpoint (``sam3.pt`` from the official release).

    Built with the official ``build_sam3_image_model`` (no instance interactivity, eval mode); the weights are
    loaded like the official ``_load_checkpoint`` (``detector.*`` keys) but missing keys raise an error instead
    of being printed."""
    from sam3.model_builder import build_sam3_image_model
    kw = {"bpe_path": bpe_path} if bpe_path else {}
    model = build_sam3_image_model(checkpoint_path=None, load_from_HF=False, device=device, eval_mode=True,
                                   enable_inst_interactivity=False, **kw)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model" in ckpt and isinstance(ckpt["model"], dict):
        ckpt = ckpt["model"]
    sd = {k.replace("detector.", ""): v for k, v in ckpt.items() if "detector" in k}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"{checkpoint}: {len(missing)} model weights missing from the checkpoint, e.g. {missing[:5]}")
    if unexpected:
        print(f"[cmas] {checkpoint}: ignored {len(unexpected)} unexpected keys, e.g. {unexpected[:3]}")
    del ckpt, sd
    if patch_vit_mlp_fp32(model) == 0:
        raise RuntimeError("no sam3.model.vitdet.Mlp found: unexpected SAM3 version (pinned: 6dbb02b)")
    assert not torch.is_autocast_enabled("cuda"), "CUDA autocast enabled after building SAM3"
    return model.eval()


@dataclass
class Prediction:
    mask: torch.Tensor                 # [H, W] bool: SAM3's default output (union of kept instances; may be empty)
    scores: torch.Tensor               # [N] scores of the kept instances (score = query prob * presence prob)
    instance_masks: torch.Tensor       # [N, H, W] bool
    top1_mask: torch.Tensor            # [H, W] bool: highest-scoring instance (kept or not)
    top1_score: float
    presence: float                    # presence probability of the prompt

    @property
    def empty(self):
        return len(self.scores) == 0


def _detach_inference(x):
    """Clone (nested) inference-mode tensors into normal tensors (same values)."""
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, dict):
        return {k: _detach_inference(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_detach_inference(v) for v in x)
    return x


def to_pil(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    a = np.asarray(image)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).round().astype(np.uint8) if a.max() <= 1.0 else a.astype(np.uint8)
    return Image.fromarray(a[..., :3]).convert("RGB")


class Sam3Adapter:
    def __init__(self, model, device="cuda", resolution=1008, score_threshold=0.5):
        from sam3.model.sam3_image_processor import Sam3Processor
        self.model = model
        self.device = torch.device(device)
        self.score_threshold = score_threshold
        self.processor = Sam3Processor(model, resolution=resolution, device=device, confidence_threshold=score_threshold)
        self._text = {}

    @classmethod
    def load(cls, checkpoint, device="cuda", bpe_path=None):
        return cls(load_sam3_image_model(checkpoint, device, bpe_path), device)

    # ------------------------------------------------------------------ inputs
    def encode(self, image, differentiable=False):
        """Official ``Sam3Processor.set_image`` state {backbone_out, original_height, original_width}.
        differentiable=True: tensors cloned out of inference mode (needed when gradients flow through the
        grounding forward, e.g. the click optimisation; the image encoder itself is never differentiated)."""
        state = self.processor.set_image(to_pil(image))
        if differentiable:
            with torch.inference_mode(False):
                state = _detach_inference(state)
        return state

    def text(self, prompt):
        """Text-encoder outputs for one prompt (no grad, normal tensors; cached)."""
        if prompt not in self._text:
            with torch.inference_mode(False), torch.no_grad():
                self._text[prompt] = self.model.backbone.forward_text([prompt], device=self.device)
        return self._text[prompt]

    def geometric_prompt(self, state, points=None, labels=None):
        """points: [[x, y], ...] in pixels of the original image; labels: 1 positive / 0 negative."""
        prompt = self.model._get_dummy_prompt()
        if points is not None and len(points):
            scale = torch.tensor([state["original_width"], state["original_height"]], device=self.device,
                                 dtype=torch.float32)
            pts = torch.as_tensor(np.asarray(points, dtype=np.float32), device=self.device) / scale
            lbl = np.ones(len(pts)) if labels is None else np.asarray(labels)
            lbl = torch.as_tensor(lbl, device=self.device, dtype=torch.long)
            prompt.append_points(pts.unsqueeze(1), lbl.unsqueeze(1))   # sequence-first [K, 1, *]
        return prompt

    # ----------------------------------------------------------------- forward
    def ground(self, state, prompt, points=None, labels=None, copies=1):
        """Raw SAM3 grounding outputs; respects the caller's grad mode.
        copies=B runs B copies of the same text prompt in one batch (image encoded once; no clicks)."""
        from sam3.model.data_misc import FindStage
        txt = self.text(prompt)
        bo = dict(state["backbone_out"])
        if copies == 1:
            bo.update(txt)
            find = self.processor.find_stage
            geo = self.geometric_prompt(state, points, labels)
        else:
            if points is not None:
                raise ValueError("batched copies support text-only prompts")
            bo["language_features"] = txt["language_features"].repeat(1, copies, 1)
            bo["language_mask"] = txt["language_mask"].repeat(copies, 1)
            bo["language_embeds"] = txt["language_embeds"].repeat(1, copies, 1)
            find = FindStage(img_ids=torch.zeros(copies, device=self.device, dtype=torch.long),
                             text_ids=torch.arange(copies, device=self.device, dtype=torch.long),
                             input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                             input_points=None, input_points_mask=None)
            geo = self.model._get_dummy_prompt(num_prompts=copies)
        return self.model.forward_grounding(backbone_out=bo, find_input=find, geometric_prompt=geo, find_target=None)

    @staticmethod
    def scores(out):
        """[B, Q] instance scores = sigmoid(class logit) * sigmoid(presence logit) (SAM3's rule)."""
        return (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)

    def postprocess(self, out, state, b=0, threshold=None, with_top1=True):
        """Prediction of batch element b, exactly as ``Sam3Processor._forward_grounding`` (+ the top-1 instance)."""
        from sam3.model.data_misc import interpolate
        thr = self.score_threshold if threshold is None else threshold
        h, w = state["original_height"], state["original_width"]
        sc = self.scores(out)[b]
        keep = sc > thr
        up = lambda m: interpolate(m.unsqueeze(1), (h, w), mode="bilinear", align_corners=False).sigmoid()[:, 0] > 0.5
        inst = up(out["pred_masks"][b][keep])
        mask = inst.any(0) if len(inst) else torch.zeros(h, w, dtype=torch.bool, device=sc.device)
        if with_top1:
            k = int(sc.argmax())
            top1, top1_score = up(out["pred_masks"][b][k:k + 1])[0], float(sc[k])
        else:
            top1, top1_score = None, None
        return Prediction(mask=mask, scores=sc[keep], instance_masks=inst, top1_mask=top1, top1_score=top1_score,
                          presence=float(out["presence_logit_dec"][b].sigmoid().max()))

    @torch.inference_mode()
    def predict(self, state, prompt, points=None, labels=None):
        """SAM3 prediction for text (+ optional clicks): default output and top-1 instance."""
        return self.postprocess(self.ground(state, prompt, points, labels), state)

    @torch.inference_mode()
    def default_masks_batched(self, state, prompt, copies):
        """Default-output masks of B copies of a text prompt in one forward (used by the site search)."""
        out = self.ground(state, prompt, copies=copies)
        sc = self.scores(out)
        h, w = state["original_height"], state["original_width"]
        res = []
        for b in range(copies):
            keep = sc[b] > self.score_threshold
            if keep.any():
                m = F.interpolate(out["pred_masks"][b][keep].unsqueeze(1), (h, w), mode="bilinear",
                                  align_corners=False).sigmoid() > 0.5
                res.append(m[:, 0].any(0))
            else:
                res.append(torch.zeros(h, w, dtype=torch.bool, device=self.device))
        return res
