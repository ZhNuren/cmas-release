"""Medical-SAM3 V2 (3D) detector backend: model build, one-pass per-slice inference, hooks.

Medical-SAM3 (github.com/AIM-Research-Lab/Medical-SAM3, SAM licence) is NOT vendored. It ships its own fork of the ``sam3``
package, which cannot share a process with the official ``sam3`` used by ``cmas.Sam3Adapter``. Point CMAS to a clone with
``MEDICAL_SAM3_ROOT=/path/to/Medical-SAM3`` (or ``root=``); the clone (and its ``medical/`` folder, whose released
``inference_3d.py`` provides frames, outputs and class merging) is put first on ``sys.path`` before ``sam3`` is imported.
Verified commit: ``b610242`` ("Add standalone 3D inference pipeline").

Inference path (the paper's "one-pass" path, = ``scripts/medical_sam3_detector_prompts.py`` ``detect`` / ``run_volume`` of
the research code):
  * model    : exactly ``inference_3d.main()``'s model (``build_sam3_video_model``, 504 px, strict loading, hotstart 0) with
               their probability-output patch;
  * frames   : ``inference_3d.volume_to_frames`` - every slice on its own, grey -> RGB (uint8 volumes are used as they
               are; other dtypes are min-max scaled per slice). No 2.5D context;
  * per slice and class: ONE detector pass (``_run_single_frame_inference`` after ``reset_state``) with the class text
               (and optionally a point prompt through the detector's geometry encoder). Their released
               ``--clip-length 1`` path runs a second pass (``propagate_in_video``); this one-pass path is what every
               paper number uses;
  * classes  : merged with ``inference_3d.merge_prediction`` (pixel-score fusion, 0.5 floor), classes in ascending id.
"""
import os
import subprocess
import sys

import numpy as np
import torch
from PIL import Image

PINNED_COMMIT = "b610242"
DEFAULT_ROOT = "third_party/Medical-SAM3"                      # docs/DATA.md layout (relative to the working directory)
DEFAULT_CKPT = "checkpoints/checkpoint_3D_checkpoint8.pt"
_I3 = None
_ROOT = None


def medical_sam3_root(root=None):
    root = root or os.environ.get("MEDICAL_SAM3_ROOT") or (DEFAULT_ROOT if os.path.isdir(DEFAULT_ROOT) else None)
    if not root:
        raise RuntimeError("set MEDICAL_SAM3_ROOT (or pass root=) to a clone of github.com/AIM-Research-Lab/Medical-SAM3 "
                           f"at commit {PINNED_COMMIT}")
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isfile(os.path.join(root, "medical", "inference_3d.py")):
        raise RuntimeError(f"{root} is not a Medical-SAM3 clone (medical/inference_3d.py missing)")
    return root


def import_medical_sam3(root=None):
    """Import Medical-SAM3's ``medical/inference_3d.py`` with Medical-SAM3's own ``sam3`` package. Returns the module."""
    global _I3, _ROOT
    root = medical_sam3_root(root)
    if _I3 is not None:
        if root != _ROOT:
            raise RuntimeError(f"Medical-SAM3 already imported from {_ROOT}")
        return _I3
    loaded = sys.modules.get("sam3")
    if loaded is not None:
        f = os.path.abspath(getattr(loaded, "__file__", "") or "")
        if not f.startswith(os.path.join(root, "sam3")):
            raise RuntimeError(f"'sam3' is already imported from {f}; Medical-SAM3 needs its own sam3 package "
                               "(run the medical code in a separate process from cmas.Sam3Adapter)")
    for p in (os.path.join(root, "medical"), root):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    try:
        head = subprocess.run(["git", "-C", root, "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
        if head and head != PINNED_COMMIT:
            print(f"[cmas.medical] warning: Medical-SAM3 at {head}, verified with {PINNED_COMMIT}")
    except Exception:
        pass
    import inference_3d as I3   # noqa: E402  (their released 3D inference module)
    _I3, _ROOT = I3, root
    return I3


def to_shape(a, shape, resample):
    if a.shape == shape:
        return a
    return np.asarray(Image.fromarray(a).resize((shape[1], shape[0]), resample=resample))


class FirstCapture:
    """Activations of the parts on the FIRST forward after ``reset()``. Medical-SAM3's video detector also prefetches
    slice z+1 on every call; that second forward is ignored (as in the research code)."""

    def __init__(self, detector, part_names):
        from ..sites import resolve_part
        from ..hooks import _by_module
        self.parts = [resolve_part(n) for n in part_names]
        self.acts = {}
        mods = dict(detector.named_modules())
        self.handles = [mods[m].register_forward_hook(self._hook(ps)) for m, ps in _by_module(self.parts).items()]

    def _hook(self, ps):
        def hook(module, inputs, output):
            for p in ps:
                if p.name not in self.acts:
                    self.acts[p.name] = (output if p.slot is None else output[p.slot]).detach().float().clone()
        return hook

    def reset(self):
        self.acts = {}

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def no_prefetch_detector(det):
    """Opt-in speed-up (``MedicalSam3.load(no_prefetch=True)``; = the research code's ``MSAM3_NO_PREFETCH=1``):
    Medical-SAM3's ``forward_video_grounding_multigpu`` runs the detector on the requested frame AND pre-computes the next
    chunk (frame z+1) into ``multigpu_buffer``, which ``detect`` clears again with ``reset_state`` before the next call, so
    every ``detect`` pays two detector passes. With this patch only chunks that contain the requested frame are built;
    frame z's output is the same computation (the steering hooks also no longer see the discarded z+1 forward)."""
    build, fwd = det._build_multigpu_buffer_next_chunk, det.forward_video_grounding_multigpu
    cur = {}

    def _build(*a, **k):
        if cur and not (k["frame_idx_begin"] <= cur["z"] < k["frame_idx_end"]):
            return None
        return build(*a, **k)

    def _fwd(*a, **k):
        cur["z"] = k["frame_idx"]
        try:
            return fwd(*a, **k)
        finally:
            cur.clear()

    det._build_multigpu_buffer_next_chunk, det.forward_video_grounding_multigpu = _build, _fwd


class MedicalSam3:
    """Medical-SAM3 V2 video model used detector-only, one pass per (slice, class)."""

    def __init__(self, model, I3):
        self.model, self.I3 = model, I3
        self.detector = model.detector
        self.device = model.device

    @classmethod
    def load(cls, checkpoint=None, root=None, device="cuda", no_prefetch=False):
        """checkpoint: Medical-SAM3 V2 3D checkpoint (``checkpoint_3D_checkpoint8.pt``; default env CMAS_MEDSAM3_CKPT, then
        checkpoints/checkpoint_3D_checkpoint8.pt). root: Medical-SAM3 clone (MEDICAL_SAM3_ROOT, then third_party/Medical-SAM3).
        no_prefetch: opt-in speed-up (see ``no_prefetch``); off by default (the paper runs used Medical-SAM3 as released)."""
        checkpoint = checkpoint or os.environ.get("CMAS_MEDSAM3_CKPT") or DEFAULT_CKPT
        if not checkpoint or not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"Medical-SAM3 checkpoint not found: {checkpoint!r} (pass checkpoint= or set "
                                    "CMAS_MEDSAM3_CKPT)")
        I3 = import_medical_sam3(root)
        I3.install_probability_outputs()
        from sam3.model_builder import build_sam3_video_model
        model = build_sam3_video_model(checkpoint_path=checkpoint, load_from_HF=False, bpe_path=str(I3.DEFAULT_BPE),
                                       strict_state_dict_loading=True, training_mode=False, device=device, compile=False,
                                       apply_temporal_disambiguation=True, image_size=504)
        model.eval()
        model.hotstart_delay = 0
        model.hotstart_unmatch_thresh = 0
        model.hotstart_dup_thresh = 0
        if no_prefetch:
            no_prefetch_detector(model.detector)
        return cls(model, I3)

    # ------------------------------------------------------------------ per slice
    def frames(self, imgs):
        return self.I3.volume_to_frames(imgs)

    @torch.inference_mode()
    def init_state(self, frames):
        return self.model.init_state(resource_path=frames)

    def detect(self, state, z, text, point=None, hw=None, points=None, labels=None):
        """One detector pass on slice z with ``text`` (None = click only, SAM3's "visual" text id) and an optional
        positive point (x, y) in pixels of the slice (needs hw = (H, W)). Returns Medical-SAM3's postprocessed output.
        points / labels: instead of ``point``, several clicks [(x, y), ...] in ONE point prompt with labels (1 positive,
        0 negative; default all positive); one positive click gives exactly the ``point`` prompt."""
        from sam3.model.geometry_encoders import Prompt
        model = self.model
        if point is not None and points is not None:
            raise ValueError("pass point or points, not both")
        if points is not None and not len(points):
            points = None
        if text is None and point is None and points is None:
            raise ValueError("click-only detection needs a point")
        model.reset_state(state)
        if text is not None:
            state["text_prompt"] = text
            state["input_batch"].find_text_batch[0] = text
            tid = model.TEXT_ID_FOR_TEXT
        else:
            state["text_prompt"] = None
            state["input_batch"].find_text_batch[0] = "<text placeholder>"
            tid = model.TEXT_ID_FOR_VISUAL
        for t in range(state["num_frames"]):
            state["input_batch"].find_inputs[t].text_ids[...] = tid
        if point is not None:
            H, W = hw
            dev = model.device
            state["per_frame_geometric_prompt"][z] = Prompt(
                point_embeddings=torch.tensor([[[point[0] / W, point[1] / H]]], dtype=torch.float32, device=dev),
                point_labels=torch.ones(1, 1, dtype=torch.long, device=dev))
        elif points is not None:
            H, W = hw
            dev = model.device
            labels = [1] * len(points) if labels is None else labels
            if len(labels) != len(points):
                raise ValueError("one label per point")
            state["per_frame_geometric_prompt"][z] = Prompt(
                point_embeddings=torch.tensor([[[x / W, y / H]] for x, y in points], dtype=torch.float32, device=dev),
                point_labels=torch.tensor([[int(lb)] for lb in labels], dtype=torch.long, device=dev))
        out = model._run_single_frame_inference(state, z, reverse=False)
        return model._postprocess_output(state, out)

    def mask_of(self, o, shape):
        """Union of the output objects (score > 0.5, new objects >= 0.7, hole filling) as a bool [H, W] mask."""
        m = o.get("out_binary_masks")
        if m is None or not len(m):
            return np.zeros(shape, bool)
        return to_shape(self.I3._mask_union(m).astype(np.uint8), shape, Image.Resampling.NEAREST).astype(bool)

    # ------------------------------------------------------------------ volume
    def segment_volume(self, imgs, prompts, clicks=None, text=True, on_class=None, only_clicked=False, outputs=None,
                       progress=None):
        """Label volume [D, H, W] (uint8) for ``prompts`` {class id: text}.

        clicks       : {(class id, z): (x, y)} optional positive clicks (detector point prompts) on those slices.
        text         : False = click-only mode (SAM3's visual text id; needs clicks, slices without a click stay empty).
        only_clicked : run only the clicked slices of each class (the click-only / text+click transfer protocol).
        on_class(c)  : called before each class (e.g. ``Steerer.set_class``).
        outputs      : {(class id, z): detector output} used INSTEAD of a detector pass on those slices (e.g. the text +
                       clicks output of a clicked slice in per-case test-time adaptation, computed beforehand).
        progress(n)  : called after each slice with the number of slices done so far (n counts ``outputs`` too).
        One-pass text-only (= paper's text-only row): clicks=None. Text + clicks: clicks on the slices given, text only on
        the others (only_clicked=False) or only the clicked slices (only_clicked=True)."""
        I3 = self.I3
        clicks = clicks or {}
        outputs = outputs or {}
        n_done = 0
        if not text:
            only_clicked = True
        frames, shape = I3.volume_to_frames(imgs)
        D = len(frames)
        labels = sorted(int(c) for c in prompts)
        seg = np.zeros((D, *shape), np.uint8)
        prio = np.full(seg.shape, 0.5, np.float32)
        with torch.inference_mode():
            state = self.model.init_state(resource_path=frames)
            for c in labels:
                zs = sorted(z for (cc, z) in clicks if cc == c) if only_clicked else range(D)
                if only_clicked and not zs:
                    continue
                if on_class is not None:
                    on_class(c)
                pred = np.zeros((D, *shape), bool)
                det = np.zeros(D, np.float32)
                trk = np.zeros(D, np.float32)
                pix = np.zeros((D, *shape), np.float32)
                for z in zs:
                    if (c, z) in outputs:
                        o = outputs[(c, z)]
                    else:
                        o = self.detect(state, z, prompts[c] if text else None, clicks.get((c, z)), shape)
                    n_done += 1
                    if progress is not None:
                        progress(n_done)
                    det[z] = I3._score_max(o.get("out_probs"))
                    trk[z] = I3._score_max(o.get("out_tracker_probs"), det[z])
                    m = o.get("out_binary_masks")
                    if m is not None and len(m):
                        pred[z] |= to_shape(I3._mask_union(m).astype(np.uint8), shape, Image.Resampling.NEAREST).astype(bool)
                        assert o.get("out_mask_score_source") == "mask_logits"
                        pix[z] = to_shape(np.asarray(o["out_mask_scores"], np.float32).max(0), shape,
                                          Image.Resampling.BILINEAR)
                I3.merge_prediction(seg, prio, pred, c, det, trk, "pixel_score", pix)
            del state
        return seg


# ---------------------------------------------------------------------------------------------- optimisation forward
class DetectorProcessor:
    """Differentiable single-image grounding forward of the detector (port of the research code's ``MedSam3Processor``
    at resolution 504, as used for the click / text optimisation): image -> Resize(504) (torchvision v2, uint8 CHW) ->
    [0, 1] -> Normalize(0.5, 0.5) -> backbone; text features uncached; one find stage (image 0, text 0)."""

    def __init__(self, detector, device, resolution=504):
        from torchvision.transforms import v2
        from sam3.model.data_misc import FindStage
        self.model = detector
        self.device = torch.device(str(device))
        self.transform = v2.Compose([v2.Resize(size=(resolution, resolution)), v2.ToDtype(torch.float32, scale=True),
                                     v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])
        self.find_stage = FindStage(img_ids=torch.tensor([0], device=self.device, dtype=torch.long),
                                    text_ids=torch.tensor([0], device=self.device, dtype=torch.long), input_boxes=None,
                                    input_boxes_mask=None, input_boxes_label=None, input_points=None, input_points_mask=None)
        self.text_delta = None   # [T, 1, C] added to language_features (reverse steering optimisation)

    @staticmethod
    def to_uint8_chw(image):
        x = torch.as_tensor(np.array(image))
        if x.ndim == 2:
            x = x.unsqueeze(0).expand(3, -1, -1)
        elif x.ndim == 3 and x.shape[-1] in (1, 3) and x.shape[0] not in (1, 3):
            x = x.permute(2, 0, 1)
        if x.shape[0] == 1:
            x = x.expand(3, -1, -1)
        if x.dtype != torch.uint8:
            x = x.float()
            if x.max() <= 1.0:
                x = x * 255
            x = x.to(torch.uint8)
        return x.contiguous()

    def encode_image(self, image):
        x = self.to_uint8_chw(image).to(self.device)
        h, w = x.shape[-2:]
        bo = self.model.backbone.forward_image(self.transform(x).unsqueeze(0))
        pred = getattr(self.model, "inst_interactive_predictor", None)
        if pred is not None and "sam2_backbone_out" in bo:
            fpn = bo["sam2_backbone_out"]["backbone_fpn"]
            fpn[0] = pred.model.sam_mask_decoder.conv_s0(fpn[0])
            fpn[1] = pred.model.sam_mask_decoder.conv_s1(fpn[1])
        return {"backbone_out": bo, "height": int(h), "width": int(w)}

    def encode_text(self, text):
        with torch.inference_mode(False), torch.no_grad():
            out = self.model.backbone.forward_text([text], device=self.device)
        if self.text_delta is not None:
            out = dict(out)
            out["language_features"] = out["language_features"] + self.text_delta.to(out["language_features"].dtype)
        return out

    def ground(self, st, text, points=None, labels=None):
        """labels: 1 positive / 0 negative per point (default all positive)."""
        bo = dict(st["backbone_out"])
        bo.update(self.encode_text(text))
        prompt = self.model._get_dummy_prompt()
        if points is not None and len(points):
            scale = torch.tensor([st["width"], st["height"]], device=self.device, dtype=torch.float32)
            pts = torch.as_tensor(np.asarray(points, dtype=np.float32), device=self.device) / scale
            lbl = torch.as_tensor(np.ones(len(pts)) if labels is None else np.asarray(labels), device=self.device,
                                  dtype=torch.long)
            prompt.append_points(pts.unsqueeze(1), lbl.unsqueeze(1))
        return self.model.forward_grounding(backbone_out=bo, find_input=self.find_stage, geometric_prompt=prompt,
                                            find_target=None)

    @staticmethod
    def logits_scores(out, st):
        import torch.nn.functional as F
        ml = F.interpolate(out["pred_masks"][0].unsqueeze(1).float(), (st["height"], st["width"]), mode="bilinear",
                           align_corners=False).squeeze(1)
        sc = (out["pred_logits"][0].sigmoid() * out["presence_logit_dec"][0].sigmoid()).squeeze(-1).float()
        return ml, sc


class GeometryDelta:
    """Adds ``delta`` to the detector geometry-encoder output tokens (in the optimisation forward AND inside
    ``MedicalSam3.detect``); records the last output shape. = research ``GeometryControl`` (delta mode)."""

    def __init__(self, detector):
        self.delta, self.last_embeds = None, None
        self.handle = detector.geometry_encoder.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        embeds, mask = output
        self.last_embeds = embeds.detach()
        if self.delta is None:
            return output
        return embeds + self.delta.to(embeds.dtype), mask

    def remove(self):
        self.handle.remove()


class DetectorTextDelta:
    """Adds ``delta`` to language_features inside ``detector.backbone.forward_text`` (Medical-SAM3's own detect pass)."""

    def __init__(self, detector):
        self.delta = None
        bb = detector.backbone
        self._bb, self._orig = bb, bb.forward_text
        ctl = self

        def forward_text(*args, **kw):
            out = ctl._orig(*args, **kw)
            if ctl.delta is None:
                return out
            out = dict(out)
            out["language_features"] = out["language_features"] + ctl.delta.to(out["language_features"].dtype)
            return out
        bb.forward_text = forward_text

    def remove(self):
        self._bb.forward_text = self._orig
