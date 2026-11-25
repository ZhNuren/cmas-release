"""GPU side of the LIVE Medical-SAM3 tabs (demo/medical_live.py): volume I/O + preprocessing, CMAS / reverse-steering pack
building on user supports, one-pass volume inference and single-slice click prediction.

Everything model-related comes from the release package ``cmas.medical`` (no research code):
  MedicalSam3          load (Medical-SAM3 V2 checkpoint8, no_prefetch=True), detect (text and/or several labelled clicks),
                       segment_volume (one-pass detector path of the paper, ``outputs=`` for the TTA clicked slice)
  MedicalPack / MedicalSteerer   alpha-scaled class vectors added at the pack's site
  build                collect (optimised click / text, 40 Adam steps lr 0.1), loo_search (leave-one-support-out site
                       search), class_vectors (magnitude-matching alpha), case_vector (per-case TTA vector), DetectorProcessor
This module only adds the demo's policies and bookkeeping (default site with < 3 supports, sub-volume detector states,
progress messages, pack dicts for the UI).

Paths: checkpoint = Engine(checkpoint=...) or env CMAS_MEDSAM3_CKPT; Medical-SAM3 clone = env MEDICAL_SAM3_ROOT
(``demo/medical_app.py --checkpoint / --root`` set both).
"""
import os
import threading
import time

import numpy as np

from cmas.medical import TOOTHFAIRY2_GROUPS, MedicalPack
from cmas.medical import class_names as _class_names
from cmas.sites import SITES, site_parts

CKPT = os.environ.get("CMAS_MEDSAM3_CKPT") or os.environ.get("CMAS_MSAM3_CKPT")   # None: cmas.medical's default path
PACK_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "packs_medical")
PRESETS = {  # label -> (file, dataset key in class_names.json)
    "RAOS (CT, 19 organs)": ("raos", "RAOS"),
    "MRISegmenter (MRI, 33 structures)": ("mrisegmenter", "MRISEG"),
    "ToothFairy2 (CBCT, 14 label groups)": ("toothfairy2", "ToothFairy2"),
}
DEFAULT_SITE = "encoder.0.cross_attn"     # < 3 supports: no leave-one-out search possible
MIN_FREE_GB_LOAD = 8.0                    # model 3.4 GB + activations / optimisation (~6 GB peak measured)
MIN_FREE_GB_RUN = 2.5
IDLE_UNLOAD_S = 20 * 60
ARM_OVERHEAD_S = 7.0                      # per one-pass run: frames + detector state of the whole volume (measured)

# ------------------------------------------------------------------------------------------------- preprocessing
# CT windows (HU). "abdomen" = the window of our RAOS conversion and of the CVPR25 abdominal CT npz (L40 W400).
CT_WINDOWS = {"CT abdomen / soft tissue [-160, 240] HU": (-160.0, 240.0),
              "CT bone [-450, 1050] HU": (-450.0, 1050.0),
              "CT lung [-1350, 150] HU": (-1350.0, 150.0),
              "CT brain [0, 80] HU": (0.0, 80.0)}
MR_PRESET = "MRI / CBCT / other: 0.5-99.5 percentile per volume"
ASIS_PRESET = "as stored (npz already uint8, e.g. CVPR25 npz)"
AUTO_PRESET = "auto: uint8 as stored; HU-range CT -> abdomen window [-160, 240]; else 0.5-99.5 percentile"
PREPROC_CHOICES = [AUTO_PRESET, ASIS_PRESET] + list(CT_WINDOWS) + [MR_PRESET]
# RAOS raw NIfTIs are LPS and our RAOS conversion kept them as stored; MRISegmenter was reoriented to LPS. So LPS is the
# orientation of every support / training volume we used (axial slices: patient right on the image left, anterior up).
ORIENT_CHOICES = ["reorient to LPS (as our RAOS / MRISegmenter data)", "as stored in the file"]


class Volume:
    """img (z, y, x) uint8, spacing (x, y, z) mm, optional labels (z, y, x) int, and what is needed to write a label map
    back in the input's own geometry (NIfTI affine + orientation transform)."""

    def __init__(self, img, spacing, labels=None, affine=None, ornt=None, src_shape=None, name="volume", note=""):
        self.img, self.spacing, self.labels = img, np.asarray(spacing, float), labels
        self.affine, self.ornt, self.src_shape, self.name, self.note = affine, ornt, src_shape, name, note


def _is_nifti(p):
    return p.endswith(".nii") or p.endswith(".nii.gz")


def _stem(p):
    b = os.path.basename(p)
    for s in (".nii.gz", ".nii", ".npz"):
        if b.endswith(s):
            return b[:-len(s)]
    return b


def _intensity(a, preset, custom=None):
    """(uint8 volume, note on what was applied + the file's intensity range)."""
    a = np.asarray(a)
    lo_f, hi_f = float(np.min(a)), float(np.max(a))
    out, note = _intensity_core(a, preset, custom)
    unit = " HU" if out is not a and lo_f < -500 else ""
    return out, f"{note}; intensity range of the file [{lo_f:.4g}, {hi_f:.4g}]{unit}"


def _intensity_core(a, preset, custom=None):
    if preset == AUTO_PRESET:
        if a.dtype == np.uint8:
            preset = ASIS_PRESET
        elif float(np.percentile(a, 1)) < -500:                       # air at about -1000: Hounsfield units
            lo, hi = CT_WINDOWS["CT abdomen / soft tissue [-160, 240] HU"]
            x = np.clip(a.astype(np.float32), lo, hi)
            return (np.round((x - lo) / (hi - lo) * 255).astype(np.uint8),
                    "auto: CT in HU -> abdomen window [-160, 240] HU -> uint8 (as the RAOS npz)")
        else:
            preset = MR_PRESET
    if preset == ASIS_PRESET:
        if a.dtype == np.uint8:
            return a, "used as stored (uint8)"
        preset = MR_PRESET                                       # non-uint8 data cannot be used as is
    if preset in CT_WINDOWS or preset == "custom":
        lo, hi = CT_WINDOWS.get(preset, custom)
        if a.dtype == np.uint8:
            return a, f"input already uint8: window {lo:g}..{hi:g} HU NOT applied, used as stored"
        x = np.clip(a.astype(np.float32), lo, hi)
        return np.round((x - lo) / (hi - lo) * 255).astype(np.uint8), f"CT window [{lo:g}, {hi:g}] HU -> uint8"
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [0.5, 99.5])                         # = scripts/prepare_mriseg.py (CVPR MR preprocessing)
    return (np.round((np.clip(a, lo, hi) - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8),
            f"0.5-99.5 percentile clip ({lo:.4g}..{hi:.4g}) -> uint8")


def load_volume(path, preset=AUTO_PRESET, orient=ORIENT_CHOICES[0], label_path=None, want_labels=True):
    """NIfTI (.nii / .nii.gz; data (x, y, z) -> (z, y, x) as our conversions) or CVPR npz (imgs, [gts], spacing).
    label_path: separate label map (NIfTI or npz 'gts'); for an npz image its own 'gts' is used if present."""
    labels, affine, ornt, src_shape = None, None, None, None
    if _is_nifti(path):
        import nibabel as nib
        im = nib.load(path)
        a = np.asarray(im.dataobj)
        if a.ndim == 4:
            a = a[..., 0]
        src_shape, affine = a.shape, im.affine
        if orient == ORIENT_CHOICES[0]:
            from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
            ornt = ornt_transform(io_orientation(im.affine), axcodes2ornt(("L", "P", "S")))
            a = apply_orientation(a, ornt)
            new_aff = im.affine @ nib.orientations.inv_ornt_aff(ornt, src_shape)
            spacing = np.sqrt((new_aff[:3, :3] ** 2).sum(0))
        else:
            spacing = np.asarray(im.header.get_zooms()[:3], float)
        img, note = _intensity(a, preset)
        img = np.ascontiguousarray(img.transpose(2, 1, 0))
    else:
        with np.load(path, allow_pickle=True) as z:
            img, note = _intensity(z["imgs"], preset)
            spacing = np.asarray(z["spacing"], float) if "spacing" in z else np.ones(3)
            if want_labels and "gts" in z and label_path is None:
                labels = np.asarray(z["gts"]).astype(np.int32)
    if label_path is not None:
        labels = load_labels(label_path, orient, ornt)
    if labels is not None and labels.shape != img.shape:
        raise ValueError(f"label map {labels.shape} does not match the image {img.shape} (z, y, x) of {os.path.basename(path)}")
    if img.ndim != 3:
        raise ValueError(f"{os.path.basename(path)}: expected a 3D volume, got {img.shape}")
    return Volume(img, spacing, labels, affine, ornt, src_shape, _stem(path), note)


def volume_depth(path):
    """Number of axial slices without loading the voxels (None if unreadable)."""
    try:
        if _is_nifti(path):
            import nibabel as nib
            return int(nib.load(path).shape[2])
        with np.load(path, allow_pickle=True) as z:
            return int(z["imgs"].shape[0])
    except Exception:                                                  # noqa: BLE001
        return None


def load_labels(path, orient=ORIENT_CHOICES[0], ornt=None):
    if _is_nifti(path):
        import nibabel as nib
        lb = nib.load(path)
        a = np.asarray(lb.dataobj)
        if orient == ORIENT_CHOICES[0]:
            from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
            t = ornt if ornt is not None else ornt_transform(io_orientation(lb.affine), axcodes2ornt(("L", "P", "S")))
            a = apply_orientation(a, t)
        return np.ascontiguousarray(np.rint(a).astype(np.int32).transpose(2, 1, 0))
    with np.load(path, allow_pickle=True) as z:
        key = "gts" if "gts" in z else ("segs" if "segs" in z else list(z.keys())[0])
        return np.asarray(z[key]).astype(np.int32)


def save_labels(vol, seg, out_stem):
    """Writes <out_stem>.nii.gz (input geometry if the input was NIfTI, else diag(spacing)) and <out_stem>.npz (segs,
    spacing; (z, y, x) like the CVPR npz). Returns the two paths."""
    import nibabel as nib
    seg = np.asarray(seg, np.uint8)
    np.savez_compressed(out_stem + ".npz", segs=seg, spacing=vol.spacing)
    a = seg.transpose(2, 1, 0)                                     # (x, y, z) in the (possibly reoriented) frame
    if vol.affine is not None:
        aff = vol.affine
        if vol.ornt is not None:                                   # undo the LPS reorientation (stored -> LPS inverse)
            from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
            a = apply_orientation(a, ornt_transform(axcodes2ornt(("L", "P", "S")), io_orientation(vol.affine)))
    else:
        aff = np.diag(list(vol.spacing) + [1.0])
    nib.save(nib.Nifti1Image(np.ascontiguousarray(a), aff), out_stem + ".nii.gz")
    return out_stem + ".nii.gz", out_stem + ".npz"


def parse_classes(text):
    """'16: Left head of femur' per line ('1,2: kidneys' merges label values). Returns [(class_id, [values], name)];
    class_id = first label value (used as the label in the predictions)."""
    out = []
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        if ":" not in line:
            raise ValueError(f"class line '{line}' must look like '16: Left head of femur'")
        v, name = line.split(":", 1)
        vals = [int(x) for x in v.replace(";", ",").split(",") if x.strip()]
        if not vals or not name.strip():
            raise ValueError(f"class line '{line}': need label value(s) and a name")
        out.append((vals[0], vals, name.strip()))
    if len({c for c, _, _ in out}) != len(out):
        raise ValueError("two class lines share the same first label value")
    return out


def remap(labels, classes):
    out = np.zeros(labels.shape, np.int32)
    for c, vals, _ in classes:
        out[np.isin(labels, vals)] = c
    return out


PP_NONE, PP_LCC3D, PP_ZRUN, PP_SMALL = ("none (paper)", "largest 3D connected component",
                                       "largest connected component along z", "remove components < N voxels")
PP_CHOICES = (PP_NONE, PP_LCC3D, PP_ZRUN, PP_SMALL)
PP_SHORT = {PP_NONE: "none", PP_LCC3D: "largest 3D component", PP_ZRUN: "longest z-run of slices",
            PP_SMALL: "components < {n} voxels removed"}


def pp_label(mode, min_vox=100):
    return PP_SHORT.get(mode or PP_NONE, "none").format(n=int(min_vox or 0))


def postprocess(seg, ids, mode, min_vox=100):
    """Per-class post-processing of a (z, y, x) label volume (a copy; ``seg`` is not changed). mode (PP_CHOICES):
    PP_NONE = as predicted (the paper); PP_LCC3D = keep the largest 26-connected 3D component of each class;
    PP_ZRUN = keep the longest run of consecutive axial slices containing the class (ties: more voxels), all 2D
    components of the kept slices; PP_SMALL = drop 26-connected components with fewer than ``min_vox`` voxels."""
    from scipy import ndimage as ndi
    seg = np.asarray(seg)
    if mode in (None, PP_NONE):
        return seg
    out = seg.copy()
    st = np.ones((3, 3, 3), bool)
    for c in ids:
        m = seg == int(c)
        if not m.any():
            continue
        if mode == PP_ZRUN:
            per = m.sum((1, 2))
            on = np.flatnonzero(per > 0)
            runs = np.split(on, np.flatnonzero(np.diff(on) > 1) + 1)
            best = max(runs, key=lambda r: (len(r), int(per[r].sum())))
            keep = np.zeros_like(m)
            keep[best[0]:best[-1] + 1] = m[best[0]:best[-1] + 1]
        else:
            lab, n = ndi.label(m, structure=st)
            if n <= 1 and mode == PP_LCC3D:
                continue
            size = np.bincount(lab.ravel())
            size[0] = 0
            keep = lab == int(np.argmax(size)) if mode == PP_LCC3D else (size >= int(min_vox or 0))[lab] & m
        out[m & ~keep] = 0
    return out


def dice3d(gt, seg, ids):
    res = {}
    for c in ids:
        g, s = gt == c, seg == c
        n = int(g.sum()) + int(s.sum())
        res[int(c)] = {"dice": (2.0 * int((g & s).sum()) / n) if n else float("nan"), "gt_vox": int(g.sum()),
                       "pred_vox": int(s.sum())}
    return res



def tf2_groups():
    """ToothFairy2: the paper's 14 label groups {group id: [raw label values]}."""
    return {int(g): [int(i) for i in v] for g, v in TOOTHFAIRY2_GROUPS.items()}


# ------------------------------------------------------------------------------------------------- packs
def class_names(ds):
    return _class_names(ds)


PACK_INFO = ("r", "dataset", "search", "steer", "modality", "volumes", "label_values", "site_choice")


def load_pack(path_or_preset, kind=None):
    """Preset label (PRESETS) + kind ('cmas_text' | 'reverse_click') or a .pt path (shipped pack, research vec.pt or a pack
    saved by the demo), read with ``MedicalPack.load``. Returns the demo's pack dict:
    {target, parts, alpha, vectors {c: {part: fp32 tensor (alpha-scaled)}}, names {c: prompt}, kind, dataset, ...}."""
    if path_or_preset in PRESETS:
        f, ds = PRESETS[path_or_preset]
        mp = MedicalPack.load(os.path.join(PACK_DIR, f"{f}_{kind}.pt"))
        names = class_names(ds)
        src = f"paper preset {os.path.basename(f)}_{kind}.pt"
    else:
        mp = MedicalPack.load(path_or_preset)
        names = dict(mp.names)
        ds = mp.info.get("dataset", "custom")
        src = os.path.basename(path_or_preset)
        if not names:                                              # a paper vec.pt: names via the dataset if known
            for _, (_, d) in PRESETS.items():
                if d == ds:
                    names = class_names(d)
        if not names:
            names = {int(c): f"class {c}" for c in mp.vectors}
    if mp.site is None:
        raise ValueError(f"{src}: the pack has no steering site")
    v = mp.info
    return {"target": mp.site, "parts": site_parts(mp.site), "alpha": float(mp.alpha) if mp.alpha is not None else None,
            "r": v.get("r", 1.0), "vectors": mp.vectors, "names": names, "kind": mp.kind or kind, "dataset": ds,
            "source": src, "search": v.get("search"), "steer": v.get("steer", True),
            "modality": v.get("modality"), "volumes": v.get("volumes"),
            "label_values": {int(c): list(x) for c, x in (v.get("label_values") or {}).items()} or None}


def with_site(pack, site):
    """Copy of a pack built in this demo switched to another site of its leave-one-out ranking: class vectors and alpha
    recomputed from the session's collection DB (``cmas.medical.build.class_vectors``; no re-collection). The
    copy records site_choice {"auto": the search's pick, "chosen": site, "by": "user" | "auto"} and steer = LOO gain > 0
    of that site."""
    from cmas.medical import build as B
    db, used = pack.get("_db"), pack.get("_used")
    if db is None:
        raise ValueError("this pack has no collection data in this session (only packs built here can switch site)")
    vec, alpha = B.class_vectors(db, used, site, 1.0)
    if alpha is None:
        raise ValueError(f"no usable vector at {site}")
    auto = (pack.get("site_choice") or {}).get("auto", pack["target"])
    gain = next((r["gain"] for r in pack.get("_ranking") or [] if r["site"] == site), None)
    out = dict(pack)
    out.update(target=site, parts=site_parts(site), alpha=alpha,
               vectors={c: {q: (alpha * x).float() for q, x in d.items()} for c, d in vec.items()},
               # the user's explicit choice is applied (with a warning if its LOO gain <= 0); the auto pick keeps the rule
               steer=True if site != auto else bool(gain is None or gain > 0),
               site_choice={"auto": auto, "chosen": site, "by": "auto" if site == auto else "user"})
    out["search"] = dict(pack.get("search") or {}, chosen_gain=gain)
    return out


def to_medical_pack(pack, vectors=None):
    """Demo pack dict (or its site / alpha with other ``vectors``) -> MedicalPack."""
    return MedicalPack(pack["target"], pack["alpha"], pack["vectors"] if vectors is None else vectors,
                       pack.get("kind") or "cmas_text", dict(pack.get("names") or {}),
                       {k: pack.get(k) for k in PACK_INFO})


def save_pack(pack, path):
    """fp16 alpha-scaled vectors (``MedicalPack.save(half=True)``, the format of the shipped packs)."""
    to_medical_pack(pack).save(path, half=True)
    return path


# ------------------------------------------------------------------------------------------------- engine
class Busy(RuntimeError):
    pass


class Engine:
    """One Medical-SAM3 model on the GPU, loaded lazily (memory-gated) and unloaded after IDLE_UNLOAD_S idle seconds.

    All GPU work, the model build included, runs on ONE dedicated thread (self.pool): Medical-SAM3's
    Sam3TrackerPredictor.__init__ enters torch.autocast(cuda, bfloat16) and never leaves it ("keep using for the entire
    model process"). Autocast is thread-local, so the paper's single-threaded runs always ran under it, while a gradio
    worker thread would not (and fails with bf16 / fp32 mismatches). Public methods hand the work to that thread and
    relay its progress messages to the caller's thread (gradio's progress tracker is bound to the request thread)."""

    def __init__(self, checkpoint=CKPT, root=None):
        from concurrent.futures import ThreadPoolExecutor
        self.checkpoint, self.root = checkpoint, root
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="msam3-gpu")
        self.lock = threading.Lock()
        self.msam3 = None
        self.proc = None
        self.last_used = time.time()
        self.t_detect = 0.066                                      # s per detector call (running estimate, RTX 5090)
        threading.Thread(target=self._idle_loop, daemon=True).start()

    @property
    def model(self):
        return None if self.msam3 is None else self.msam3.model

    # -- lifecycle
    def free_gb(self):
        import torch
        return torch.cuda.mem_get_info()[0] / 1e9

    def ensure(self, progress=None):
        """Load the model if needed (caller holds self.lock)."""
        self.last_used = time.time()
        if self.msam3 is not None:
            if self.free_gb() < MIN_FREE_GB_RUN:
                raise Busy(f"only {self.free_gb():.1f} GB GPU memory free (other jobs on the GPU); try again later")
            return
        free = self.free_gb()
        if free < MIN_FREE_GB_LOAD:
            raise Busy(f"only {free:.1f} GB GPU memory free, the model needs ~{MIN_FREE_GB_LOAD:.0f} GB; try again later")
        if progress:
            progress(0.0, desc="loading Medical-SAM3 (checkpoint8, ~20 s)")
        from cmas.medical.backend import DetectorProcessor, MedicalSam3
        # no_prefetch: the detector runs only the requested frame (same output, half the detector passes)
        msam3 = MedicalSam3.load(self.checkpoint, root=self.root, no_prefetch=True)
        for p in msam3.model.parameters():
            p.requires_grad_(False)
        self.proc = DetectorProcessor(msam3.detector, msam3.device)   # top-1 fallback of text_click (no hooks)
        self.msam3 = msam3

    def _idle_loop(self):
        while True:
            time.sleep(60)
            if self.msam3 is not None and time.time() - self.last_used > IDLE_UNLOAD_S:
                self.pool.submit(self._unload)

    def _unload(self):
        import torch
        if self.msam3 is None or time.time() - self.last_used <= IDLE_UNLOAD_S:
            return
        self.msam3, self.proc = None, None
        torch.cuda.empty_cache()

    def _call(self, fn, *args, progress=None, **kw):
        """Run fn on the GPU thread; progress(frac, desc) calls are queued there and replayed here."""
        import queue
        q = queue.Queue()
        fut = self.pool.submit(fn, *args, progress=(lambda f, desc=None: q.put((f, desc))) if progress else None, **kw)
        while True:
            try:
                f, desc = q.get(timeout=0.3)
                progress(f, desc=desc)
                continue
            except queue.Empty:
                pass
            if fut.done():
                while not q.empty():
                    f, desc = q.get_nowait()
                    progress(f, desc=desc)
                return fut.result()

    def build_pack(self, supports, classes, kind="cmas_text", progress=None, slices="middle"):
        return self._call(self._build_pack, supports, classes, kind, progress=progress, slices=slices)

    def count_pairs(self, supports, classes, slices="middle"):
        """Number of (support volume, class, slice) pairs a label-map build would use (no GPU)."""
        from cmas.medical import support_clicks
        names = [c for c, _, _ in classes]
        return sum(len(support_clicks(remap(v.labels, classes), names, 0, slices)) for v in supports)

    def estimate_build_s(self, n_pairs, n_supports):
        """Rough build time on an RTX 5090 (measured 2026-11-18, spleen supports: 3 / 9 / 42 pairs took 24 / 60 / 270 s):
        ~3 s per pair for the optimisation + ~3.5 s per pair for the leave-one-out search over 52 sites (>= 3 supports)."""
        return 3.0 * n_pairs + (3.5 * n_pairs if n_supports >= 3 else 0.0) + (20 if self.msam3 is None else 0)

    def build_pack_from_units(self, units, name, kind="cmas_text", progress=None, optimise=True):
        """units: [{"img": 2D uint8 slice, "mask": 2D bool, "volume": str, "z": int, "clicks": [(x, y, label)]}] ->
        (pack, grid), class id 1. optimise=False: each unit's vector from the user's own clicks (all of them, positive and
        negative, no optimisation; ``cmas.medical.build.collect(optimise=False)``)."""
        return self._call(self._build_pack, [], [(1, [1], name)], kind, progress=progress, units=units, optimise=optimise)

    def text_click(self, img2d, text, points, labels):
        return self._call(self._text_click, img2d, text, points, labels)

    def _text_click(self, img2d, text, points, labels, progress=None):
        """Medical-SAM3 detector pass with the organ name + the user's clicks (positive / negative) on one slice: the
        mask Medical-SAM3 outputs (union of its objects: score > 0.5, new objects >= 0.7, hole filling); if it outputs
        nothing, the top-1 query (highest score, its mask > 0) as a labelled fallback. Returns (mask, source, t)."""
        import torch
        with self.lock:
            self.ensure()
            t0 = time.time()
            ms = self.msam3
            state, _, frames, shape = self._state(img2d[None], [0])
            with torch.inference_mode():
                o = ms.detect(state, 0, text, hw=shape, points=list(points), labels=list(labels))
                m = ms.mask_of(o, shape)
                src = f"Medical-SAM3 output ({0 if o.get('out_binary_masks') is None else len(o['out_binary_masks'])} object(s))"
                if not m.any():
                    st = self.proc.encode_image(frames[0])
                    out = self.proc.ground(st, text, [list(p) for p in points], [int(l) for l in labels])
                    ml, _ = self.proc.logits_scores(out, st)
                    sc = out["pred_logits"][0].sigmoid()
                    if not getattr(ms.detector, "supervise_joint_box_scores", False):   # SAM3's presence rule
                        sc = sc * out["presence_logit_dec"][0].sigmoid()
                    sc = sc.squeeze(-1)
                    q = int(sc.argmax())
                    m = (ml[q] > 0).float().cpu().numpy().astype(bool)
                    if m.shape != shape:
                        from PIL import Image
                        from cmas.medical.backend import to_shape
                        m = to_shape(m.astype(np.uint8), shape, Image.Resampling.NEAREST).astype(bool)
                    src = f"top-1 fallback (no object > 0.5; best query score {float(sc[q]):.2f})"
            del state
            self.last_used = time.time()
            return m, src, time.time() - t0

    def run_volume(self, vol, classes, pack, steer=True, progress=None):
        return self._call(self._run_volume, vol, classes, pack, steer, progress=progress)

    def click_slice(self, img2d, points, labels, pack, c):
        return self._call(self._click_slice, img2d, points, labels, pack, c)

    def status(self):
        try:
            free = self.free_gb()
        except Exception as e:                                     # noqa: BLE001
            return f"GPU not available ({e})"
        return (f"model {'loaded' if self.msam3 is not None else 'not loaded (loads on first use, ~20 s)'}; "
                f"GPU free {free:.1f} GB")

    # -- helpers
    def _state(self, imgs, zs):
        """Detector state over the given slices only (every slice is its own single-frame input in Medical-SAM3's
        detector path, so a sub-volume state gives the same per-slice outputs). Returns state, {z: frame idx}, frames."""
        frames, shape = self.msam3.frames(imgs[list(zs)])
        state = self.msam3.init_state(frames)
        return state, {z: i for i, z in enumerate(zs)}, frames, shape

    # -- pack building (CMAS: click -> text; reverse: text -> click)
    def _build_pack(self, supports, classes, kind="cmas_text", progress=None, units=None, slices="middle", optimise=True):
        """supports: [Volume with labels]; classes: parse_classes output. Paper protocol (cmas.medical.build): per support
        and class the middle slice of the class extent, seeded raw click (seed 0), optimised click (CMAS) or optimised
        text + click (reverse), 40 Adam steps lr 0.1, all pairs kept; vectors at every site; >= 3 supports:
        leave-one-support-out middle-slice search over the 54 sites (decoder.i.block replaces .queries/.presence), top
        gain, steer only if > 0; < 3 supports: DEFAULT_SITE. alpha = mean rms(a) / mean rms(V_c); one site + one
        alpha for all classes."""
        import pandas as pd
        from cmas.medical import build as B
        with self.lock:
            self.ensure(progress)
            t_start = time.time()
            names = {c: n for c, _, n in classes}
            if units is not None:
                # "build from clicks": every accepted slice is one support unit (its own LOO fold) of class 1, with the
                # mask Medical-SAM3 produced from the user's clicks as the target; the optimised click starts from the
                # same seeded random mask pixel as the label-map path (clicks_for, seed 0)
                data = [(u["img"][None], (np.asarray(u["mask"], bool)[None]).astype(np.int32) * classes[0][0]) for u in units]
                labels = [f"{u['volume']} slice {u['z'] + 1}" for u in units]
            else:
                data = [(v.img, remap(v.labels, classes)) for v in supports]
                labels = [s.name for s in supports]
            cases = [f"s{i + 1}" for i in range(len(data))]
            sup = [(case, imgs, g) for case, (imgs, g) in zip(cases, data) if (g > 0).any()]   # supports with >= 1 pair
            if not sup:
                raise ValueError("none of the chosen label values occurs in the support label maps")
            verb = ("optimising click" if optimise else "using your clicks (no optimisation)") if kind == "cmas_text" \
                else "optimising text + click"
            given = None
            if units is not None and not optimise:
                given = {(f"s{i + 1}", classes[0][0], 0): ([(x, y) for x, y, _ in u.get("clicks", [])],
                                                           [int(l) for _, _, l in u.get("clicks", [])])
                         for i, u in enumerate(units) if u.get("clicks")}

            def p_collect(i, n, pr):
                if progress:
                    progress(0.05 + 0.6 * i / n, desc=f"support {pr['volume']}: {verb} for "
                                                      f"'{names[pr['class_id']]}' (slice {pr['slice'] + 1}, pair {i + 1}/{n})")

            db = B.collect(self.msam3, sup, names, kind, SITES, 0, 40, 0.1, log=None, progress=p_collect, subvolume=True,
                           slices=slices, optimise=optimise, clicks=given)
            t_collect = time.time() - t_start
            used = [c for c in cases if c in db["an"]]
            pairs = [{"support": p["volume"], "class_id": p["class_id"], "class": names[p["class_id"]],
                      "slice": p["slice"] + 1, "click_xy": (round(p["click"][0]), round(p["click"][1])),
                      "dice_a": p["dice_text"] if kind == "cmas_text" else p["dice_click"],
                      "dice_b": p["dice_click"] if kind == "cmas_text" else p["dice_src"],
                      "dice_opt_proxy": p["dice_opt_proxy"]} for p in db["pairs"]]
            # ---- site search
            grid, steer_ok, delta, base_dice, ranking = None, True, None, None, []
            if len(used) >= 3:
                def p_search(j, n, s):
                    if progress:
                        progress(0.65 + 0.33 * j / n, desc=f"leave-one-support-out site search: {s or 'none'} ({j + 1}/{n})")

                res = B.loo_search(self.msam3, db, sup, names, SITES, 1.0, 0, log=None, progress=p_search, subvolume=True,
                                   slices=slices)
                rows = pd.DataFrame(res["rows"])
                base_dice = float(rows[rows.site.isna()].dice.mean())
                out = []
                for rk in res["ranking"]:                           # sorted by LOO gain (stable, SITES order on ties)
                    x = rows[rows.site == rk["site"]]
                    out.append({"site": rk["site"], "alpha": float(x.alpha.mean()), "LOO Dice": float(x.dice.mean()),
                                "LOO gain": rk["delta"], "supports up": rk["vols_up"]})
                grid = pd.DataFrame(out)
                ranking = [{"site": rk["site"], "gain": rk["delta"], "up": rk["up"], "down": rk["down"],
                            "alpha": o["alpha"]} for rk, o in zip(res["ranking"], out)]
                site, delta = grid.iloc[0].site, float(grid.iloc[0]["LOO gain"])
                steer_ok = delta > 0
            else:
                site = DEFAULT_SITE
            vec, alpha = B.class_vectors(db, used, site, 1.0)
            if alpha is None:
                raise RuntimeError(f"no usable vector at {site}")
            pack = {"target": site, "parts": site_parts(site), "alpha": alpha, "r": 1.0, "kind": kind, "dataset": "custom",
                    "names": names, "vectors": {c: {q: (alpha * x).float() for q, x in d.items()} for c, d in vec.items()},
                    "steer": steer_ok, "volumes": labels, "source": "built in the demo",
                    "search": {"n_supports": len(used), "loo": len(used) >= 3, "gain": delta, "base_dice": base_dice,
                               "slices": slices, "n_pairs": len(pairs), "optimise": optimise,
                               "units": units is not None,
                               "pairs": pairs, "t_collect_s": round(t_collect, 1),
                               "t_total_s": round(time.time() - t_start, 1)},
                    "site_choice": {"auto": site, "chosen": site, "by": "auto"},
                    # kept in the session only (not saved): lets the user switch the site without re-collecting
                    "_db": db, "_used": used, "_ranking": ranking}
            self.last_used = time.time()
            return pack, grid

    # -- volume inference (Table 2 path)
    def estimate_s(self, depth, n_classes, arms=2):
        return arms * (ARM_OVERHEAD_S + n_classes * depth * self.t_detect) + (20 if self.msam3 is None else 0)

    def _run_volume(self, vol, classes, pack, steer=True, progress=None, tta=None):
        """Text-only and text + CMAS one-pass runs (MedicalSam3.segment_volume: every slice, one class per call,
        pixel-score merge). classes: {class_id: prompt}. Returns {'text': seg, 'cmas': seg}, timings.
        tta = {"pack": MedicalPack of per-case vectors {c: {part: alpha * V_case}}, "click": {c: [(z, detector output of
        text + clicks on z), ...]}}: the second arm steers class c with its per-case vector on every slice and uses the
        text + clicks output on each clicked slice (paper supplement TTA, variant a) instead of the pack's vectors."""
        import torch
        from cmas.medical import MedicalSteerer
        with self.lock:
            self.ensure(progress)
            ms = self.msam3
            prompts = {int(c): n for c, n in classes.items()}
            D = vol.img.shape[0]
            total = 2 * len(classes) * D
            out, times = {}, {}
            for k, arm in enumerate(("text", "cmas")):
                t0 = time.time()

                def prog(n, k=k):
                    i = k * total // 2 + n
                    if progress and i % 8 == 0:
                        progress(i / total, desc=f"{'text-only' if k == 0 else ('text + TTA' if tta else 'text + CMAS')}: "
                                                 f"{i}/{total} detector calls")

                if arm == "text":
                    seg = ms.segment_volume(vol.img, prompts, progress=prog)
                else:
                    mp = tta["pack"] if tta else (to_medical_pack(pack) if steer and pack is not None else None)
                    outputs = {(c, z): o for c, zo in tta["click"].items() for z, o in zo} if tta else None
                    if mp is None:
                        seg = ms.segment_volume(vol.img, prompts, progress=prog)
                    else:
                        with MedicalSteerer(ms, mp) as st:
                            seg = ms.segment_volume(vol.img, prompts, on_class=st.set_class, outputs=outputs, progress=prog)
                out[arm], times[arm] = seg, time.time() - t0
            torch.cuda.empty_cache()
            per_call = max(0.01, (sum(times.values()) - 2 * ARM_OVERHEAD_S) / max(1, total))
            self.t_detect = 0.5 * self.t_detect + 0.5 * per_call
            self.last_used = time.time()
            return out, times

    # -- test-time adaptation with per-case vectors (paper supplement, scripts/tta_case_vectors_medical.py)
    def tta_run(self, vol, classes, clicks, site=None, alpha=None, progress=None, pack_vectors=None):
        return self._call(self._tta_run, vol, classes, clicks, site, alpha, progress=progress, pack_vectors=pack_vectors)

    def _tta_run(self, vol, classes, clicks, site=None, alpha=None, progress=None, pack_vectors=None):
        """classes {c: organ text}; clicks {c: [(z, [(x, y)], [labels]), ...]} (one or more clicked slices per class; a
        single (z, pts, labels) tuple is accepted too). Per clicked class (``build.mean_case_vector``): on each clicked
        slice v_z = act(text + its clicks) - act(text) at the site (first detector forward, no optimisation), class
        vector V = mean_z v_z. site/alpha: those of the chosen paper pack (alpha * V, as the supplement's t2 arm); site
        None -> DEFAULT_SITE with the magnitude-matching alpha = mean_c [mean_z rms(a_z)] / mean_c rms(V_c) (the supplement's rms
        arm). Every clicked slice keeps its own text + clicks output; the other slices of the class are text-only +
        alpha * V. Classes without clicks: text-only in both arms. Then text-only vs text + TTA over the whole volume
        (_run_volume). One clicked slice per class = the single-slice TTA. pack_vectors {c: {part: unscaled V_c}}
        (optional, at the same site): V = mean(case vector, pack V_c) for those classes. Returns segs, times, info."""
        from cmas.medical import build as B
        with self.lock:
            self.ensure(progress)
            s = site or DEFAULT_SITE
            vec, outs, ra, rv, zs = {}, {}, {}, {}, {}
            for c, ck in clicks.items():
                ck = [ck] if isinstance(ck, tuple) else list(ck)
                sc = {int(z): (pts, labs) for z, pts, labs in ck}
                vec[c], ra[c], rv[c], o = B.mean_case_vector(self.msam3, vol.img, classes[c], sc, s)
                pv = (pack_vectors or {}).get(c)
                if pv:
                    if set(pv) != set(vec[c]):
                        raise ValueError(f"the pack's class vector is not at site {s}")
                    vec[c] = {q: (x + pv[q].to(device=x.device, dtype=x.dtype)) / 2 for q, x in vec[c].items()}
                outs[c] = sorted(o.items())
                zs[c] = sorted(sc)
            rule = "pack alpha"
            if site is None or alpha is None:
                alpha = float(np.mean(list(ra.values())) / max(1e-8, np.mean(list(rv.values())))) if vec else 0.0
                rule = "rms rule on the case vectors"
            mp = MedicalPack(s, alpha, {c: {q: alpha * x for q, x in d.items()} for c, d in vec.items()}, "cmas_text")
            tta = {"pack": mp, "click": outs}
        segs, times = self._run_volume(vol, classes, None, True, progress, tta=tta)
        info = {"site": s, "alpha": alpha, "alpha_rule": rule, "slices": zs, "with_pack_vc": sorted(pack_vectors or {}),
                "rms_v": {c: rv[c] for c in rv}, "rms_a": {c: ra[c] for c in ra}}
        return segs, times, info

    # -- single-slice click prediction (reverse steering)
    def _click_slice(self, img2d, points, labels, pack, c, progress=None):
        """click only (blue) and click only + reverse vector (green) on one slice. Returns (mask_click, mask_vec, t)."""
        import torch
        from cmas.medical import MedicalSteerer
        with self.lock:
            self.ensure()
            t0 = time.time()
            ms = self.msam3
            state, idx, _, shape = self._state(img2d[None], [0])
            pts, labs = list(points), [int(l) for l in labels]
            with MedicalSteerer(ms, to_medical_pack(pack)) as st, torch.inference_mode():
                a = ms.mask_of(ms.detect(state, 0, None, hw=shape, points=pts, labels=labs), shape)
                st.set_class(c)
                b = ms.mask_of(ms.detect(state, 0, None, hw=shape, points=pts, labels=labs), shape)
                st.off()
            del state
            self.last_used = time.time()
            return a, b, time.time() - t0
