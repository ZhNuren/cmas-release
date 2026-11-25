"""CMAS on Medical-SAM3 (3D CT / MRI): PRECOMPUTED paper test predictions + two LIVE tabs, text-only vs text + CMAS.

    python demo/medical_app.py --manifest /path/medical_demo_manifest.json [--port 7861] [--host 127.0.0.1] \
        [--checkpoint checkpoint_3D_checkpoint8.pt] [--root third_party/Medical-SAM3] [--cache-dir DIR] [--no-live]
    (manifest from demo/make_medical_manifest.py; it holds local paths only, no images or predictions)

For one test volume and the selected organs it shows a slice viewer (ground truth | text-only | text + CMAS, axial /
coronal / sagittal) and rotatable 3D surface meshes of the same three label maps, plus the per-organ 3D Dice of the
stored predictions. That tab runs no model: it reads the paper's precomputed outputs. The server binds to localhost only.
The LIVE tabs (demo/medical_live.py, GPU) run Medical-SAM3 itself through the release package cmas.medical (needs the
Medical-SAM3 clone + checkpoint: --root / --checkpoint or MEDICAL_SAM3_ROOT / CMAS_MEDSAM3_CKPT): CMAS on your own
supports / target volume, and click-only annotation with reverse (text -> click) steering. --no-live drops them.
Research use only: not for clinical diagnosis or treatment.
"""
import argparse
import json
import os
import threading
import time
from collections import OrderedDict

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

YELLOW, BLUE, GREEN = (250, 210, 30), (40, 120, 230), (40, 200, 70)
METHODS = (("gt", "ground truth", YELLOW), ("text", "text-only", BLUE), ("cmas", "text + CMAS", GREEN))
# organ colours for the 3D view, assigned in the order of the selected organs (same organ = same colour in all three
# plots; distinct colours among the selected organs)
PALETTE = ["#e6194b", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#9a6324", "#ffe119", "#469990",
           "#000075", "#808000", "#fabed4"]
MAX_CACHED_CASES = 4
MIN_BOX_PX = 12              # connected regions smaller than this (pixels, before upscaling) get no box / label


# ------------------------------------------------------------------------------------------------- drawing helpers
def _font(px):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(f, px)
        except OSError:
            pass
    return ImageFont.load_default(size=px)


def _outline(m, width):
    return m & ~ndi.binary_erosion(m, iterations=width)


def render_panel(gray, masks, color, gt_masks=None, labels_gt=False, min_side=560, row_scale=1.0):
    """gray: 2D uint8 slice; masks: [(name, 2D bool)] drawn as tint + outline + one labelled box per connected region
    (box colour = method colour, label = organ name); gt_masks: [(name, 2D bool)] drawn as yellow outlines (+ dashed
    'GT: <organ>' boxes if labels_gt). row_scale stretches rows (coronal / sagittal: slice thickness / pixel size)."""
    h, w = gray.shape
    k = max(1, int(np.ceil(min_side / max(1, min(h * row_scale, w)))))
    H, W = int(round(h * row_scale * k)), w * k
    ri = np.minimum((np.arange(H) / (row_scale * k)).astype(int), h - 1)
    ci = np.minimum(np.arange(W) // k, w - 1)
    up = lambda m: np.asarray(m, bool)[ri][:, ci]
    a = np.repeat(gray[ri][:, ci][..., None], 3, axis=2).astype(np.float32)
    lw = max(2, round(max(H, W) / 320))
    col = np.array(color, np.float32)
    big = [(n, up(m), m) for n, m in masks if np.any(m)]
    for _, m, _ in big:
        a[m] = 0.55 * a[m] + 0.45 * col
    for _, m, _ in big:
        a[_outline(m, lw)] = col
    gts = [(n, up(m), m) for n, m in (gt_masks or []) if np.any(m)]
    for _, m, _ in gts:
        a[_outline(m, lw)] = np.array(YELLOW, np.float32)
    im = Image.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(im)
    font = _font(max(13, round(max(H, W) / 48)))

    placed = []                                            # label rectangles already drawn (avoid overlaps)

    def free(r):
        return not any(r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3] for q in placed)

    def tag(x0, y0, x1, y1, text, c, dashed=False, below=False, label=True):
        if dashed:
            step = 4 * lw
            for t in range(x0, x1, 2 * step):
                d.line([(t, y0), (min(t + step, x1), y0)], fill=c, width=lw)
                d.line([(t, y1), (min(t + step, x1), y1)], fill=c, width=lw)
            for t in range(y0, y1, 2 * step):
                d.line([(x0, t), (x0, min(t + step, y1))], fill=c, width=lw)
                d.line([(x1, t), (x1, min(t + step, y1))], fill=c, width=lw)
        else:
            d.rectangle([x0, y0, x1, y1], outline=c, width=lw)
        if not label:
            return
        tw, th = d.textbbox((0, 0), text, font=font)[2:]
        bw, bh = tw + 2 * lw, th + 2 * lw
        tx = min(max(0, x0), W - bw)
        first = (y1 + lw) if below or y0 - bh < 0 else (y0 - bh)
        cands = [first, y0 - bh, y1 + lw] + [first + s * j * bh for j in range(1, 6) for s in (1, -1)]
        for ty in cands:
            ty = int(min(max(0, ty), H - bh))
            if free((tx, ty, tx + bw, ty + bh)):
                break
        else:
            return                                         # no free spot: keep the box, skip the label
        placed.append((tx, ty, tx + bw, ty + bh))
        d.rectangle([tx, ty, tx + bw, ty + bh], fill=c)
        d.text((tx + lw, ty + lw - 1), text, fill=(0, 0, 0), font=font)

    min_px = MIN_BOX_PX / row_scale                        # same physical size threshold in every plane

    def regions(m_small):
        """Boxes of the connected regions; only regions >= 20% of the largest one get a text label."""
        lab, nlab = ndi.label(m_small)
        if not nlab:
            return []
        sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1))
        out = []
        for r, sl in enumerate(ndi.find_objects(lab), start=1):
            if sl is None or sizes[r - 1] < min_px:
                continue
            out.append(((sl[1].start * k, int(round(sl[0].start * row_scale * k)), sl[1].stop * k - 1,
                         int(round(sl[0].stop * row_scale * k)) - 1), bool(sizes[r - 1] >= 0.2 * sizes.max())))
        out.sort(key=lambda x: not x[1])
        return out

    if labels_gt:
        for n, mb, ms in gts:
            for b, lab in regions(ms):
                tag(*b, f"GT: {n}", YELLOW, dashed=True, below=True, label=lab)
    for n, mb, ms in big:
        for b, lab in regions(ms):
            tag(*b, n, tuple(int(v) for v in color), label=lab)
    return np.asarray(im)


# ------------------------------------------------------------------------------------------------- data
class Case:
    def __init__(self, ds, entry):
        stem = entry["case"]
        z = np.load(os.path.join(ds["img_dir"], stem + ".npz"), allow_pickle=True)
        self.img = z["imgs"]
        self.spacing = np.asarray(z["spacing"], float)            # (x, y, z); arrays are (z, y, x)
        self.gt = np.load(os.path.join(ds["gt_dir"] or ds["img_dir"], stem + ".npz"))["gts"]
        self.vol = {"gt": self.gt,
                    "text": np.load(os.path.join(ds["text_dir"], stem + ".npz"))["segs"],
                    "cmas": np.load(os.path.join(ds["cmas_dir"], stem + ".npz"))["segs"]}
        if ds["modality"] == "MRI":                                 # per-volume window: 0.5-99.5 percentile
            nz = self.img[self.img > 0]
            lo, hi = (np.percentile(nz, [0.5, 99.5]) if nz.size else (0, 255))
            self.img = (np.clip((self.img.astype(np.float32) - lo) / max(1e-6, hi - lo), 0, 1) * 255).astype(np.uint8)
        self.meshes = {}


class MedicalDemo:
    def __init__(self, manifest, cache_dir=None):
        m = json.load(open(manifest))
        self.datasets, self.cases = m["datasets"], m["cases"]
        self.by_label = OrderedDict((self.label(c), c) for c in self.cases)
        self.cache = OrderedDict()
        self.cache_dir = cache_dir
        self.lock = threading.Lock()

    # -- labels / tables
    def name(self, entry, k):
        return self.datasets[entry["dataset"]]["classes"].get(str(k), f"class {k}")

    def label(self, c):
        short = c["case"].replace("CT_RAOS_", "").replace("MR_MRISEG_", "")
        if len(short) > 22:
            short = "…" + short[-14:]
        if c["highlight"]:
            org = ", ".join(self.name(c, k) for k in c["organs"][:3])
            return f"★ {c['dataset']} | {short} | {org}"
        return f"{c['dataset']} | {short}"

    def dice(self, entry, arm, k):
        return entry["dice"][arm].get(str(k), {"dice": 0.0})["dice"]

    def organ_rows(self, entry):
        """All organs in the GT or in either prediction, sorted by |CMAS - text| Dice change."""
        ks = sorted({int(k) for arm in ("text", "cmas") for k in entry["dice"][arm]})
        rows = []
        for k in ks:
            g = entry["dice"]["text"].get(str(k), entry["dice"]["cmas"].get(str(k), {})).get("gt_vox", 0)
            t, c = self.dice(entry, "text", k), self.dice(entry, "cmas", k)
            rows.append((k, self.name(entry, k), g, t, c))
        rows.sort(key=lambda r: (r[2] == 0, -abs(r[4] - r[3])))
        return rows

    def organ_choices(self, entry):
        out = []
        for k, n, g, t, c in self.organ_rows(entry):
            lab = f"{n} (text {t:.2f} → CMAS {c:.2f})" if g else f"{n} (not in GT)"
            out.append((lab, str(k)))
        return out

    def default_organs(self, entry):
        if entry.get("organs"):
            return list(entry["organs"])
        return [str(r[0]) for r in self.organ_rows(entry)[:3] if r[2] > 0]

    def table(self, entry, sel=()):
        rows = []
        for k, n, g, t, c in self.organ_rows(entry):
            mark = "▶ " if str(k) in sel else ""
            rows.append([mark + n, g if g else "absent", round(t, 3), round(c, 3), round(c - t, 3)])
        present = [r for r in self.organ_rows(entry) if r[2] > 0]
        mt = float(np.mean([r[3] for r in present])) if present else float("nan")
        mc = float(np.mean([r[4] for r in present])) if present else float("nan")
        return rows, mt, mc

    # -- volumes
    def load(self, entry):
        key = (entry["dataset"], entry["case"])
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            case = Case(self.datasets[entry["dataset"]], entry)
            self.cache[key] = case
            while len(self.cache) > MAX_CACHED_CASES:
                self.cache.popitem(last=False)
            return case

    # -- slices
    take = staticmethod(lambda vol, plane, i: take(vol, plane, i))

    @staticmethod
    def n_slices(case, plane):
        return n_slices(case.img, plane)

    def best_slice(self, case, organs, plane):
        return best_slice(case.vol, organs, plane)

    def slice_panels(self, entry, organs, plane, i):
        case = self.load(entry)
        dice = {arm: {int(k): self.dice(entry, arm, k) for k in organs} for arm in ("text", "cmas")}
        return slice_gallery(case.img, case.spacing, case.vol, organs, lambda k: self.name(entry, k), plane, i, dice)

    # -- meshes
    def mesh(self, entry, case, arm, k):
        key = (arm, int(k))
        if key in case.meshes:
            return case.meshes[key]
        path = None
        if self.cache_dir:
            path = os.path.join(self.cache_dir, f"{entry['dataset']}__{entry['case']}__{arm}__{int(k)}.npz")
            if os.path.exists(path):
                z = np.load(path)
                case.meshes[key] = (z["verts"], z["faces"]) if z["verts"].size else None
                return case.meshes[key]
        res = surface(case.vol[arm] == int(k), case.spacing)
        case.meshes[key] = res
        if path:
            v, f = res if res is not None else (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32))
            tmp = path + f".tmp{os.getpid()}.npz"
            np.savez_compressed(tmp, verts=v, faces=f)
            os.replace(tmp, path)
        return res

    def figure(self, entry, organs):
        case = self.load(entry)
        dice = {arm: {int(k): self.dice(entry, arm, k) for k in organs} for arm in ("text", "cmas")}
        return mesh_figure(lambda arm, k: self.mesh(entry, case, arm, k), organs, lambda k: self.name(entry, k), dice,
                           uirev=entry["case"])


# ------------------------------------------------------------------------------------------------- generic viewer
# (shared with the live tabs, demo/medical_live.py): vols = {"gt": labels or None, "text": seg, "cmas": seg}
PLANE_AXIS = {"axial": 0, "coronal": 1, "sagittal": 2}


def take(vol, plane, i):
    if plane == "axial":
        return vol[i]
    if plane == "coronal":
        return vol[:, i, :][::-1]                                    # superior at the top
    return vol[:, :, i][::-1]


def n_slices(img, plane):
    return img.shape[PLANE_AXIS[plane]]


def best_slice(vols, organs, plane):
    """Slice where the selected organs differ most between text-only and text + CMAS (ties: most GT)."""
    ax = {"axial": (1, 2), "coronal": (0, 2), "sagittal": (0, 1)}[plane]
    ks = [int(k) for k in organs]
    ref = next(v for v in vols.values() if v is not None)
    n = ref.shape[PLANE_AXIS[plane]]
    if not ks:
        return n // 2
    score = np.zeros(n, np.float64)
    if vols.get("text") is not None and vols.get("cmas") is not None:
        for k in ks:                       # per-organ label differences (a left / right swap keeps the union)
            score += ((vols["text"] == k) != (vols["cmas"] == k)).sum(axis=ax)
    for arm, w in (("gt", 0.01), ("cmas", 0.001)):
        if vols.get(arm) is not None:
            score += w * np.isin(vols[arm], ks).sum(axis=ax)
    return int(np.argmax(score)) if score.max() > 0 else n // 2


def slice_gallery(img, spacing, vols, organs, name, plane, i, dice=None, methods=METHODS):
    """[(panel, caption)] for the methods whose volume is present; name(k) -> organ name; dice {arm: {k: 3D Dice}}."""
    sp = spacing
    row_scale = 1.0 if plane == "axial" else sp[2] / (sp[0] if plane == "coronal" else sp[1])
    n = n_slices(img, plane)
    i = int(min(max(0, i), n - 1))
    gray = take(img, plane, i)
    gtv = vols.get("gt")
    gtm = [(name(k), take(gtv, plane, i) == int(k)) for k in organs] if gtv is not None else None
    out = []
    for arm, title, color in methods:
        if vols.get(arm) is None:
            continue
        v = take(vols[arm], plane, i)
        if arm == "gt":
            img2 = render_panel(gray, [], color, gtm, labels_gt=True, row_scale=row_scale)
            cap = f"ground truth ({plane} slice {i + 1}/{n}): yellow outline + dashed box"
        else:
            ms = [(name(k), v == int(k)) for k in organs]
            img2 = render_panel(gray, ms, color, gtm, labels_gt=False, row_scale=row_scale)
            cap = f"{title} ({'blue' if color == BLUE else 'green'}{'; yellow = GT outline' if gtm else ''})"
            if dice and dice.get(arm):
                cap += " | 3D Dice: " + ", ".join(f"{name(k)} {dice[arm].get(int(k), float('nan')):.2f}" for k in organs)
            if gtm is None:
                cap += f" | {plane} slice {i + 1}/{n}"
        out.append((img2, cap))
    return out


def mesh_figure(get_mesh, organs, name, dice=None, uirev="", methods=METHODS):
    """Three (or two, without GT) linked 3D views; get_mesh(arm, k) -> (verts, faces) | None."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    titles = [t for _, t, _ in methods]
    fig = make_subplots(rows=1, cols=len(methods), specs=[[{"type": "scene"}] * len(methods)], subplot_titles=titles,
                        horizontal_spacing=0.01)
    allv = []
    for j, (arm, title, _) in enumerate(methods):
        for ci, k in enumerate(organs):
            res = get_mesh(arm, k)
            nm = name(k)
            color = PALETTE[ci % len(PALETTE)]
            if res is None:
                continue
            v, f = res
            allv.append(v)
            d = (dice or {}).get(arm, {}).get(int(k))
            hover = nm if arm == "gt" or d is None else f"{nm} | {title} | Dice {d:.2f}"
            fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                                    color=color, opacity=1.0, name=nm, legendgroup=nm,
                                    showlegend=not any(tr.name == nm for tr in fig.data),
                                    hovertext=hover, hoverinfo="text", flatshading=False,
                                    lighting=dict(ambient=0.7, diffuse=0.55, specular=0.1, roughness=0.8, fresnel=0.05),
                                    lightposition=dict(x=0, y=-1e4, z=2e4)), row=1, col=j + 1)
    # common axis ranges so the plots are directly comparable
    if allv:
        V = np.concatenate(allv)
        lo, hi = V.min(0), V.max(0)
        pad = 0.05 * (hi - lo).max()
        lo, hi = lo - pad, hi + pad
    else:
        lo, hi = np.zeros(3), np.ones(3)
    ext = np.maximum(hi - lo, 1e-6)
    ar = ext / ext.max()
    cam = dict(eye=dict(x=0.0, y=-1.0, z=0.2), up=dict(x=0, y=0, z=1), projection=dict(type="orthographic"))
    for s in ["scene"] + [f"scene{j + 1}" for j in range(1, len(methods))]:
        fig.layout[s].update(
            xaxis=dict(range=[lo[0], hi[0]], visible=False), yaxis=dict(range=[lo[1], hi[1]], visible=False),
            zaxis=dict(range=[lo[2], hi[2]], visible=False), aspectmode="manual",
            aspectratio=dict(x=ar[0], y=ar[1], z=ar[2]), camera=cam, dragmode="orbit")
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=30, b=0), uirevision=str(uirev),
                      meta=dict(cmas_cam0=dict(cam, center=dict(x=0, y=0, z=0)),      # default view for "Reset view"
                                cmas_ar0=dict(x=float(ar[0]), y=float(ar[1]), z=float(ar[2]))),
                      legend=dict(orientation="h", yanchor="bottom", y=-0.08, x=0.0, itemclick="toggle",
                                  itemdoubleclick="toggleothers"),
                      paper_bgcolor="white", modebar=dict(orientation="v"))
    return fig


def surface(mask, spacing, sigma_mm=1.2, max_faces=15000):
    """Smoothed, decimated surface of a binary (z, y, x) mask in mm: vertices (x, y, z), faces. None if empty."""
    from skimage import measure
    if not mask.any():
        return None
    sl = ndi.find_objects(mask.astype(np.uint8))[0]
    sl = tuple(slice(max(0, s.start - 3), min(n, s.stop + 3)) for s, n in zip(sl, mask.shape))
    m = mask[sl].astype(np.float32)
    sp_zyx = np.array([spacing[2], spacing[1], spacing[0]], float)
    m = ndi.gaussian_filter(m, sigma=np.maximum(0.3, sigma_mm / sp_zyx))
    m = np.pad(m, 1)
    nvox = int(mask[sl].sum())
    step = 1 if nvox < 150_000 else (2 if nvox < 1_500_000 else 3)
    level = min(0.5, 0.5 * float(m.max()))
    try:
        verts, faces, _, _ = measure.marching_cubes(m, level=level, spacing=tuple(sp_zyx), step_size=step)
    except (ValueError, RuntimeError):
        return None
    while len(faces) > max_faces and step < 8:
        step += 1
        verts, faces, _, _ = measure.marching_cubes(m, level=level, spacing=tuple(sp_zyx), step_size=step)
    off = np.array([(s.start - 1) * d for s, d in zip(sl, sp_zyx)])
    verts = verts + off                                              # (z, y, x) mm
    xyz = np.stack([verts[:, 2], verts[:, 1], verts[:, 0]], axis=1).astype(np.float32)
    return xyz, faces[:, ::-1].astype(np.int32)                    # axis swap flips handedness: keep normals outward


# ------------------------------------------------------------------------------------------------- UI
STEPS = (("◀◀ -5", -5), ("◀", -1), ("▶", 1), ("+5 ▶▶", 5))
# runs in the browser on the slider's current value (clamped to the range shown), so quick repeated clicks all count;
# the slider's .change handler (trigger_mode always_last) then renders the slice
STEP_JS = ("(v) => {{ const r = document.querySelector('#{eid} input[type=range]'); "
           "const mx = r ? Number(r.max) : 1e9; const mn = r ? Number(r.min) : 1; "
           "const x = Number(v); const cur = isFinite(x) ? x : (r ? Number(r.value) : mn); "
           "return Math.min(Math.max(mn, cur + ({d})), mx); }}")


_SLICE_SLIDER = None


def slice_slider(gr, **kw):
    """Slice slider (1-based, starts as 1..2 until a volume sets its range) that never rejects a value: gr.Slider
    raises 'Value N is greater than maximum value M' when a browser event carries the new slice number before the
    server has seen the new maximum (right after a volume load / plane switch / GT jump). This one only rounds (and
    lifts values below 1); every handler clamps the index to the volume itself."""
    global _SLICE_SLIDER
    if _SLICE_SLIDER is None:
        class SliceSlider(gr.Slider):
            is_template = True                                          # rendered by the frontend's 'slider'

            def preprocess(self, payload):
                if payload is None:
                    return None
                try:
                    x = float(payload)
                except (TypeError, ValueError):
                    return int(self.minimum or 1)
                return int(round(max(float(self.minimum or 1), x)))
        _SLICE_SLIDER = SliceSlider
    args = dict(minimum=1, maximum=2, value=1, step=1)
    args.update(kw)
    return _SLICE_SLIDER(**args)


def slice_steppers(gr, sl, elem_id):
    """◀◀ -5 / ◀ / ▶ / +5 ▶▶ buttons under a slice slider (the slider needs elem_id)."""
    with gr.Row():
        for lab, d in STEPS:
            gr.Button(lab, size="sm", min_width=60).click(None, [sl], [sl], js=STEP_JS.format(eid=elem_id, d=d),
                                                          api_name=False, queue=False)


# Image viewers fit their box: galleries keep each image's aspect ratio (no square crop cells, no inner scrollbar) and
# cap the height; click canvases / single images use object-fit contain inside their fixed height.
FIT_CSS = """
.cmas-fit .grid-wrap { max-height: none !important; height: auto !important; overflow: visible !important; }
.cmas-fit .grid-container { grid-auto-rows: auto !important; align-items: start !important; }
.cmas-fit .thumbnail-item { aspect-ratio: auto !important; height: auto !important; overflow: visible !important; }
.cmas-fit .thumbnail-item img { width: 100% !important; height: auto !important; max-height: 620px !important;
                                object-fit: contain !important; }
.cmas-fit-img img { max-width: 100% !important; max-height: 620px !important; object-fit: contain !important; }
.cmas-fit-img .image-container, .cmas-fit-img .image-frame { overflow: hidden !important; }
"""

GT_STEPS = (("⤒ first GT slice", "first"), ("◎ middle GT slice", "middle"), ("⤓ last GT slice", "last"))


def gt_index(mask3, plane, which):
    """First / middle / last index along ``plane``'s axis containing mask3 (None if empty or no mask)."""
    if mask3 is None or not np.any(mask3):
        return None
    ax = PLANE_AXIS[plane]
    idx = np.flatnonzero(np.asarray(mask3).any(axis=tuple(a for a in range(3) if a != ax)))
    return int({"first": idx[0], "middle": idx[len(idx) // 2], "last": idx[-1]}[which])


def view_controls(gr, block_id):
    """'Link views' (same camera in all panels of the 3D plot gr.Plot(elem_id=block_id, elem_classes=["cmas-3d"]),
    default on) + 'Reset view' (back to the figure's default camera) under that plot; see LINK_CAMERAS_JS."""
    with gr.Row():
        link = gr.Checkbox(True, label="Link views (rotate / zoom / pan all panels together)", scale=3)
        reset = gr.Button("Reset view", size="sm", scale=1)
    link.change(None, [link], None, js=f"(v) => {{ if (window.cmasLink) window.cmasLink('{block_id}', v); }}",
                api_name=False, queue=False)
    reset.click(None, None, None, js=f"() => {{ if (window.cmasResetViews) window.cmasResetViews('{block_id}'); }}",
                api_name=False, queue=False)
    return link, reset


def gt_buttons(gr, visible=True):
    """Row of 'first / middle / last GT slice' buttons (next to the slice steppers). Returns (row, [(button, which)])."""
    with gr.Row(visible=visible) as row:
        btns = [(gr.Button(lab, size="sm", min_width=60), w) for lab, w in GT_STEPS]
    return row, btns


RESEARCH_NOTICE = "Research use only — not for clinical diagnosis or treatment."
INTRO = """# CMAS on Medical-SAM3: 3D CT and MRI examples
**CMAS** (cross-modal activation steering) turns a few annotated examples of an organ into a steering vector that is
added to the segmentation model's activations when it is later prompted with the **organ name only**. Here the model is
**Medical-SAM3** (V2 detector) and each organ's vector comes from **5 annotated slices per class** (5 training volumes).

This tab shows the paper's **precomputed Table-2 test outputs** (no model runs here; the two LIVE tabs run Medical-SAM3
on your own volumes):
**text-only** (blue) = Medical-SAM3 prompted with the organ name; **text + CMAS** (green) = the same prompt with
steering; **ground truth** = yellow outline + dashed box. Datasets: **RAOS** (CT, 67 test volumes) and **MRISegmenter**
(venous MRI, 60 test volumes); neither is in Medical-SAM3's training data. ★ = curated examples (the last one of each
dataset is a case where CMAS hurts some organs). Dice values are 3D Dice of the stored predictions against the GT.
"""

LINK_CAMERAS_JS = """
<script>
(function(){
  // Linked 3D views: the side-by-side panels of one multi-panel 3D plot (subplots scene, scene2, ... of one plotly
  // figure, inside a '.cmas-3d' block with an elem_id) share one camera: rotating / zooming / panning one panel moves
  // the others (live while dragging, committed with Plotly.relayout at the end; a busy flag stops relayout loops).
  // Orthographic zoom changes scene.aspectratio, so that is copied with the camera (and the drag mode).
  // Per block: window.cmasLink(id, on) = 'Link views' checkbox, window.cmasResetViews(id) = 'Reset view' (the figure's
  // default camera + aspect ratio, layout.meta.cmas_cam0 / cmas_ar0). Listeners are (re)attached whenever the page changes (MutationObserver),
  // so new plots after each run are linked too.
  if (window.__cmas3d) return;
  window.__cmas3d = true;
  var off = window.__cmasLinkOff = window.__cmasLinkOff || {};          // block id -> true when 'Link views' is off
  function clone(o){ return JSON.parse(JSON.stringify(o)); }
  function blockOf(gd){ var w = gd.closest('.cmas-3d'); return w ? w.id : ''; }
  function scenes(gd){ return Object.keys(gd._fullLayout || {}).filter(function(k){ return /^scene\\d*$/.test(k); }); }
  function cam(gd, s){
    try { var c = clone(gd._fullLayout[s]._scene.getCamera());
          if (!c.projection && gd._fullLayout[s].camera) c.projection = clone(gd._fullLayout[s].camera.projection);
          return c; } catch(e){ return null; }
  }
  function cam0(gd, s){
    var m = gd.layout && gd.layout.meta && gd.layout.meta.cmas_cam0;
    return clone(m || (gd.__cmasCam0 && gd.__cmasCam0[s]) ||
                 {eye: {x: 0, y: -1, z: 0.2}, up: {x: 0, y: 0, z: 1}, center: {x: 0, y: 0, z: 0},
                  projection: {type: 'orthographic'}});
  }
  function plots(id){ var b = document.getElementById(id); return b ? b.querySelectorAll('.js-plotly-plot') : []; }
  function ar0(gd, s){
    var m = gd.layout && gd.layout.meta && gd.layout.meta.cmas_ar0;
    return m || (gd.__cmasAr0 && gd.__cmasAr0[s]) || null;
  }
  function live(gd, s, c, ar){                                        // fast camera move while dragging, no events
    try { var fl = gd._fullLayout[s];
          fl._scene.setViewport({camera: c, aspectratio: ar || fl.aspectratio, aspectmode: fl.aspectmode}); } catch(e){}
  }
  function commit(gd, upd){                                           // proper relayout; its own event is ignored
    if (!Object.keys(upd).length || !window.Plotly) return;
    gd.__cmasBusy = true;
    Promise.resolve().then(function(){ return window.Plotly.relayout(gd, upd); })
      .catch(function(){}).then(function(){ gd.__cmasBusy = false; });
  }
  function onEvent(gd, ev, final){
    if (!ev || gd.__cmasBusy || off[blockOf(gd)]) return;
    var src = null, dm = null;
    Object.keys(ev).forEach(function(k){
      var m = k.match(/^(scene\\d*)\\.(camera|dragmode|aspectratio)/);
      if (m) { src = src || m[1]; if (m[2] === 'dragmode') dm = ev[k]; }
    });
    if (!src) return;
    var c = final && ev[src + '.camera'] ? clone(ev[src + '.camera']) : cam(gd, src), upd = {};   // final: as set
    if (c && !c.projection && gd._fullLayout[src].camera) c.projection = clone(gd._fullLayout[src].camera.projection);
    var ar = ev[src + '.aspectratio'] ? clone(ev[src + '.aspectratio']) : null;
    scenes(gd).forEach(function(s){
      if (s === src) return;
      if (c) { if (final) upd[s + '.camera'] = clone(c); else live(gd, s, c, ar); }
      if (ar && final) upd[s + '.aspectratio'] = clone(ar);
      if (dm && final) upd[s + '.dragmode'] = dm;
    });
    if (final) commit(gd, upd);
  }
  window.cmasLink = function(id, on){
    off[id] = !on;
    if (on) plots(id).forEach(function(gd){                            // re-linking: align all panels on the first
      var c = cam(gd, 'scene'), lc = gd.layout.scene && gd.layout.scene.camera, upd = {};
      if (c && lc) Object.keys(lc).forEach(function(k){ if (lc[k]) c[k] = clone(lc[k]); });   // as set, not normalised
      var ar = gd._fullLayout.scene.aspectratio;
      if (c) scenes(gd).forEach(function(s){
        if (s === 'scene') return;
        upd[s + '.camera'] = clone(c);
        if (ar) upd[s + '.aspectratio'] = clone({x: ar.x, y: ar.y, z: ar.z});
      });
      commit(gd, upd);
    });
  };
  window.cmasResetViews = function(id){
    plots(id).forEach(function(gd){
      var upd = {};
      scenes(gd).forEach(function(s){
        var a = ar0(gd, s);
        upd[s + '.camera'] = cam0(gd, s);
        if (a) upd[s + '.aspectratio'] = clone(a);
      });
      commit(gd, upd);
    });
  };
  function hook(){
    document.querySelectorAll('.cmas-3d .js-plotly-plot').forEach(function(gd){
      if (!gd.on || !gd._fullLayout || !gd._fullLayout.scene2) return;
      var sig = scenes(gd).join(',') + '|' + (gd.layout && gd.layout.uirevision);
      if (gd.__cmasSig !== sig) {                                       // new figure: remember its initial cameras
        gd.__cmasSig = sig; gd.__cmasCam0 = {}; gd.__cmasAr0 = {};
        scenes(gd).forEach(function(s){
          var c = cam(gd, s), a = gd._fullLayout[s].aspectratio;
          if (c) gd.__cmasCam0[s] = c;
          if (a) gd.__cmasAr0[s] = {x: a.x, y: a.y, z: a.z};
        });
      }
      if (gd.__cmasEv && gd.__cmasEv === gd._ev) return;                // already listening (survives Plotly.react)
      gd.on('plotly_relayouting', function(ev){ onEvent(gd, ev, false); });
      gd.on('plotly_relayout', function(ev){ onEvent(gd, ev, true); });
      gd.__cmasEv = gd._ev;                                             // a purge drops _ev -> re-attached
    });
  }
  var pending = null;
  function schedule(){ if (!pending) pending = setTimeout(function(){ pending = null; hook(); }, 150); }
  function start(){
    new MutationObserver(schedule).observe(document.body, {childList: true, subtree: true});
    setInterval(hook, 2000);                                          // belt and braces (e.g. plots drawn in place)
    hook();
  }
  if (document.body) start(); else document.addEventListener('DOMContentLoaded', start);
})();
</script>
"""


def build_ui(demo: MedicalDemo, live=True):
    """demo None (no manifest): only the live tabs."""
    import gradio as gr
    labels = list(demo.by_label) if demo is not None else []

    def entry_of(label):
        return demo.by_label[label]

    def on_case(label, plane):
        t0 = time.time()
        e = entry_of(label)
        organs = demo.default_organs(e)
        case = demo.load(e)
        n = demo.n_slices(case, plane)
        i = demo.best_slice(case, organs, plane)
        rows, mt, mc = demo.table(e, organs)
        gal = demo.slice_panels(e, organs, plane, i)
        fig = demo.figure(e, organs)
        info = case_info(e, case, mt, mc, time.time() - t0)
        return (gr.update(choices=demo.organ_choices(e), value=organs), gr.update(maximum=n, value=i + 1),
                gal, fig, rows, info)

    def case_info(e, case, mt, mc, dt):
        sp = case.spacing
        note = f" — {e['note']}" if e.get("note") else ""
        return (f"**{e['dataset']}** `{e['case']}`{note}  \nvolume {case.img.shape[2]}×{case.img.shape[1]}×"
                f"{case.img.shape[0]} voxels, spacing {sp[0]:.2f}×{sp[1]:.2f}×{sp[2]:.2f} mm; mean Dice over the "
                f"organs in the GT: text-only **{mt:.3f}**, text + CMAS **{mc:.3f}** ({dt:.1f} s)")

    def on_organs(label, organs, plane):
        e = entry_of(label)
        organs = list(organs or [])
        case = demo.load(e)
        i = demo.best_slice(case, organs, plane)
        rows, _, _ = demo.table(e, organs)
        return (gr.update(maximum=demo.n_slices(case, plane), value=i + 1), demo.slice_panels(e, organs, plane, i),
                demo.figure(e, organs), rows)

    def on_plane(label, organs, plane):
        e = entry_of(label)
        case = demo.load(e)
        i = demo.best_slice(case, list(organs or []), plane)
        return gr.update(maximum=demo.n_slices(case, plane), value=i + 1), demo.slice_panels(e, list(organs or []), plane, i)

    def on_slice(label, organs, plane, i):
        return demo.slice_panels(entry_of(label), list(organs or []), plane, int(i) - 1)

    with gr.Blocks(title="CMAS medical demo") as ui:
        gr.Markdown("# CMAS: Cross-Modal Activation Steering for promptable segmentation models\n"
                    "This demo runs CMAS on Medical-SAM3 for 3D CT / MRI / CBCT volumes.")
        gr.Markdown(f"**{RESEARCH_NOTICE}**")
        if demo is not None:
            with gr.Tab("Paper examples (precomputed)"):
                gr.Markdown(INTRO)
                with gr.Row():
                    case_dd = gr.Dropdown(labels, value=labels[0], label="Case (dataset | case | highlighted organs)", scale=3)
                    plane = gr.Radio(["axial", "coronal", "sagittal"], value="axial", label="Slice plane", scale=1)
                e0 = entry_of(labels[0])
                organ_dd = gr.Dropdown(demo.organ_choices(e0), value=demo.default_organs(e0), multiselect=True,
                                       allow_custom_value=True,          # API callers may pass any class id of the case
                                       label="Organs (default: largest CMAS change in this case)")
                info = gr.Markdown()
                with gr.Tab("3D view"):
                    gr.Markdown("Drag to rotate, scroll to zoom, right-drag to pan; the three views share one camera. Click an organ "
                                "in the legend to hide / show it in all three (double-click: show only that organ). "
                                "Surfaces are lightly smoothed (Gaussian, ~1 mm) and use the voxel spacing of the scan.")
                    plot = gr.Plot(show_label=False, elem_id="ex_plot3d", elem_classes=["cmas-3d"])
                    view_controls(gr, "ex_plot3d")
                with gr.Tab("Slices"):
                    sl = slice_slider(gr, label="Slice (default: where the selected organs differ most between "
                                                                  "text-only and text + CMAS)", elem_id="ex_slice")
                    slice_steppers(gr, sl, "ex_slice")
                    _, ex_gtb = gt_buttons(gr)
                    gal = gr.Gallery(label="ground truth | text-only | text + CMAS", columns=3, height="auto",
                                     elem_classes=["cmas-fit"],
                                     object_fit="contain", preview=False)
                table = gr.Dataframe(headers=["organ (▶ = selected)", "GT voxels", "text-only Dice", "text + CMAS Dice", "Δ"],
                                     interactive=False, label="3D Dice per organ in this case (stored predictions vs GT)")

                case_dd.change(on_case, [case_dd, plane], [organ_dd, sl, gal, plot, table, info], api_name="load_case")
                organ_dd.input(on_organs, [case_dd, organ_dd, plane], [sl, gal, plot, table], api_name="set_organs")
                plane.input(on_plane, [case_dd, organ_dd, plane], [sl, gal], api_name="set_plane")
                # drag end, typed number + Enter, ◀ / ▶ buttons and programmatic updates; always_last = debounced
                sl.change(on_slice, [case_dd, organ_dd, plane, sl], [gal], api_name="set_slice", trigger_mode="always_last")

                def on_gt_jump(which):
                    def fn(label, organs, plane_):
                        e = entry_of(label)
                        case = demo.load(e)
                        i = gt_index(np.isin(case.vol["gt"], [int(k) for k in (organs or [])]) if organs else None, plane_,
                                     which)
                        if i is None:
                            gr.Warning("the selected organs have no GT in this case (choose an organ)")
                            return gr.update()
                        return gr.update(value=i + 1)
                    return fn
                for btn, w in ex_gtb:
                    btn.click(on_gt_jump(w), [case_dd, organ_dd, plane], [sl], api_name=f"ex_gt_{w}")
        if live:
            from medical_live import build_live_tabs
            build_live_tabs(gr)
        if demo is not None:
            ui.load(on_case, [case_dd, plane], [organ_dd, sl, gal, plot, table, info])
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.environ.get("CMAS_MEDICAL_MANIFEST"), required=False,
                    help="precomputed paper predictions (demo/make_medical_manifest.py); without it only the live tabs")
    ap.add_argument("--cache-dir", default=os.environ.get("CMAS_MEDICAL_CACHE"),
                    help="optional dir for cached surface meshes (npz)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--no-live", action="store_true", help="only the precomputed examples (no GPU / model)")
    ap.add_argument("--checkpoint", default=None,
                    help="Medical-SAM3 checkpoint_3D_checkpoint8.pt for the live tabs (default: env CMAS_MEDSAM3_CKPT)")
    ap.add_argument("--root", default=None, help="Medical-SAM3 clone for the live tabs (default: env MEDICAL_SAM3_ROOT)")
    a = ap.parse_args()
    if a.checkpoint:
        os.environ["CMAS_MEDSAM3_CKPT"] = a.checkpoint
    if a.root:
        os.environ["MEDICAL_SAM3_ROOT"] = a.root
    if not a.manifest and a.no_live:
        raise SystemExit("--no-live needs --manifest (demo/make_medical_manifest.py) or CMAS_MEDICAL_MANIFEST")
    if a.cache_dir:
        os.makedirs(a.cache_dir, exist_ok=True)
    # without a manifest (no paper predictions on this machine) only the live tabs are shown
    demo = MedicalDemo(a.manifest, a.cache_dir) if a.manifest else None
    allowed = []
    if not a.no_live:
        from medical_live import WORK
        os.makedirs(WORK, exist_ok=True)
        allowed = [WORK]
    build_ui(demo, live=not a.no_live).queue(default_concurrency_limit=2).launch(
        server_name=a.host, server_port=a.port, share=False, head=LINK_CAMERAS_JS, allowed_paths=allowed, css=FIT_CSS)


if __name__ == "__main__":
    main()
