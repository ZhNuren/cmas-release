"""Optional "Examples" tab for the CMAS demo: pick a ready-made LVIS / iSAID-5i query and see ground truth, SAM3
text-only and SAM3 text + CMAS side by side, using a saved steering pack (no building needed).

The tab is driven by a LOCAL manifest (json) that points to images, ground-truth masks and packs on your disk, so
no dataset images are shipped with the repository (iSAID / DOTA are academic-use only). Create it with
`python demo/make_examples_manifest.py ...` and pass it to the demo with `--examples /path/to/manifest.json`.

Manifest: {"packs": {key: "/path/pack.pt"}, "items": [{"label", "dataset", "prompt", "image", "gt": {"rle": {...}} |
{"png": path, "value": int} | {"png": path, "threshold": int}, "pack": key}], "videos" (optional, for the Video tab):
[{"label", "prompt", "frames_dir", "gt_dir", "pack": key}]}
"""
import json

import numpy as np
from PIL import Image

from cmas import SteeringPack, Steerer, predict

YELLOW = (250, 200, 40)


def _decode_rle(r):
    from pycocotools import mask as mu
    rle = dict(r)
    if isinstance(rle.get("counts"), str):
        rle["counts"] = rle["counts"].encode()
    return mu.decode(rle).astype(bool)


def _gt(item):
    g = item.get("gt")
    if not g:
        return None
    if "rle" in g:
        return _decode_rle(g["rle"])
    if "threshold" in g:                                  # e.g. MoCA-Mask GT (0 / 255 PNG, > 127 as the paper's scorer)
        return np.array(Image.open(g["png"]).convert("L")) > int(g["threshold"])
    return np.array(Image.open(g["png"])) == int(g["value"])


def _iou(p, g):
    if g is None:
        return None
    u = np.logical_or(p, g).sum()
    return float(np.logical_and(p, g).sum() / u) if u else 1.0


def _font(px):
    from PIL import ImageFont
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(f, px)
        except OSError:
            pass
    return ImageFont.load_default(size=px)


def _boxes(mask):
    """One box per connected component (x0, y0, x1, y1)."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(np.asarray(mask, bool))
    out = []
    for sl in ndi.find_objects(lab):
        if sl is not None:
            out.append((sl[1].start, sl[0].start, sl[1].stop - 1, sl[0].stop - 1))
    return out


def _outline(mask, width=2):
    from scipy import ndimage as ndi
    m = np.asarray(mask, bool)
    return m & ~ndi.binary_erosion(m, iterations=width)


def render(image, prompt, gt, inst_masks=(), scores=(), color=(40, 200, 70), title=None, min_side=640, gt_labels=True, draw_title=False):
    """Panel with the GT (yellow outline + dashed-look box 'GT: <class>') and the predicted instances
    (tinted mask + outline + box '<class> <score>'). Small images are upscaled for readable labels."""
    from PIL import ImageDraw
    im = Image.fromarray(np.asarray(image)).convert("RGB")
    k = max(1, int(np.ceil(min_side / max(1, min(im.size)))))
    up = lambda m: np.kron(np.asarray(m, bool), np.ones((k, k), bool)) if k > 1 else np.asarray(m, bool)
    if k > 1:
        im = im.resize((im.size[0] * k, im.size[1] * k), Image.NEAREST)
    a = np.asarray(im).astype(np.float32)
    lw = max(2, round(max(im.size) / 300))
    col = np.array(color, np.float32)
    ims = [up(m) for m in inst_masks]
    for m in ims:                                          # tinted predicted masks
        a[m] = 0.55 * a[m] + 0.45 * col
    if ims:
        a[_outline(np.any(ims, axis=0), lw)] = col          # outline of the merged mask
    g = up(gt) if gt is not None else None
    if g is not None:
        a[_outline(g, lw)] = np.array((250, 210, 30), np.float32)
    im = Image.fromarray(a.astype(np.uint8)); d = ImageDraw.Draw(im)
    fs = max(14, round(max(im.size) / 38)); font = _font(fs)

    def tag(x0, y0, x1, y1, text, c, dashed=False, below=False, label=True):
        if dashed:
            step = 4 * lw
            for t in range(x0, x1, 2 * step):
                d.line([(t, y0), (min(t + step, x1), y0)], fill=c, width=lw); d.line([(t, y1), (min(t + step, x1), y1)], fill=c, width=lw)
            for t in range(y0, y1, 2 * step):
                d.line([(x0, t), (x0, min(t + step, y1))], fill=c, width=lw); d.line([(x1, t), (x1, min(t + step, y1))], fill=c, width=lw)
        else:
            d.rectangle([x0, y0, x1, y1], outline=c, width=lw)
        if not label:
            return
        tw, th = d.textbbox((0, 0), text, font=font)[2:]
        ty = (y1 + lw) if below or y0 - th - 2 * lw < 0 else (y0 - th - 2 * lw)
        tx = min(max(0, x0), im.size[0] - tw - 2 * lw)
        d.rectangle([tx, ty, tx + tw + 2 * lw, ty + th + 2 * lw], fill=c)
        d.text((tx + lw, ty + lw - 1), text, fill=(0, 0, 0), font=font)

    if g is not None:
        for (x0, y0, x1, y1) in _boxes(g):
            tag(x0, y0, x1, y1, f"GT: {prompt}", (250, 210, 30), dashed=True, below=True, label=gt_labels)
    if ims:                                                # boxes on the MERGED mask: one per connected region
        from scipy import ndimage as ndi
        union = np.any(ims, axis=0)
        lab, n = ndi.label(union)
        for r, sl in enumerate(ndi.find_objects(lab), start=1):
            if sl is None:
                continue
            comp = lab == r
            sc = max((float(s_) for m, s_ in zip(ims, scores) if np.any(m & comp)), default=None)
            x0, y0, x1, y1 = sl[1].start, sl[0].start, sl[1].stop - 1, sl[0].stop - 1
            tag(x0, y0, x1, y1, f"{prompt}" + (f" {sc:.2f}" if sc is not None else ""), tuple(int(v) for v in color))
    if title and draw_title:
        tw, th = d.textbbox((0, 0), title, font=font)[2:]
        d.rectangle([0, 0, tw + 4 * lw, th + 4 * lw], fill=(0, 0, 0)); d.text((2 * lw, 2 * lw - 1), title, fill=(255, 255, 255), font=font)
    return np.asarray(im)


CLICK_SIZE = 4            # default click-marker radius, px per 1000 px of the image's longer side ("Click size" slider)


def draw_click(d, x, y, positive, size=CLICK_SIZE, image_size=(1000, 1000), ring=(255, 255, 255)):
    """Small click marker: a filled dot (green positive / red negative) with a 1 px outline (``ring``, white) and, for
    negative clicks, a thin white bar; small enough to leave the mask under it visible. size = radius in px per 1000 px of the image's longer side (min 1.5 px)."""
    r = max(1.5, float(size) * max(image_size) / 1000.0)
    d.ellipse([x - r, y - r, x + r, y + r], fill=(40, 200, 70) if positive else (230, 40, 40), outline=tuple(ring), width=1)
    if not positive and r >= 3:
        d.line([x - r * 0.6, y, x + r * 0.6, y], fill=(255, 255, 255), width=1)


def top1_view(p):
    """Default output with the top-1 fallback: the kept instances (score > 0.5) if there are any, else the top-1 mask."""
    if not p.empty:
        return [x.cpu().numpy() for x in p.instance_masks], p.scores.tolist(), "top-1 fallback: kept masks (score > 0.5, no fallback needed)"
    return [p.top1_mask.cpu().numpy()], [p.top1_score], f"top-1 fallback: top-1 mask (none > 0.5; score {p.top1_score:.2f})"


class Examples:
    def __init__(self, app, manifest_path):
        m = json.load(open(manifest_path))
        self.app, self.pack_paths, self.items = app, m["packs"], m["items"]
        self.videos = m.get("videos", [])
        self.packs = {}
        self.by_label = {it["label"]: it for it in self.items}

    def labels(self):
        return [it["label"] for it in self.items]

    def _pack(self, key):
        if key not in self.packs:
            self.packs[key] = SteeringPack.load(self.pack_paths[key])
        return self.packs[key]

    def run(self, labels, show_top1=False):
        import sys
        m = sys.modules.get("__main__")
        if not hasattr(m, "overlay"):                     # imported from elsewhere: use demo/app.py's rendering
            import app as m
        BLUE, GREEN, describe, overlay = m.BLUE, m.GREEN, m.describe, m.overlay
        gal, rows, msgs = [], [], []
        if isinstance(labels, str):
            labels = [labels]
        with self.app.lock:
            for lab in labels or []:
                it = self.by_label[lab]
                pack = self._pack(it["pack"])
                im = np.asarray(Image.open(it["image"]).convert("RGB"))
                gt = _gt(it)
                steerer = Steerer(self.app.sam, pack)
                try:
                    st = self.app.sam.encode(im)
                    pt = predict(self.app.sam, st, it["prompt"])
                    pc = predict(self.app.sam, st, it["prompt"], steerer)
                finally:
                    steerer.remove()
                mt, mc = pt.mask.cpu().numpy(), pc.mask.cpu().numpy()
                it_t, it_c = _iou(mt, gt), _iou(mc, gt)
                inst = lambda p: [x.cpu().numpy() for x in p.instance_masks]
                cap_t = f"text-only: {describe(pt)}" + (f" | IoU {it_t:.2f}" if gt is not None else "")
                cap_c = f"text + CMAS: {describe(pc)}" + (f" | IoU {it_c:.2f}" if gt is not None else "")
                gal.append((render(im, it["prompt"], gt, title="ground truth"), f"{lab} | ground truth"))
                gal.append((render(im, it["prompt"], gt, inst(pt), pt.scores.tolist(), BLUE, gt_labels=False,
                                   title="text-only" + ("  (nothing found)" if pt.empty else "")), cap_t))
                gal.append((render(im, it["prompt"], gt, inst(pc), pc.scores.tolist(), GREEN, gt_labels=False,
                                   title="text + CMAS" + ("  (nothing found)" if pc.empty else "")), cap_c))
                if show_top1:                                     # second row: GT again | text top-1 | CMAS top-1
                    gal.append((render(im, it["prompt"], gt, title="ground truth"), f"{lab} | ground truth"))
                    for tag, p, col in (("text-only", pt, BLUE), ("text + CMAS", pc, GREEN)):
                        ms, ss, t = top1_view(p)
                        gal.append((render(im, it["prompt"], gt, ms, ss, col, gt_labels=False, title=f"{tag} {t}"),
                                    f"{tag} {t}"))
                rows.append([lab, "yes" if pt.empty else "no", None if it_t is None else round(it_t, 3),
                             "yes" if pc.empty else "no", None if it_c is None else round(it_c, 3)])
                msgs.append(f"- **{lab}**: pack `{it['pack']}`, site `{pack.site}`, alpha {pack.alpha:.3f}")
        return gal, rows, "\n".join(msgs)


def add_tab(ui_app, examples):
    """Called inside the gr.Blocks of demo/app.py."""
    import gradio as gr
    names = list(dict.fromkeys(it["dataset"] for it in examples.items)) or ["LVIS", "iSAID-5i"]
    with gr.Tab(f"Examples ({' / '.join(names)})"):
        gr.Markdown("Ready-made few-shot examples: each steering pack was built from **5 annotated photos per class** "
                    "(MoCA-Mask: one annotated frame from each of 5 training videos, prompt \"animal\"); "
                    "the queries are images where SAM3 **text-only finds nothing**. Pick one or more queries and run. "
                    "Yellow outline + dashed box = ground truth (GT, labelled in the first panel); blue = text-only, green = text + CMAS; each predicted instance has a box with the class name and its score.")
        choice = gr.Dropdown(examples.labels(), multiselect=True, label="Example queries (dataset | class | image)",
                             value=examples.labels()[:1])
        top1 = gr.Checkbox(label="show top-1 fallback (kept masks if any score > 0.5, otherwise the top-1 mask; text-only and text + CMAS)", value=False)
        btn = gr.Button("Run text-only vs text + CMAS", variant="primary")
        info = gr.Markdown()
        gal = gr.Gallery(label="ground truth | text-only | text + CMAS (with top-1 fallback: second row)", columns=3, height="auto", object_fit="contain", preview=False)
        tab = gr.Dataframe(headers=["example", "text: empty", "text: IoU", "CMAS: empty", "CMAS: IoU"], interactive=False)
        btn.click(lambda c, t: (lambda g, r, m: (g, r, m))(*examples.run(c, t)), [choice, top1], [gal, tab, info],
                  api_name="run_examples")
