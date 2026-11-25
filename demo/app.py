"""CMAS demo (Gradio): build a steering pack from a few annotated photos of one class, apply it to new photos.

    python demo/app.py --checkpoint /path/to/sam3.pt [--port 7860] [--host 127.0.0.1]
    (or CMAS_SAM3_CKPT=/path/to/sam3.pt python demo/app.py)

Flow: 1) class name -> 2) per support photo: click the object (SAM3 text + clicks shows the mask; add positive /
negative clicks to fix it) and accept -> 3) Build CMAS (optimised click per support, collection, leave-one-support-out
site search if >= 3 supports, alpha by the magnitude-matching rule) -> 4) apply to query photos: text-only vs text + CMAS side by
side -> 5) save / load the steering pack. The server binds to localhost only; it is never shared publicly.
"""
import argparse
import os
import sys
import tempfile
import threading

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmas import Sam3Adapter, SteeringPack, Steerer, Support, build_cmas, collect_supports, predict  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from examples_tab import CLICK_SIZE, draw_click, render, top1_view  # noqa: E402  (labelled boxes: '<class> <score>' per instance)

MAX_SIDE = 1024          # supports are downscaled to this longer side for the click optimisation (single-GPU memory)
GREEN, RED, BLUE = (40, 200, 70), (230, 40, 40), (40, 120, 230)


# ----------------------------------------------------------------------------------------------- rendering
def overlay(image, mask, color=GREEN, clicks=(), alpha=0.5, title=None, click_size=CLICK_SIZE):
    im = Image.fromarray(np.asarray(image)).convert("RGB")
    if mask is not None and np.any(mask):
        a = np.asarray(im).astype(np.float32)
        m = np.asarray(mask, bool)
        a[m] = (1 - alpha) * a[m] + alpha * np.array(color, np.float32)
        im = Image.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(im)
    r = max(6, round(max(im.size) / 70))                     # title bar height unit
    for (x, y), lab in clicks:
        draw_click(d, x, y, lab == 1, click_size, im.size)
    if title:
        d.rectangle([0, 0, im.size[0], r * 4], fill=(0, 0, 0))
        d.text((r, r), title, fill=(255, 255, 255))
    return np.asarray(im)


def describe(pred):
    if pred.empty:
        return f"EMPTY (no instance > 0.5; best {pred.top1_score:.2f}, presence {pred.presence:.2f})"
    return f"{len(pred.scores)} instance(s), max score {float(pred.scores.max()):.2f}, presence {pred.presence:.2f}"


# ----------------------------------------------------------------------------------------------- session logic
class Session:
    """All demo state of one browser session (no Gradio types; usable directly from Python)."""

    def __init__(self):
        self.image = None          # current support image (uint8 HxWx3)
        self.clicks = []           # [((x, y), label)]
        self.mask = None           # current SAM3 mask
        self.supports = []         # accepted [(image, mask, name)]
        self.pack = None
        self.log = []
        self.click_size = CLICK_SIZE   # click-marker radius of the Supports canvas (slider)


class App:
    def __init__(self, checkpoint, device="cuda"):
        self.sam = Sam3Adapter.load(checkpoint, device)
        self.lock = threading.Lock()

    # -- step 2: supports
    def new_support(self, s: Session, image, prompt):
        s.image, s.clicks, s.mask = np.asarray(Image.fromarray(np.asarray(image)).convert("RGB")), [], None
        if not prompt:
            return overlay(s.image, None, click_size=s.click_size), "Enter the class name first."
        with self.lock:
            pred = self.sam.predict(self.sam.encode(s.image), prompt)
        s.mask = pred.mask.cpu().numpy()
        return overlay(s.image, s.mask, BLUE, click_size=s.click_size), f"text-only: {describe(pred)}. Click on the object to segment it."

    def run_support(self, s: Session, prompt):
        if s.image is None:
            return None, "Upload a support photo first."
        if not prompt:
            return overlay(s.image, None, clicks=s.clicks, click_size=s.click_size), "Enter the class name (step 1) first, then press Run."
        return self._refresh(s, prompt)

    def add_click(self, s: Session, x, y, label, prompt):
        if s.image is None:
            return None, "Upload a support photo first."
        s.clicks.append(((float(x), float(y)), 1 if label in (1, "positive", True) else 0))
        if not prompt:
            return overlay(s.image, None, clicks=s.clicks, click_size=s.click_size), "Click added. Enter the class name (step 1) and press Run."
        return self._refresh(s, prompt)

    def undo_click(self, s: Session, prompt):
        if s.clicks:
            s.clicks.pop()
        return self._refresh(s, prompt)

    def _refresh(self, s: Session, prompt):
        if not s.clicks:
            return self.new_support(s, s.image, prompt)
        with self.lock:
            st = self.sam.encode(s.image)
            pred = self.sam.predict(st, prompt, points=[c for c, _ in s.clicks], labels=[l for _, l in s.clicks])
        s.mask = pred.mask.cpu().numpy() if not pred.empty else pred.top1_mask.cpu().numpy()
        note = "" if not pred.empty else " (no instance > 0.5: top-1 fallback)"
        return overlay(s.image, s.mask, GREEN, s.clicks, click_size=s.click_size), f"text + {len(s.clicks)} click(s): {describe(pred)}{note}"

    def accept(self, s: Session):
        if s.image is None or s.mask is None or not np.any(s.mask):
            return self.gallery(s), "Nothing to accept (empty mask)."
        s.supports.append((s.image, s.mask.copy(), f"support{len(s.supports) + 1}"))
        s.image, s.clicks, s.mask = None, [], None
        return self.gallery(s), f"{len(s.supports)} support(s) accepted."

    def remove_last_support(self, s: Session):
        if s.supports:
            s.supports.pop()
        return self.gallery(s), f"{len(s.supports)} support(s)."

    def redraw(self, s: Session, size=None):
        """Re-draw the support canvas (e.g. after a click-size change) without running SAM3."""
        if size is not None:
            s.click_size = float(size)
        if s.image is None:
            return None
        return overlay(s.image, s.mask, GREEN if s.clicks else BLUE, s.clicks, click_size=s.click_size)

    def gallery(self, s: Session):
        return [(overlay(im, m, GREEN), n) for im, m, n in s.supports]

    # -- step 3: build
    def build(self, s: Session, prompt, progress=None):
        if not prompt:
            return "Enter the class name first.", None
        if not s.supports:
            return "Accept at least one support first.", None
        log = []
        say = lambda m: (log.append(m), progress(m) if progress else None)
        sups = [Support(prompt, im, m, name=n) for im, m, n in s.supports]
        with self.lock:
            collect_supports(self.sam, sups, max_side=MAX_SIDE, log=say)
            pack, res = build_cmas(self.sam, {prompt: sups}, log=say)
        s.pack = pack
        lines = [f"### CMAS for **{prompt}** ({len(sups)} supports, {sum(x.valid for x in sups)} usable)"]
        lines += [f"- {x.name}: text-only Dice {x.base_dice:.3f} -> optimised click {x.opt_dice:.3f}" for x in sups
                  if x.base_dice is not None]
        if res is None:
            lines.append(f"- fewer than 3 supports: default site **{pack.site}** (no leave-one-out search)")
        elif pack.site is None:
            best = res.ranking[0] if res.ranking else None
            lines.append(f"- leave-one-support-out: no site improves the supports (best {best['site'] if best else '-'} "
                         f"{best['delta'] if best else 0:+.3f}) -> **no steering** (text-only)")
        else:
            lines.append(f"- leave-one-support-out over {len(res.units)} units: site **{pack.site}**, mean Dice gain "
                         f"**{res.gain:+.3f}** ({res.ranking[0]['up']} up / {res.ranking[0]['down']} down)")
            lines.append("- top sites: " + ", ".join(f"{x['site']} {x['delta']:+.3f}" for x in res.ranking[:5]))
        if pack.site:
            lines.append(f"- strength: alpha = **{pack.alpha:.3f}** (= mean rms(text-only activation) / rms(V))")
        path = os.path.join(tempfile.mkdtemp(prefix="cmas_pack_"), f"cmas_{prompt.replace(' ', '_')}.pt")
        pack.save(path)
        return "\n".join(lines), path

    def load_pack(self, s: Session, path):
        s.pack = SteeringPack.load(path)
        return (f"Loaded pack: prompts {s.pack.prompts}, site {s.pack.site}, alpha "
                f"{s.pack.alpha if s.pack.alpha is None else round(s.pack.alpha, 3)}"), (s.pack.prompts[0] if s.pack.prompts else "")

    # -- step 4: apply
    def apply(self, s: Session, images, prompt, show_top1=False):
        if s.pack is None:
            return [], [], "Build or load a steering pack first."
        if prompt not in s.pack.vectors and s.pack.site is not None:
            return [], [], f"The pack has no vector for {prompt!r} (pack prompts: {s.pack.prompts})."
        gal, rows = [], []
        with self.lock:
            steerer = Steerer(self.sam, s.pack)
            try:
                for k, im in enumerate(images):
                    im = np.asarray(Image.fromarray(np.asarray(im)).convert("RGB"))
                    st = self.sam.encode(im)
                    pt = predict(self.sam, st, prompt)
                    pc = predict(self.sam, st, prompt, steerer)
                    inst = lambda p: [x.cpu().numpy() for x in p.instance_masks]
                    for tag, p, col in (("text-only", pt, BLUE), ("text + CMAS", pc, GREEN)):
                        title = f"query {k + 1} | {tag}" + ("  (nothing found)" if p.empty else "")
                        gal.append((render(im, prompt, None, inst(p), p.scores.tolist(), col, title=title),
                                    f"query {k + 1} | {tag}: {describe(p)}"))
                    if show_top1:
                        for tag, p, col in (("text-only", pt, BLUE), ("text + CMAS", pc, GREEN)):
                            ms, ss, tt = top1_view(p)
                            gal.append((render(im, prompt, None, ms, ss, col, title=f"query {k + 1} | {tag} {tt}"),
                                        f"query {k + 1} | {tag} {tt}"))
                    rows.append([k + 1, len(pt.scores), round(pt.top1_score, 3), "yes" if pt.empty else "no",
                                 len(pc.scores), round(pc.top1_score, 3), "yes" if pc.empty else "no"])
            finally:
                steerer.remove()
        msg = f"site {s.pack.site}, alpha {s.pack.alpha}" if s.pack.site else "pack does not steer (text-only)"
        return gal, rows, msg


# ----------------------------------------------------------------------------------------------- UI
def build_ui(app: App, examples=None):
    import gradio as gr

    def _paths(files):
        return [np.asarray(Image.open(f if isinstance(f, str) else f.name).convert("RGB")) for f in (files or [])]

    with gr.Blocks(title="CMAS demo") as ui:
        sess = gr.State(Session)
        gr.Markdown("# CMAS: Cross-Modal Activation Steering for promptable segmentation models\n"
                    "CMAS transfers the guidance of a click to text-only inference: from a few annotated examples per "
                    "class, it builds a steering vector that is added to the model's activations when you prompt with "
                    "**text only**. This demo runs CMAS on SAM3 (natural images and videos).")
        prompt = gr.Textbox(label="1. Class name (text prompt)", value="")
        if examples is not None:
            from examples_tab import add_tab
            add_tab(app, examples)
        with gr.Tab("2. Supports"):
            gr.Markdown("Type the class name in step 1, upload a photo on the left, then **click the object in the right "
                        "image** (or the left one; each click re-runs SAM3 with text + clicks and is shown as a green / red dot). Press **Run** after changing the class name. "
                        "When the mask looks right, press **Accept mask**; repeat for 3-5 photos.")
            with gr.Row():
                up = gr.Image(label="Upload a support photo", type="numpy", sources=["upload"], height=360)
                view = gr.Image(label="Click on the object (positive / negative)", type="numpy", interactive=False,
                                height=360)
            with gr.Row():
                label = gr.Radio(["positive", "negative"], value="positive", label="Click type")
                csize = gr.Slider(1, 20, value=CLICK_SIZE, step=1, label="Click size",
                                  info="marker radius, px per 1000 px of the image")
                run_sup = gr.Button("Run SAM3 (text + clicks)", variant="secondary")
                undo = gr.Button("Undo click")
                acc = gr.Button("Accept mask", variant="primary")
                rm = gr.Button("Remove last support")
            info = gr.Markdown()
            gal = gr.Gallery(label="Accepted supports", columns=5, height=200, object_fit="contain")
            with gr.Row(visible=False):   # programmatic clicks (gradio_client): x, y in pixels
                cx, cy = gr.Number(label="x"), gr.Number(label="y")
                click_btn = gr.Button("add click")
        with gr.Tab("3. Build CMAS"):
            build_btn = gr.Button("Build CMAS", variant="primary")
            summary = gr.Markdown()
            pack_out = gr.File(label="Steering pack (.pt)")
            pack_in = gr.File(label="Load a steering pack (.pt)", file_types=[".pt"])
            pack_info = gr.Markdown()
        with gr.Tab("4. Apply"):
            queries = gr.File(label="Query photos", file_count="multiple", file_types=["image"])
            top1 = gr.Checkbox(label="show top-1 fallback (kept masks if any score > 0.5, otherwise the top-1 mask; text-only and text + CMAS)", value=False)
            run_btn = gr.Button("Run text-only vs text + CMAS", variant="primary")
            run_info = gr.Markdown()
            out_gal = gr.Gallery(label="text-only (blue) | text + CMAS (green); with top-1 fallback: second row",
                                 columns=2, height="auto", object_fit="contain", preview=False)
            table = gr.Dataframe(headers=["query", "text: #inst", "text: best score", "text: empty", "CMAS: #inst",
                                          "CMAS: best score", "CMAS: empty"], interactive=False)
        from video_tab import add_tab as add_video_tab
        add_video_tab(app, sess, examples)

        def on_upload(s, image, p):
            if image is None:
                return s, None, ""
            v, m = app.new_support(s, image, p)
            return s, v, m

        def on_select(s, p, lab, evt: gr.SelectData):
            v, m = app.add_click(s, evt.index[0], evt.index[1], lab, p)
            return s, v, m

        def on_click_xy(s, x, y, lab, p):
            v, m = app.add_click(s, x, y, lab, p)
            return s, v, m

        def on_build(s, p, progress=gr.Progress()):
            txt, path = app.build(s, p, progress=lambda m: progress(0, desc=m))
            return s, txt, path

        def on_load(s, f):
            if f is None:
                return s, "", gr.update()
            txt, pr = app.load_pack(s, f if isinstance(f, str) else f.name)
            return s, txt, pr

        def on_run(s, files, p, t1):
            g, rows, msg = app.apply(s, _paths(files), p, t1)
            return s, g, rows, msg

        up.upload(on_upload, [sess, up, prompt], [sess, view, info], api_name="new_support")
        csize.change(lambda s, v: (s, app.redraw(s, v)), [sess, csize], [sess, view], api_name=False,
                     trigger_mode="always_last", show_progress="hidden")
        view.select(on_select, [sess, prompt, label], [sess, view, info], api_name=False)
        up.select(on_select, [sess, prompt, label], [sess, view, info], api_name=False)   # clicks on the left image work too
        click_btn.click(on_click_xy, [sess, cx, cy, label, prompt], [sess, view, info], api_name="add_click")
        run_sup.click(lambda s, p: (s, *app.run_support(s, p)), [sess, prompt], [sess, view, info], api_name="run_support")
        undo.click(lambda s, p: (s, *app.undo_click(s, p)), [sess, prompt], [sess, view, info], api_name="undo_click")
        acc.click(lambda s: (s, *app.accept(s)), [sess], [sess, gal, info], api_name="accept")
        rm.click(lambda s: (s, *app.remove_last_support(s)), [sess], [sess, gal, info], api_name="remove_last_support")
        build_btn.click(on_build, [sess, prompt], [sess, summary, pack_out], api_name="build")
        pack_in.upload(on_load, [sess, pack_in], [sess, pack_info, prompt], api_name="load_pack")
        run_btn.click(on_run, [sess, queries, prompt, top1], [sess, out_gal, table, run_info], api_name="apply")
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.environ.get("CMAS_SAM3_CKPT"), help="SAM3 checkpoint (sam3.pt)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--examples", default=os.environ.get("CMAS_EXAMPLES"),
                    help="optional local manifest (demo/make_examples_manifest.py) for the Examples tab")
    a = ap.parse_args()
    if not a.checkpoint:
        sys.exit("pass --checkpoint /path/to/sam3.pt or set CMAS_SAM3_CKPT (download sam3.pt from the official SAM3 release)")
    app = App(a.checkpoint, a.device)
    examples = None
    if a.examples:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from examples_tab import Examples
        examples = Examples(app, a.examples)
    build_ui(app, examples).queue(default_concurrency_limit=1).launch(server_name=a.host, server_port=a.port, share=False)


if __name__ == "__main__":
    main()
