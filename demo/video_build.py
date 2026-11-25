"""Video tab, sub-tab "Build a pack from support videos": a CMAS steering pack from annotated frames of support videos
and / or photos, with exactly the code path of the image Supports / Build tabs (``collect_supports`` -> ``build_cmas``):
optimised click per support (40 Adam steps, lr 0.1), leave-one-support-out site search over the 54 sites (incl.
decoder.i.block) when some class has >= 3 supports (else the default site), alpha = mean rms(a) / mean rms(V_c);
one site and one alpha for the task, V_c per class. Supports are downscaled to a longer side of 1024 px for the click
optimisation (as in the Supports tab).

Per support: pick a source (video / frame zip / photo) and a frame, then define the class region by clicks (SAM3 text +
clicks live mask, top-1 fallback, Accept) or by an uploaded mask (binary PNG for the class in the name box, or a label map /
zip of per-frame label maps with an id -> class mapping such as 'bicycle=1; person=2', 255 = void). Several classes can be
annotated. After Build, the top-12 sites of the search can be selected (default: the best one; alpha recomputed by the rule
at that site), and the pack becomes this session's pack: it is offered as the session pack
in the "With a steering pack" and "Test-time adaptation" sub-tabs, and as a download.
"""
import io
import os
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from cmas import Support, build_cmas, build_pack, collect_supports

import video_tab as VT
import video_tta as TT
from examples_tab import CLICK_SIZE, draw_click

MAX_SIDE = 1024          # as demo/app.py: supports are downscaled for the click optimisation (GPU memory)
MAX_SOURCE_FRAMES = 600


class BuildState:
    def __init__(self):
        self.sources = []        # [{"name", "frames": [(frame name, uint8 HxWx3)], "fps"}]
        self.si = 0
        self.fi = 0
        self.clicks = []         # [(x, y, label)] on the current frame, for the class in the name box
        self.pred = None
        self.pred_key = None     # (si, fi, class) the clicks belong to
        self.supports = []       # accepted [{"cls", "image", "mask", "name"}]
        self.task = None         # collected {class: [Support]} of the last build
        self.result = None       # SearchResult of the last build
        self._enc = (None, None)
        self.click_size = CLICK_SIZE   # click-marker radius (slider)
        self.load_note = ""            # last 'N support files loaded (...)' line
        self.mask_args = None          # uploaded mask (file, ids text, class) for the preview
        self.mask_note = ""
        self.show_gt = True


class BuildRunner:
    def __init__(self, app):
        self.app = app

    @staticmethod
    def st(s):
        if getattr(s, "vbuild", None) is None:
            s.vbuild = BuildState()
        return s.vbuild

    # ------------------------------------------------------------------ sources / navigation
    def add_files(self, s, paths, progress=None):
        """Add support sources (videos / frame zips / photos). progress(fraction, desc) per file."""
        b = self.st(s)
        added = []
        paths = [p for p in (paths or []) if not (os.path.splitext(p)[1].lower() in VT.IMG_EXT
                                                   and os.path.basename(p).lower().endswith(("_mask.png", "_masks.png")))]
        n = len(paths)
        for k, p in enumerate(paths):
            ext = os.path.splitext(p)[1].lower()
            name = os.path.basename(p)
            kind = "video" if ext in VT.VIDEO_EXT else ("frame zip" if ext == ".zip" else "photo")
            if progress:
                progress(k / max(1, n), f"decoding {kind} {k + 1}/{n}: {name} ...")
            try:
                if ext in VT.VIDEO_EXT or ext == ".zip":
                    frames, fps = VT.read_frames(video=p, every=1, max_frames=MAX_SOURCE_FRAMES)
                elif ext in VT.IMG_EXT:
                    frames, fps = [(os.path.splitext(name)[0], VT._fit(Image.open(p).convert("RGB")))], None
                else:
                    raise ValueError("unsupported file type")
            except Exception as e:                        # unreadable file: say which one, keep the others
                raise ValueError(f"could not read {name}: {e}") from e
            if frames:
                b.sources.append({"name": name, "frames": frames, "fps": fps})
                added.append((name, len(frames)))
                if progress:
                    progress((k + 1) / max(1, n), f"{kind} {k + 1}/{n}: {name}: {len(frames)} frame{'s' if len(frames) > 1 else ''}")
        if not added:
            raise ValueError("No video / frame zip / image found in the upload (mask PNGs go into the mask box).")
        b.load_note = (f"{len(added)} support file{'s' if len(added) > 1 else ''} loaded ("
                       + ", ".join(f"{nm}: {nf} frame{'s' if nf > 1 else ''}" for nm, nf in added) + ")")
        b.si = len(b.sources) - len(added)
        b.fi = len(b.sources[b.si]["frames"]) // 2
        self._reset_clicks(b)
        return added

    def remove_source(self, s):
        b = self.st(s)
        if b.sources:
            b.sources.pop(b.si)
            b.si = max(0, min(b.si, len(b.sources) - 1))
            b.fi = len(b.sources[b.si]["frames"]) // 2 if b.sources else 0
            self._reset_clicks(b)

    def set_source(self, s, label):
        b = self.st(s)
        for k, src in enumerate(b.sources):
            if self.source_label(k, src) == label and k != b.si:
                b.si, b.fi = k, len(src["frames"]) // 2
                self._reset_clicks(b)

    @staticmethod
    def source_label(k, src):
        n = len(src["frames"])
        return f"{k + 1}. {src['name']} ({n} frame{'s' if n > 1 else ''})"

    def source_labels(self, s):
        b = self.st(s)
        return [self.source_label(k, x) for k, x in enumerate(b.sources)]

    def set_frame(self, s, fi):
        b = self.st(s)
        if b.sources:
            n = len(b.sources[b.si]["frames"])
            nf = int(min(max(0, int(fi)), n - 1))
            if nf != b.fi:
                b.fi = nf
                self._reset_clicks(b)

    @staticmethod
    def _reset_clicks(b):
        b.clicks, b.pred, b.pred_key = [], None, None

    def _frame(self, b):
        if not b.sources:
            raise ValueError("Add a support video / photo first ('Add support files').")
        return b.sources[b.si]["frames"][b.fi]

    def _state(self, b):
        key = (b.si, b.fi)
        if b._enc[0] != key:
            b._enc = (key, self.app.sam.encode(self._frame(b)[1]))
        return b._enc[1]

    # ------------------------------------------------------------------ region by clicks
    def click(self, s, x, y, label, cls):
        b = self.st(s)
        self._frame(b)
        cls = " ".join((cls or "").split())
        if not cls:
            raise ValueError("Type the class name (e.g. 'bicycle') first, then click on the object.")
        if b.pred_key and b.pred_key[2] != cls:          # the class changed: start a new mask
            self._reset_clicks(b)
        b.clicks.append((float(x), float(y), 1 if label in (1, "positive", True) else 0))
        return self._predict(b, cls)

    def _predict(self, b, cls):
        if not b.clicks:
            b.pred, b.pred_key = None, None
            return None
        with self.app.lock:
            b.pred = self.app.sam.predict(self._state(b), cls, points=[(x, y) for x, y, _ in b.clicks],
                                          labels=[l for *_, l in b.clicks])
        b.pred_key = (b.si, b.fi, cls)
        return b.pred

    def undo(self, s, cls):
        b = self.st(s)
        if b.clicks:
            b.clicks.pop()
            self._predict(b, " ".join((cls or "").split()) or (b.pred_key[2] if b.pred_key else ""))

    def clear(self, s):
        self._reset_clicks(self.st(s))

    def accept_clicks(self, s):
        b = self.st(s)
        if b.pred is None or not b.pred_key:
            raise ValueError("Click on the object first (the live mask is what gets accepted).")
        m = TT._shown_mask(b.pred)
        if not m.any():
            raise ValueError("Empty mask: add clicks until the object is covered.")
        name, fr = self._frame(b)
        cls = b.pred_key[2]
        b.supports.append({"cls": cls, "image": fr, "mask": m, "name": f"{b.sources[b.si]['name']}#{name}", "by": "clicks"})
        self._reset_clicks(b)
        return cls

    # ------------------------------------------------------------------ region by uploaded mask
    def _frame_masks(self, b, mask_file, id_text, cls):
        """{class: (mask, void)} of the current frame from an uploaded mask file, and a match report. Binary masks
        (0 / 255, 0 / 1) are auto-detected; zips are matched to the source's frames by file stem (inner folders ignored),
        frame number, or - for frames decoded from a video - by order (``video_tab.match_plan``)."""
        name, fr = self._frame(b)
        cls = " ".join((cls or "").split())
        id_map = TT.parse_id_map(id_text, [cls] if cls else []) if (id_text or "").strip() else None
        if not id_map and not cls:
            raise ValueError("Type the class name for a binary mask, or give an id mapping like 'bicycle=1; person=2'.")
        classes = list(id_map) if id_map else [cls]
        src = b.sources[b.si]
        if mask_file.lower().endswith(".zip"):
            gts = TT.read_gt_classes(mask_file, classes, id_map=id_map)
            if not id_map and cls not in gts:               # flat or single-folder zip of binary masks
                flat = {}
                for g in VT.zip_mask_groups(mask_file).values():
                    flat.update(g)
                gts = {cls: {k: (v, None) for k, v in flat.items()}}
            names = [n for n, _ in src["frames"]]
            out, note = {}, []
            for c in classes:
                plan, method = VT.match_plan(names, gts.get(c, {}).keys(), src["fps"] is not None)
                note.append(VT.gt_report(plan, method, len(names), f"mask {c}" if len(classes) > 1 else "mask"))
                if name in plan:
                    data, ids = gts[c][plan[name]]
                    out[c] = VT.read_mask(data, fr.shape, ids)
            return out, "; ".join(note)
        out = {c: VT.read_mask(mask_file, fr.shape, id_map[c] if id_map else None) for c in classes}
        return out, f"mask: {os.path.basename(mask_file)} on the current frame"

    def set_mask_preview(self, s, mask_file, id_text, cls, show=True):
        b = self.st(s)
        b.mask_args = (mask_file, id_text, cls) if mask_file else None
        b.show_gt = bool(show)
        b.mask_note = ""
        if b.mask_args and b.sources:
            try:
                _, b.mask_note = self._frame_masks(b, *b.mask_args)
            except ValueError as e:
                b.mask_note = str(e)

    def accept_mask(self, s, mask_file, id_text, cls):
        """mask_file: PNG (binary for the class in the name box, or a label map with id_text) or a zip of per-frame PNGs
        (matched to the current frame, see ``_frame_masks``). Returns the classes accepted."""
        b = self.st(s)
        name, fr = self._frame(b)
        if not mask_file:
            raise ValueError("Upload a mask PNG (or a zip of per-frame masks) first.")
        masks, note = self._frame_masks(b, mask_file, id_text, cls)
        if not masks:
            raise ValueError(f"No mask for frame {name} in {os.path.basename(mask_file)} ({note}).")
        done = []
        for c, (m, void) in masks.items():
            if not m.any():
                continue                                  # class absent on this frame: nothing to accept
            b.supports.append({"cls": c, "image": fr, "mask": m, "name": f"{b.sources[b.si]['name']}#{name}", "by": "mask"})
            done.append(c)
        if not done:
            raise ValueError(f"The mask has no pixel of {', '.join(masks)} on frame {name}.")
        self._reset_clicks(b)
        return done

    def remove_last(self, s):
        b = self.st(s)
        if b.supports:
            b.supports.pop()

    # ------------------------------------------------------------------ build
    def build(self, s, progress=None):
        b = self.st(s)
        if not b.supports:
            raise ValueError("Accept at least one support region first.")
        log = []
        say = lambda m: (log.append(m), progress(m) if progress else None)
        task = {}
        for k, x in enumerate(b.supports):
            task.setdefault(x["cls"], []).append(Support(x["cls"], x["image"], x["mask"], name=f"s{k + 1} {x['name']}"))
        import time
        t0 = time.time()
        with self.app.lock:
            collect_supports(self.app.sam, [x for ss in task.values() for x in ss], max_side=MAX_SIDE, log=say)
            pack, res = build_cmas(self.app.sam, task, log=say)
        b.task, b.result = task, res
        pack.info.update({"source": "demo video tab", "seconds": round(time.time() - t0, 1)})
        s.pack = pack
        return pack, res

    def ranking(self, s, k=12):
        b = self.st(s)
        return (b.result.ranking[:k] if b.result else [])

    def switch_site(self, s, site):
        """Rebuild the pack at another site of the ranking (same collected supports; alpha by the magnitude-matching rule there)."""
        b = self.st(s)
        if b.task is None:
            raise ValueError("Build the pack first.")
        info = dict(s.pack.info) if getattr(s, "pack", None) is not None else {}
        info.update({"site_rule": "loo, user-selected from the top-12" if b.result else "user-selected"})
        s.pack = build_pack(b.task, site, info=info)
        return s.pack

    # ------------------------------------------------------------------ views
    def view(self, s, cls=""):
        b = self.st(s)
        if not b.sources:
            return None
        name, fr = b.sources[b.si]["frames"][b.fi]
        a = fr.astype(np.float32).copy()
        for x in b.supports:                               # accepted regions on this frame (cyan outline)
            if x["image"] is fr:
                a[VT._outline(x["mask"])] = (0, 200, 230)
        if b.show_gt and b.mask_args:                     # uploaded mask of this frame: yellow outline (preview)
            try:
                for m, _ in self._frame_masks(b, *b.mask_args)[0].values():
                    a[VT._outline(m)] = (250, 210, 30)
            except (ValueError, OSError):
                pass
        if b.pred is not None:
            m = TT._shown_mask(b.pred)
            a[m] = 0.5 * a[m] + 0.5 * np.array((40, 200, 70), np.float32)
            a[VT._outline(m)] = (40, 200, 70)
        im = Image.fromarray(a.astype(np.uint8))
        d = ImageDraw.Draw(im)
        for x, y, l in b.clicks:
            draw_click(d, x, y, bool(l), b.click_size, im.size)
        d.rectangle([0, 0, im.size[0], 20], fill=(0, 0, 0))
        d.text((4, 4), f"{b.sources[b.si]['name']}  frame {b.fi + 1}/{len(b.sources[b.si]['frames'])} [{name}]",
               fill=(255, 255, 255))
        return np.asarray(im)

    def status(self, s):
        b = self.st(s)
        if not b.sources:
            return "Add support videos / frame zips / photos to start."
        lines = ([f"**{b.load_note}**"] if b.load_note else []) + \
            [f"**{len(b.sources)} source(s)**; showing {b.sources[b.si]['name']} frame {b.fi + 1}."]
        if b.mask_note:
            lines.append(b.mask_note + (" - yellow outline" if b.show_gt else " - hidden"))
        if b.pred is not None:
            p = b.pred
            lines.append(f"Live mask for **{b.pred_key[2]}** ({len(b.clicks)} click(s)): "
                         + (f"{len(p.scores)} instance(s), max score {float(p.scores.max()):.2f}" if not p.empty
                            else f"top-1 fallback (score {p.top1_score:.2f})") + " - press **Accept clicked mask**.")
        per = {}
        for x in b.supports:
            per.setdefault(x["cls"], []).append(x["name"])
        if per:
            lines.append("**Accepted supports:** " + "; ".join(f"{c}: {len(v)}" for c, v in per.items())
                         + (" - the leave-one-out site search needs >= 3 supports for some class (else the default site)."
                            if max(map(len, per.values())) < 3 else ""))
        else:
            lines.append("No support accepted yet.")
        return "\n\n".join(lines)

    def gallery(self, s):
        b = self.st(s)
        out = []
        for k, x in enumerate(b.supports):
            a = x["image"].astype(np.float32).copy()
            a[x["mask"]] = 0.5 * a[x["mask"]] + 0.5 * np.array((40, 200, 70), np.float32)
            out.append((a.astype(np.uint8), f"s{k + 1} {x['cls']} | {x['name']} ({x['by']})"))
        return out

    def pack_summary(self, s, res=None):
        b = self.st(s)
        pack = s.pack
        task = b.task or {}
        lines = [f"### Pack: {', '.join(task)} ({sum(map(len, task.values()))} supports, "
                 f"{sum(x.valid for ss in task.values() for x in ss)} usable)"]
        for c, ss in task.items():
            for x in ss:
                lines.append(f"- {c} / {x.name}: text-only Dice "
                             f"{'n/a' if x.base_dice is None else f'{x.base_dice:.3f}'} -> optimised click "
                             f"{'n/a' if x.opt_dice is None else f'{x.opt_dice:.3f}'}" + ("" if x.valid else " (not usable)"))
        r = b.result
        if r is None:
            lines.append(f"- fewer than 3 supports for every class: default site **{pack.site}** (no leave-one-out search)")
        elif r.site is None and pack.site is None:
            lines.append(f"- leave-one-support-out: no site improves the supports (best {r.ranking[0]['site']} "
                         f"{r.ranking[0]['delta']:+.3f}) -> **no steering**; pick a site below to force one")
        else:
            lines.append(f"- leave-one-support-out over {len(r.units)} units; best **{r.ranking[0]['site']}** "
                         f"({r.ranking[0]['delta']:+.3f}, {r.ranking[0]['up']} up / {r.ranking[0]['down']} down)")
        if pack.site:
            lines.append(f"- pack site **{pack.site}**, alpha **{pack.alpha:.3f}** (mean rms(a) / mean rms(V_c)); "
                         f"now available as *pack built in this session* in the other sub-tabs")
        return "\n".join(lines)

    def save(self, s):
        path = os.path.join(tempfile.mkdtemp(prefix="cmas_pack_"),
                            "cmas_" + "_".join(c.replace(" ", "_") for c in s.pack.prompts or ["none"]) + ".pt")
        s.pack.save(path)
        return path


# ---------------------------------------------------------------------------------------------------- UI
def add_ui(app, sess):
    import gradio as gr
    R = BuildRunner(app)
    gr.Markdown("**Build a CMAS pack from support videos / photos** (the paper protocol, same code as tabs 2-3). "
                "**1.** *Add support files* (videos, frame zips, photos; add more at any time). **2.** Pick a source and a "
                "frame. **3.** Type the class name and either **click on the object** (SAM3 text + clicks shows the mask; "
                "*Accept clicked mask*) or upload its mask (binary PNG for the class in the name box, or label maps with ids "
                "like `bicycle=1; person=2`; a zip of per-frame PNGs is matched to the frame) and *Accept uploaded mask*. "
                "Several classes and frames are fine; 3-5 supports per class enable the leave-one-support-out site search. "
                "**4. Build pack**: optimised click per support (40 Adam steps), search over the 54 sites (incl. "
                "decoder.i.block). Then pick another of the top-12 sites if you like; the pack is used by the other "
                "sub-tabs as *this session's pack* and can be downloaded.")
    with gr.Row():
        add_btn = gr.UploadButton("Add support files (videos / frame zips / photos)", file_count="multiple",
                                  file_types=list(VT.VIDEO_EXT) + [".zip"] + list(VT.IMG_EXT), variant="primary")
        src = gr.Dropdown([], label="Support source", interactive=True)
        rm_src = gr.Button("Remove this source")
    with gr.Row():
        with gr.Column(scale=3):
            view = gr.Image(label="Support frame: click on the object", type="numpy", interactive=False, height=480,
                            buttons=[])
            fsl = TT.frame_slider(gr, label="frame (drag, type a number + Enter, or step)", elem_id="vb_frame")
            TT.steppers(gr, fsl, "vb_frame")
            with gr.Row():
                b_first, b_mid, b_last = gr.Button("first", size="sm"), gr.Button("middle", size="sm"), gr.Button("last", size="sm")
        with gr.Column(scale=2):
            cname = gr.Textbox(label="Class name (text prompt)", placeholder="e.g. bicycle")
            with gr.Row():
                ctype = gr.Radio(["positive", "negative"], value="positive", label="Click type")
                csize = gr.Slider(1, 20, value=CLICK_SIZE, step=1, label="Click size",
                                  info="marker radius, px per 1000 px of the frame")
            with gr.Row():
                b_undo, b_clear = gr.Button("Undo click"), gr.Button("Clear clicks")
            b_acc = gr.Button("Accept clicked mask", variant="primary")
            mfile = gr.File(label="... or a mask: PNG (binary / label map) or zip of per-frame PNGs",
                            file_types=[".png", ".zip"])
            mids = gr.Textbox(label="label-map ids per class (e.g. 'bicycle=1; person=2'); empty = binary mask of the class above")
            show_gt = gr.Checkbox(label="show the uploaded mask (yellow outline); accepted supports are cyan", value=True)
            b_accm = gr.Button("Accept uploaded mask for this frame")
            status = gr.Markdown("Add support videos / frame zips / photos to start.")
    with gr.Row(visible=False):
        cx, cy = gr.Number(label="x"), gr.Number(label="y")
        b_xy = gr.Button("vb add click")
        fnum = gr.Number(label="frame index")
        b_goto = gr.Button("vb goto")
    gal = gr.Gallery(label="Accepted supports", columns=6, height=220, object_fit="contain")
    b_rm = gr.Button("Remove last support", size="sm")
    b_build = gr.Button("Build pack", variant="primary")
    summary = gr.Markdown()
    site_dd = gr.Dropdown([], label="Site (top-12 of the leave-one-support-out search, mean Dice gain; the pack's alpha is recomputed from all supports by the magnitude-matching rule)",
                          interactive=True)
    with gr.Row():
        pack_file = gr.File(label="Steering pack (.pt)", scale=3)
        use_btn = gr.Button("Use this pack on a video →", variant="primary", scale=1)

    path = lambda x: None if x is None else (x if isinstance(x, str) else x.name)
    H = dict(show_progress="hidden")

    def refresh(s, msg=""):
        if msg:
            gr.Warning(msg)
        return s, R.view(s), (f"**{msg}**\n\n" if msg else "") + R.status(s), R.gallery(s)

    def refresh_nav(s, msg=""):
        b = R.st(s)
        a = refresh(s, msg)
        n = len(b.sources[b.si]["frames"]) if b.sources else 1
        labels = R.source_labels(s)
        return (*a, gr.update(maximum=max(2, n), value=b.fi + 1),
                gr.update(choices=labels, value=labels[b.si] if labels else None))

    outs = [sess, view, status, gal]
    outs_nav = outs + [fsl, src]

    def guard(fn, nav=False):
        r = refresh_nav if nav else refresh

        def f(s, *a):
            try:
                fn(s, *a)
                return r(s)
            except ValueError as e:
                return r(s, str(e))
        return f

    def on_add(s, files, progress=gr.Progress()):
        paths = [path(x) for x in (files or [])]
        progress(0, desc=f"received {len(paths)} file(s), decoding ...")
        return guard(lambda s, f: R.add_files(s, f, progress=lambda k, d: progress(k, desc=d)), True)(s, paths)

    def on_select(s, lab, name, evt: gr.SelectData):
        return guard(lambda s: R.click(s, evt.index[0], evt.index[1], lab, name))(s)

    def nav(where):
        def f(s):
            b = R.st(s)
            if not b.sources:
                return refresh_nav(s, "Add a support video / photo first.")
            n = len(b.sources[b.si]["frames"])
            R.set_frame(s, {"first": 0, "middle": n // 2, "last": n - 1}[where])
            return refresh_nav(s)
        return f

    def on_build(s, progress=gr.Progress()):
        try:
            pack, res = R.build(s, progress=lambda m: progress(0, desc=m))
        except ValueError as e:
            gr.Warning(str(e))
            return s, f"**{e}**", gr.update(), None
        rk = R.ranking(s)
        choices = [f"{x['site']}  ({x['delta']:+.3f})" for x in rk]
        return (s, R.pack_summary(s), gr.update(choices=choices, value=choices[0] if (choices and pack.site) else None),
                R.save(s))

    def on_site(s, choice):
        if not choice or R.st(s).task is None:
            return s, gr.update(), gr.update()
        site = choice.split()[0]
        if getattr(s, "pack", None) is not None and s.pack.site == site:
            return s, gr.update(), gr.update()            # no change (e.g. the value set by Build): no rebuild
        R.switch_site(s, site)
        return s, R.pack_summary(s), R.save(s)

    # the browser uploads the chosen files before .upload fires (no server event during the transfer): say so at once
    add_btn.click(None, None, [status], js="() => '**Uploading the chosen files ...** (decoding starts when the upload "
                  "finishes; large videos take a moment)'", api_name=False, queue=False)
    busy = [add_btn, b_build, rm_src]                     # disabled while files are decoded / the pack is built
    lock = lambda: [gr.update(interactive=False)] * len(busy)
    unlock = lambda: [gr.update(interactive=True)] * len(busy)
    # progress is shown on the status text only (show_progress_on), never over the click canvas
    add_btn.upload(lock, None, busy, queue=False, api_name=False, show_progress="hidden").then(
        on_add, [sess, add_btn], outs_nav, api_name="vb_add_files", show_progress_on=[status]).then(
        unlock, None, busy, queue=False, api_name=False, show_progress="hidden")
    src.input(guard(lambda s, v: R.set_source(s, v), True), [sess, src], outs_nav, api_name="vb_source", **H)
    rm_src.click(guard(lambda s: R.remove_source(s), True), [sess], outs_nav, api_name="vb_remove_source")
    fsl.change(guard(lambda s, k: R.set_frame(s, int(k or 1) - 1)), [sess, fsl], outs, api_name=False,
               trigger_mode="always_last", **H)
    b_goto.click(guard(lambda s, k: R.set_frame(s, int(k)), True), [sess, fnum], outs_nav, api_name="vb_goto", **H)
    b_first.click(nav("first"), [sess], outs_nav, api_name=False, **H)
    b_mid.click(nav("middle"), [sess], outs_nav, api_name=False, **H)
    b_last.click(nav("last"), [sess], outs_nav, api_name=False, **H)
    view.select(on_select, [sess, ctype, cname], outs, api_name=False, **H)

    def on_size(s, v):                                     # redraw only (no SAM3 run)
        R.st(s).click_size = float(v)
        return s, R.view(s)

    csize.change(on_size, [sess, csize], [sess, view], api_name=False, trigger_mode="always_last", **H)
    b_xy.click(guard(lambda s, x, y, l, n: R.click(s, x, y, l, n)), [sess, cx, cy, ctype, cname], outs,
               api_name="vb_click", **H)
    b_undo.click(guard(lambda s, n: R.undo(s, n)), [sess, cname], outs, api_name="vb_undo", **H)
    b_clear.click(guard(lambda s: R.clear(s)), [sess], outs, api_name="vb_clear", **H)
    b_acc.click(guard(lambda s: R.accept_clicks(s)), [sess], outs, api_name="vb_accept", **H)
    b_accm.click(guard(lambda s, f, i, n: R.accept_mask(s, path(f), i, n)), [sess, mfile, mids, cname], outs,
                 api_name="vb_accept_mask", **H)
    b_rm.click(guard(lambda s: R.remove_last(s)), [sess], outs, api_name="vb_remove_last", **H)

    def on_mask(s, f, i, n, sg):
        b = R.st(s)
        key = (path(f), (i or "").strip(), " ".join((n or "").split()) if not (i or "").strip() else "", bool(sg))
        if getattr(b, "_mask_key", None) == key:          # unchanged (e.g. a blur): no re-render that could swallow a click
            return s, gr.update(), gr.update(), gr.update()
        b._mask_key = key
        R.set_mask_preview(s, path(f), i, n, sg)
        return refresh(s)

    m_in = [sess, mfile, mids, cname, show_gt]
    mfile.change(on_mask, m_in, outs, api_name="vb_mask_preview", **H)
    mids.blur(on_mask, m_in, outs, api_name=False, **H)
    mids.submit(on_mask, m_in, outs, api_name=False, **H)
    show_gt.change(on_mask, m_in, outs, api_name=False, **H)
    done = b_build.click(lock, None, busy, queue=False, api_name=False, show_progress="hidden").then(
        on_build, [sess], [sess, summary, site_dd, pack_file], api_name="vb_build", show_progress_on=[summary]).then(
        unlock, None, busy, queue=False, api_name=False, show_progress="hidden")
    site_dd.input(on_site, [sess, site_dd], [sess, summary, pack_file], api_name="vb_site")
    return {"runner": R, "done": done, "use_btn": use_btn}
