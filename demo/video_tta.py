"""Video test-time adaptation (TTA) for the CMAS demo: the natural-image counterpart of the medical demo's "clicked slices".

The user loads a video (or frame zip / frame images), picks a frame, types a class name and clicks on the object (positive /
negative; SAM3 text + clicks shows the mask live, top-1 fallback if no instance passes 0.5, as in the Supports tab). Several
classes can be annotated (each its own colour and clicks), each on one or more frames.

Run (``cmas.tta``): per class, v_c = act(text + clicks) - act(text) at the steering site on each of its annotated frames,
averaged over them (V_c). Site / strength: those of a CMAS pack (shipped, built in this session, or uploaded; alpha * V_c),
or "none" = the default site ``encoder.3.self_attn`` (the site every LVIS-92i fold chose) with the magnitude-matching rule per class
(alpha_c = rms(a_c) / rms(V_c)). Every loaded frame is then segmented text-only and with text + alpha * V_c (one SAM3
image-model forward per frame and class, no tracking); a class's annotated frames keep their text + clicks output (the mask
the user saw).

Several classes: masks are computed per class independently. Overlaps are shown tinted in both colours (default) or resolved
by score ("resolve overlaps by score": each pixel goes to the class whose covering instance has the highest score; for the
annotated frames of a class that is the score of its text + clicks instance). Downloads are per class and follow the same choice.
"""
import csv
import io
import json
import os
import tempfile
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from cmas import DEFAULT_SITE, SteeringPack, Steerer, mean_case_vector, predict, tta_pack

import video_tab as VT
from examples_tab import CLICK_SIZE, draw_click

PALETTE = [(40, 200, 70), (255, 140, 0), (230, 40, 200), (0, 200, 230), (240, 220, 40), (230, 40, 40), (120, 90, 255),
           (150, 255, 150)]
NONE_SITE = f"none: default site {DEFAULT_SITE}, alpha = rms(a)/rms(v) per class"


class TTAState:
    def __init__(self):
        self.frames = []           # [(name, uint8 HxWx3)]
        self.fps = None
        self.every = 1
        self.gt_dir = None         # example videos: GT folder of their single class
        self.example_prompt = None
        self.classes = {}          # name -> {"color", "clicks": {fi: [(x, y, label)]}, "preds": {fi: Prediction}}
        self.active = None
        self.fi = 0
        self.click_size = CLICK_SIZE   # click-marker radius (slider)
        self.show_gt = True            # GT outlines (yellow) on the frame viewer and the results
        self.gt_view = []              # GT preview groups: [(label, {stem: (data, ids)}, plan)]
        self.gt_note = ""
        self.result = None         # last run: {"panels": [side-by-side frames], "names": [...], "rows": [...]}
        self._enc = (None, None)   # (frame index, encoded state)


def _norm(s):
    return " ".join(str(s).replace("_", " ").split()).lower()


def _shown_mask(pred):
    """The mask shown for text + clicks: SAM3's default output, or the top-1 instance if none passes 0.5."""
    return pred.mask.cpu().numpy() if not pred.empty else pred.top1_mask.cpu().numpy()


def _score_map(pred, fallback=False):
    """Per pixel the highest score of an instance covering it (0 elsewhere)."""
    if fallback and pred.empty:
        m = pred.top1_mask.cpu().numpy()
        return np.where(m, pred.top1_score, 0.0).astype(np.float32)
    h, w = pred.mask.shape
    out = np.zeros((h, w), np.float32)
    for m, s in zip(pred.instance_masks, pred.scores.tolist()):
        mm = m.cpu().numpy()
        out[mm] = np.maximum(out[mm], s)
    return out


def resolve(masks, scores):
    """masks / scores: {class: HxW}; each pixel covered by several classes goes to the highest-scoring one."""
    names = list(masks)
    if len(names) < 2:
        return dict(masks)
    st = np.stack([np.where(masks[c], scores[c], -1.0) for c in names])
    win = st.argmax(0)
    return {c: masks[c] & (win == k) for k, c in enumerate(names)}


def parse_id_map(text, classes=()):
    """'person=2; bicycle=1' or 'dog=1,2; scale=4' -> {class: [ids]} (class names matched like the GT folders)."""
    out = {}
    by_norm = {_norm(c): c for c in classes}
    for part in (text or "").replace("\n", ";").split(";"):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"GT id mapping: expected 'class=id[,id]', got {part.strip()!r}")
        name, ids = part.split("=", 1)
        cls = by_norm.get(_norm(name), " ".join(name.split()))
        out[cls] = [int(x) for x in ids.replace(" ", "").split(",") if x]
    return out


def read_gt_classes(gt_zip=None, classes=(), gt_dir=None, id_map=None):
    """{class: {frame stem: (bytes | path, ids or None)}}.
      * binary masks (0 / 255 or 0 / 1, auto-detected): a zip with one folder per class (<class>/<frame>.png) or, with one
        class, flat PNGs (any single inner folder, e.g. clip_masks/, is fine); gt_dir (example videos) = the single class;
      * label maps (e.g. DAVIS instance masks: 0 background, 1..K objects, 255 void): PNGs + id_map {class: [ids]}; the
        class mask is the union of its ids; 255 is void only in label maps (see ``video_tab.decode_mask``)."""
    if gt_dir:
        return {classes[0]: {k: (v, None) for k, v in VT.read_gt(gt_dir=gt_dir).items()}} if classes else {}
    if not gt_zip:
        return {}
    groups = VT.zip_mask_groups(gt_zip)
    by_norm = {_norm(c): c for c in classes}
    out = {}
    if id_map:                                   # label maps (or binary files with a mapping): every file, every class
        flat = {}
        for g in groups.values():
            flat.update(g)
        return {c: {k: (v, ids) for k, v in flat.items()} for c, ids in id_map.items() if c in classes}
    for folder, files in groups.items():
        cls = by_norm.get(_norm(folder))
        if cls is None and len(classes) == 1 and (len(groups) == 1 or folder == ""):
            cls = classes[0]
        if cls is not None:
            out.setdefault(cls, {}).update({k: (v, None) for k, v in files.items()})
    return out


def gt_mask(gts, name, shape, frame_names=None, from_video=False):
    """(mask, void) of frame ``name`` from read_gt_classes entries, matched with ``video_tab.match_plan`` over
    ``frame_names`` (default: this frame only); (None, None) if none."""
    plan, _ = VT.match_plan(frame_names or [name], gts.keys(), from_video)
    if name not in plan:
        return None, None
    data, ids = gts[plan[name]]
    return VT.read_mask(data, shape, ids)


def dice_void(p, g, void=None):
    if void is not None:
        p, g = p & ~void, g & ~void
    return VT.dice(p, g)


class TTARunner:
    def __init__(self, app, video_runner):
        self.app, self.vr = app, video_runner

    @staticmethod
    def st(s):
        if getattr(s, "tta", None) is None:
            s.tta = TTAState()
        return s.tta

    def steer_choices(self):
        return [NONE_SITE] + [c for c in self.vr.pack_choices()]

    # ------------------------------------------------------------------ loading / navigation
    def load(self, s, video=None, frame_files=None, every=1, max_frames=120, example=None):
        t = self.st(s)
        frames_dir = None
        t.gt_dir, t.example_prompt = None, None
        if example:
            ex = self.vr.example_videos[example]
            frames_dir, t.gt_dir, t.example_prompt = ex["frames_dir"], ex.get("gt_dir"), ex["prompt"]
            video = frame_files = None
        frames, fps = VT.read_frames(video, frame_files, frames_dir, every, int(max_frames))
        if not frames:
            raise ValueError("No frames: upload a video, a zip of frames or frame images.")
        t.frames, t.fps, t.every = frames, fps, max(1, int(every))
        t.classes, t.active, t.fi, t._enc = {}, None, len(frames) // 2, (None, None)
        t.result = None
        t.gt_view, t.gt_note = [], ""
        if t.gt_dir:
            self.set_gt(s, None)
        return t

    def _state(self, t, fi):
        if t._enc[0] != fi:
            t._enc = (fi, None)
            t._enc = (fi, self.app.sam.encode(t.frames[fi][1]))
        return t._enc[1]

    def set_frame(self, s, fi):
        t = self.st(s)
        if t.frames:
            t.fi = int(min(max(0, int(fi)), len(t.frames) - 1))
        return t

    def add_class(self, s, name):
        t = self.st(s)
        name = " ".join((name or "").split())
        if not name:
            raise ValueError("Type a class name first.")
        if name not in t.classes:
            t.classes[name] = {"color": PALETTE[len(t.classes) % len(PALETTE)], "clicks": {}, "preds": {}}
        t.active = name
        return t

    def remove_class(self, s, name):
        t = self.st(s)
        t.classes.pop(name, None)
        if t.active == name:
            t.active = next(iter(t.classes), None)
        return t

    # ------------------------------------------------------------------ clicks
    def _refresh(self, t, cls, fi):
        c = t.classes[cls]
        pts = c["clicks"].get(fi) or []
        if not pts:
            c["clicks"].pop(fi, None)
            c["preds"].pop(fi, None)
            return None
        with self.app.lock:
            pred = self.app.sam.predict(self._state(t, fi), cls, points=[(x, y) for x, y, _ in pts],
                                        labels=[l for _, _, l in pts])
        c["preds"][fi] = pred
        return pred

    def click(self, s, x, y, label, name=None):
        """One click on the current frame. name = the class-name box: a new name is added (and selected) on the fly, an
        existing one is selected, so the first click after typing a name counts (no separate 'Add' needed)."""
        t = self.st(s)
        if not t.frames:
            raise ValueError("No frames loaded: upload a video / zip / frame images (they load automatically) or pick an "
                             "example video, then click on the frame.")
        name = " ".join((name or "").split())
        if name:
            self.add_class(s, name)
        if not t.active:
            raise ValueError("Type a class name (e.g. 'bicycle') in 'Class name' first, then click on the object.")
        lab = 1 if label in (1, "positive", True) else 0
        t.classes[t.active]["clicks"].setdefault(t.fi, []).append((float(x), float(y), lab))
        return self._refresh(t, t.active, t.fi)

    def undo(self, s):
        t = self.st(s)
        if t.active and t.classes[t.active]["clicks"].get(t.fi):
            t.classes[t.active]["clicks"][t.fi].pop()
            return self._refresh(t, t.active, t.fi)
        return None

    def clear_frame(self, s):
        t = self.st(s)
        if t.active:
            t.classes[t.active]["clicks"].pop(t.fi, None)
            t.classes[t.active]["preds"].pop(t.fi, None)
        return t

    def set_gt(self, s, gt_zip, ids_text="", show=True):
        """GT preview for the frame viewer (yellow outline) + match report; Run re-reads the GT per class."""
        t = self.st(s)
        t.show_gt = bool(show)
        t.gt_view, t.gt_note = [], ""
        if not t.frames:
            return t
        names = [n for n, _ in t.frames]
        vid = t.fps is not None and not t.gt_dir
        if gt_zip:
            id_map = parse_id_map(ids_text) if (ids_text or "").strip() else None
            groups = VT.zip_mask_groups(gt_zip)
            if id_map:
                flat = {}
                for g in groups.values():
                    flat.update(g)
                items = [(c, {k: (v, ids) for k, v in flat.items()}) for c, ids in id_map.items()]
            else:
                items = [(f or "GT", {k: (v, None) for k, v in g.items()}) for f, g in groups.items()]
        elif t.gt_dir:
            items = [("GT", {k: (v, None) for k, v in VT.read_gt(gt_dir=t.gt_dir).items()})]
        else:
            items = []
        for lab, ent in items:
            plan, method = VT.match_plan(names, ent.keys(), vid)
            t.gt_view.append((lab, ent, plan))
            t.gt_note += ("; " if t.gt_note else "") + VT.gt_report(plan, method, len(names), f"GT {lab}" if len(items) > 1 else "GT")
        return t

    # ------------------------------------------------------------------ views
    def view(self, s):
        """Current frame with every class's text + clicks mask on it (if annotated here) and the clicks."""
        t = self.st(s)
        if not t.frames:
            return None
        name, fr = t.frames[t.fi]
        a = fr.astype(np.float32).copy()
        for cls, c in t.classes.items():
            p = c["preds"].get(t.fi)
            if p is not None:
                m = _shown_mask(p)
                a[m] = 0.5 * a[m] + 0.5 * np.array(c["color"], np.float32)
                a[VT._outline(m)] = c["color"]
        if t.show_gt:
            for lab, ent, plan in t.gt_view:
                if name in plan:
                    g, _ = VT.read_mask(ent[plan[name]][0], fr.shape, ent[plan[name]][1])
                    a[VT._outline(g)] = (250, 210, 30)
        im = Image.fromarray(a.astype(np.uint8))
        d = ImageDraw.Draw(im)
        for cls, c in t.classes.items():
            for x, y, l in c["clicks"].get(t.fi, []):
                draw_click(d, x, y, bool(l), t.click_size, im.size)
        d.rectangle([0, 0, im.size[0], 20], fill=(0, 0, 0))
        d.text((4, 4), f"frame {t.fi + 1}/{len(t.frames)} [{name}]" + (f"  - clicking: {t.active}" if t.active else ""),
               fill=(255, 255, 255))
        return np.asarray(im)

    def status(self, s):
        t = self.st(s)
        if not t.frames:
            return "Load a video first."
        src = getattr(t, "load_src", None)
        lines = [f"**{len(t.frames)} frames** loaded{' from ' + src if src else ''} (every n-th frame: n = {t.every}); "
                 f"showing frame {t.fi + 1} [{t.frames[t.fi][0]}]."]
        if t.gt_note:
            lines.append(t.gt_note + (" - yellow outline" if t.show_gt else " - hidden"))
        if not t.classes:
            lines.append("No class yet: type a class name in 'Class name', then click on the object in the frame.")
        for cls, c in t.classes.items():
            col = "#%02x%02x%02x" % tuple(c["color"])
            fr = []
            for fi in sorted(c["clicks"]):
                pts = c["clicks"][fi]
                p = c["preds"].get(fi)
                desc = ("" if p is None else (f", {len(p.scores)} inst, max {float(p.scores.max()):.2f}" if not p.empty
                                               else f", top-1 fallback {p.top1_score:.2f}"))
                fr.append(f"{fi + 1} [{t.frames[fi][0]}] ({sum(l for *_, l in pts)}+ / {sum(1 - l for *_, l in pts)}-{desc})")
            act = " **(active)**" if cls == t.active else ""
            lines.append(f"- <span style='color:{col}'>&#9632;</span> **{cls}**{act}: "
                         + ("annotated frames " + "; ".join(fr) if fr else "no clicks yet"))
        return "\n".join(lines)

    def result_frame(self, s, k):
        """(side-by-side panel, caption) of result frame k (0-based) of the last run, or (None, message)."""
        t = self.st(s)
        if not t.result:
            return None, "Run first."
        k = int(min(max(0, int(k)), len(t.result["panels"]) - 1))
        r = t.result["rows"][k]
        dice = "; ".join(f"{key.split(' |')[0]} {key.split('| ')[1].split()[0]} {v:.3f}" for key, v in r.items()
                         if key.endswith("Dice") and v is not None)
        return t.result["panels"][k], f"frame {k + 1}/{len(t.result['panels'])} [{r['name']}]" + (f" - Dice {dice}" if dice else "")

    # ------------------------------------------------------------------ run
    def resolve_site(self, s, choice, upload):
        if choice in (None, NONE_SITE):
            return DEFAULT_SITE, None, "none (default site, per-class magnitude-matching alpha)"
        pack, name = self.vr.resolve_pack(s, choice, upload)
        if pack.site is None:
            raise ValueError(f"The pack {name} does not steer (no site); pick another one or 'none'.")
        return pack.site, float(pack.alpha), f"{name} (site {pack.site}, alpha {pack.alpha:.3f})"

    def run(self, s, steer_choice=NONE_SITE, upload=None, gt_zip=None, resolve_overlaps=False, fps=None, progress=None,
            out_dir=None, gt_ids=""):
        t = self.st(s)
        if not t.frames:
            raise ValueError("Load a video first.")
        annotated = {c: v for c, v in t.classes.items() if v["clicks"]}
        if not annotated:
            raise ValueError("Click on the object of at least one class first.")
        site, alpha, src = self.resolve_site(s, steer_choice, upload)
        sam = self.app.sam
        import time
        t0 = time.time()
        with self.app.lock:
            cvs = [mean_case_vector(sam, {fi: (t.frames[fi][1], [(x, y) for x, y, _ in pts], [l for *_, l in pts])
                                          for fi, pts in sorted(c["clicks"].items())}, cls, site)
                   for cls, c in annotated.items()]
        pack = tta_pack(cvs, alpha, info={"source": src})
        t_vec = time.time() - t0
        classes = list(annotated)
        id_map = parse_id_map(gt_ids, classes) if (gt_ids or "").strip() else None
        gts = read_gt_classes(gt_zip, classes, t.gt_dir, id_map)
        names = [n for n, _ in t.frames]
        plans = {c: VT.match_plan(names, gts[c].keys(), t.fps is not None and not t.gt_dir) for c in gts}
        out_dir = out_dir or tempfile.mkdtemp(prefix="cmas_video_tta_")
        os.makedirs(out_dir, exist_ok=True)
        rows, panels, masks_store = [], [], []
        t1 = time.time()
        with self.app.lock:
            steerer = Steerer(sam, pack)
            try:
                for k, (name, fr) in enumerate(t.frames):
                    if progress:
                        progress(k / len(t.frames), f"frame {k + 1}/{len(t.frames)}")
                    st = sam.encode(fr)
                    arm_m, arm_s = {"text": {}, "tta": {}}, {"text": {}, "tta": {}}
                    for cls in classes:
                        pt = predict(sam, st, cls)
                        kept = annotated[cls]["preds"].get(k)
                        if kept is not None:            # the user clicked here: keep the text + clicks output
                            pc, mc = kept, _shown_mask(kept)
                            sc = _score_map(kept, fallback=True)
                        else:
                            pc = predict(sam, st, cls, steerer)
                            mc, sc = pc.mask.cpu().numpy(), _score_map(pc)
                        arm_m["text"][cls], arm_s["text"][cls] = pt.mask.cpu().numpy(), _score_map(pt)
                        arm_m["tta"][cls], arm_s["tta"][cls] = mc, sc
                    if resolve_overlaps:
                        arm_m = {a: resolve(arm_m[a], arm_s[a]) for a in arm_m}
                    r = {"frame": k, "name": name}
                    gtd = {c: VT.read_mask(gts[c][plans[c][0][name]][0], fr.shape, gts[c][plans[c][0][name]][1])
                           for c in classes if c in gts and name in plans[c][0]}
                    for cls in classes:
                        gt, void = gtd.get(cls, (None, None))
                        for a in ("text", "tta"):
                            m = arm_m[a][cls]
                            r[f"{cls} | {a} area %"] = round(100 * float(m.mean()), 3)
                            r[f"{cls} | {a} Dice"] = None if gt is None else round(dice_void(m, gt, void), 4)
                        r[f"{cls} | annotated"] = k in annotated[cls]["preds"]
                    rows.append(r)
                    gtd = {c: g for c, (g, _) in gtd.items()}
                    panels.append(VT.side_by_side(
                        self._panel(fr, arm_m["text"], t, gtd, f"text-only [{name}]"),
                        self._panel(fr, arm_m["tta"], t, gtd, f"text + TTA [{name}]"
                                    + ("  (annotated: " + ", ".join(c for c in classes if k in annotated[c]["preds"]) + ")"
                                       if any(k in annotated[c]["preds"] for c in classes) else ""))))
                    masks_store.append((name, arm_m))
            finally:
                steerer.remove()
        t_seg = time.time() - t1
        if progress:
            progress(1.0, "writing video")
        out_fps = float(fps) if fps else (t.fps / t.every if t.fps else 6.0)
        vpath = VT.write_video(panels, os.path.join(out_dir, "text_vs_tta.mp4"), out_fps)
        info = {"site": site, "alpha_rule": "pack alpha" if alpha is not None else "per-class rms(a)/rms(v)",
                "alphas": pack.info["alphas"], "source": src, "classes": classes,
                "annotated_frames": {c: [t.frames[fi][0] for fi in sorted(annotated[c]["clicks"])] for c in classes},
                "clicks": {c: {t.frames[fi][0]: pts for fi, pts in annotated[c]["clicks"].items()} for c in classes},
                "overlaps": "resolved by score" if resolve_overlaps else "kept (classes independent)", "gt_ids": id_map,
                "frames": len(t.frames), "every_nth_frame": t.every,
                "gt": {c: VT.gt_report(plans[c][0], plans[c][1], len(t.frames)) for c in plans},
                "gt_given": bool(gt_zip or t.gt_dir),
                "seconds_vectors": round(t_vec, 2), "seconds_segmentation": round(t_seg, 1)}
        zpath = os.path.join(out_dir, "masks.zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for name, arm_m in masks_store:
                for a, lab in (("text", "text_only"), ("tta", "text_tta")):
                    for cls, m in arm_m[a].items():
                        b = io.BytesIO()
                        Image.fromarray(m.astype(np.uint8) * 255).save(b, format="PNG")
                        z.writestr(f"{lab}/{cls.replace('/', '_')}/{name}.png", b.getvalue())
            sio = io.StringIO()
            w = csv.DictWriter(sio, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
            z.writestr("per_frame.csv", sio.getvalue())
            z.writestr("info.json", json.dumps(info, indent=1))
        summary = self._summary(rows, classes, info, t)
        t.result = {"panels": panels, "names": [n for n, _ in t.frames], "rows": rows}
        t.result_classes = list(classes)
        return {"video": vpath, "zip": zpath, "rows": rows, "summary": summary, "plot": self._plot(rows, classes),
                "info": info, "dice": self._dice(rows, classes)}

    def _panel(self, fr, masks, t, gts, title):
        a = fr.astype(np.float32).copy()
        for cls, m in masks.items():
            if m.any():
                col = np.array(t.classes[cls]["color"], np.float32)
                a[m] = 0.55 * a[m] + 0.45 * col              # overlaps get both tints (outlines below, at panel size)
        lines = [(m, tuple(t.classes[cls]["color"])) for cls, m in masks.items()]
        if t.show_gt:
            lines += [(g, (250, 210, 30)) for g in gts.values() if g is not None]
        p = VT.panel(a.astype(np.uint8), None, (0, 0, 0), title, outlines=lines)
        im = Image.fromarray(p)
        d = ImageDraw.Draw(im)
        x, y = 4, im.size[1] - 18
        for cls in masks:                                       # legend
            d.rectangle([x, y, x + 12, y + 12], fill=tuple(t.classes[cls]["color"]))
            d.text((x + 16, y), cls, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            x += 24 + 7 * len(cls)
        return np.asarray(im)

    @staticmethod
    def _dice(rows, classes):
        out = {}
        for cls in classes:
            for a in ("text", "tta"):
                v = [r[f"{cls} | {a} Dice"] for r in rows if r[f"{cls} | {a} Dice"] is not None]
                out[(cls, a)] = (float(np.mean(v)) if v else None, len(v))
        return out

    def _summary(self, rows, classes, info, t):
        n = len(rows)
        import time
        lines = [f"### Results for {', '.join(classes)} (run at {time.strftime('%H:%M:%S')})",
                 f"**{n} frames**, site `{info['site']}` ({info['source']}); alpha "
                 + ", ".join(f"{c}: {a:.3f}" for c, a in info["alphas"].items() if a is not None)
                 + f"; overlaps {info['overlaps']}. Case vectors {info['seconds_vectors']} s, segmentation "
                 f"{info['seconds_segmentation']} s ({info['seconds_segmentation'] / max(1, n):.2f} s / frame)."]
        dice = self._dice(rows, classes)
        if info.get("gt"):
            lines.append("- " + "; ".join(f"{c}: {r}" for c, r in info["gt"].items()))
        elif info.get("gt_given"):
            lines.append("- GT given but not assigned to a class: with several classes use folders <class>/<frame>.png or an id "
                         "mapping (e.g. 'snake=1').")
        for cls in classes:
            emp = {a: sum(r[f"{cls} | {a} area %"] == 0 for r in rows) for a in ("text", "tta")}
            s = (f"- **{cls}** (annotated {', '.join(info['annotated_frames'][cls])}): empty frames text-only "
                 f"{emp['text']}/{n}, text + TTA {emp['tta']}/{n}")
            dt, dc = dice[(cls, "text")], dice[(cls, "tta")]
            if dt[0] is not None:
                s += f"; **Dice** ({dt[1]} frames with GT) text-only **{dt[0]:.3f}** -> text + TTA **{dc[0]:.3f}**"
            lines.append(s)
        return "\n".join(lines)

    @staticmethod
    def _plot(rows, classes):
        import pandas as pd
        return pd.DataFrame([{"frame": r["frame"], "area %": r[f"{c} | {a} area %"],
                              "series": f"{c} | {'text-only' if a == 'text' else 'text + TTA'}"}
                             for r in rows for c in classes for a in ("text", "tta")])


# ---------------------------------------------------------------------------------------------------- UI
STEPS = (("◀◀ -5", -5), ("◀", -1), ("▶", 1), ("+5 ▶▶", 5))
# runs in the browser on the slider's current value (clamped to the range shown), so quick repeated clicks all count; the
# slider's .change handler (trigger_mode always_last = debounced) then renders the frame once (as in demo/medical_app.py)
STEP_JS = ("(v) => {{ const r = document.querySelector('#{eid} input[type=range]'); "
           "const mx = r ? Number(r.max) : 1e9; const mn = r ? Number(r.min) : 1; "
           "const x = Number(v); const cur = isFinite(x) ? x : (r ? Number(r.value) : mn); "
           "return Math.min(Math.max(mn, cur + ({d})), mx); }}")
_FRAME_SLIDER = None


def frame_slider(gr, **kw):
    """1-based frame slider that never rejects a value (gr.Slider raises 'Value N is greater than maximum value M' when a
    browser event carries a frame number before the server has seen the new maximum, e.g. right after a load); every
    handler clamps the index to the loaded frames itself."""
    global _FRAME_SLIDER
    if _FRAME_SLIDER is None:
        class FrameSlider(gr.Slider):
            is_template = True                                     # rendered by the frontend's 'slider'

            def preprocess(self, payload):
                if payload is None:
                    return None
                try:
                    x = float(payload)
                except (TypeError, ValueError):
                    return 1
                return int(round(max(1.0, x)))
        _FRAME_SLIDER = FrameSlider
    args = dict(minimum=1, maximum=2, value=1, step=1)
    args.update(kw)
    return _FRAME_SLIDER(**args)


def steppers(gr, sl, elem_id):
    with gr.Row():
        for lab, d in STEPS:
            gr.Button(lab, size="sm", min_width=60).click(None, [sl], [sl], js=STEP_JS.format(eid=elem_id, d=d),
                                                          api_name=False, queue=False)


def _debug(*a):
    if os.environ.get("CMAS_DEMO_DEBUG"):
        import time
        print(f"[video_tta {time.strftime('%H:%M:%S')}.{int(time.time() * 1000) % 1000:03d}]", *a, flush=True)


def add_ui(app, sess, video_runner):
    """The TTA sub-tab (called inside the Video tab)."""
    import gradio as gr
    R = TTARunner(app, video_runner)
    gr.Markdown("**Test-time adaptation from clicks** (no supports, no training). **1.** Upload a video, a zip of frames or frame "
                "images (they load automatically; *Reload* after changing every-n-th / max frames). **2.** Pick a frame "
                "(slider, typed number, steppers, first / middle / last). **3.** Type a class name and **click on the object** "
                "(green dot = positive, red = negative; each click runs SAM3 text + clicks and shows the mask, top-1 fallback "
                "if nothing passes 0.5). A new name in the box starts a new class (own colour) at its first click; typing an "
                "existing name selects it. Annotate more frames / classes if you like. **4. Run**: per class, the case vector "
                "v = act(text + clicks) - act(text) at the steering site, averaged over its annotated frames, is added "
                "(alpha * v) to text-only SAM3 on every loaded frame (image model, no tracking); annotated frames keep their "
                "text + clicks output. Site / alpha: a CMAS pack's (shipped, built in tabs 2-3, or uploaded), or 'none' = "
                f"`{DEFAULT_SITE}` with alpha = rms(a)/rms(v) per class. Overlapping classes: both tints, or resolved by score.")
    with gr.Row():
        vid = gr.File(label="Video file or zip of frames", file_types=list(VT.VIDEO_EXT) + [".zip"])
        frames = gr.File(label="... or frame images", file_count="multiple", file_types=["image"])
        with gr.Column():
            ex = None
            if video_runner.example_videos:
                ex = gr.Dropdown(["(none)"] + list(video_runner.example_videos), value="(none)",
                                 label="... or a local example video (overrides the inputs)")
            every = gr.Slider(1, 30, value=1, step=1, label="every n-th frame")
            maxf = gr.Slider(1, 600, value=120, step=1, label="max frames")
            load = gr.Button("Reload frames", variant="secondary")
    with gr.Row():
        with gr.Column(scale=3):
            # buttons=[]: no toolbar over the frame; handlers that re-render it use show_progress="hidden" so no loading
            # overlay replaces the image while the user clicks (a click on the overlay would be lost)
            view = gr.Image(label="Click on the object", type="numpy", interactive=False, height=480, buttons=[])
            fslider = frame_slider(gr, label="frame (drag, type a number + Enter, or step)", elem_id="tta_frame")
            steppers(gr, fslider, "tta_frame")
            with gr.Row():
                b_first, b_mid, b_last = gr.Button("first", size="sm"), gr.Button("middle", size="sm"), gr.Button("last", size="sm")
        with gr.Column(scale=2):
            cname = gr.Textbox(label="Class name (text prompt) - clicks go to this class", value="", placeholder="e.g. bicycle")
            with gr.Row():
                b_add = gr.Button("Add / select class", variant="secondary")
                b_rm = gr.Button("Remove class")
            with gr.Row():
                ctype = gr.Radio(["positive", "negative"], value="positive", label="Click type")
                csize = gr.Slider(1, 20, value=CLICK_SIZE, step=1, label="Click size",
                                  info="marker radius, px per 1000 px of the frame")
            with gr.Row():
                b_undo = gr.Button("Undo click")
                b_clear = gr.Button("Clear this frame")
            status = gr.Markdown("Upload a video to start.")
    with gr.Row(visible=False):
        cx, cy = gr.Number(label="x"), gr.Number(label="y")
        b_xy = gr.Button("tta add click")
        fnum = gr.Number(label="frame index")
        b_goto = gr.Button("tta goto")
    with gr.Row():
        steer = gr.Dropdown(R.steer_choices(), value=NONE_SITE, label="Site / alpha")
        pup = gr.File(label="Upload a pack (.pt)", file_types=[".pt"])
        with gr.Column():
            gtz = gr.File(label="GT masks (optional zip: <class>/<frame>.png; flat PNGs with one class; or label maps)",
                          file_types=[".zip"])
            gtid = gr.Textbox(label="GT label maps (e.g. DAVIS instance PNGs): ids per class, e.g. 'person=2; bicycle=1' "
                                    "(255 = void, ignored); empty = binary masks", value="")
    with gr.Row():
        show_gt = gr.Checkbox(label="show GT outline (yellow) on the frame and the results", value=True)
        resolve_cb = gr.Checkbox(label="resolve overlaps between classes by score", value=False)
        fps = gr.Number(value=0, label="output fps (0 = source fps / n, or 6 for frame sets)")
        b_run = gr.Button("Run text-only vs text + TTA on all loaded frames", variant="primary")
    info = gr.Markdown()
    out_vid = gr.Video(label="text-only (left) | text + TTA (right), class colours as in the legend", interactive=False)
    rview = gr.Image(label="result frame by frame: text-only | text + TTA", type="numpy", interactive=False)
    rslider = frame_slider(gr, label="result frame (drag, type a number + Enter, or step)", elem_id="tta_result_frame")
    steppers(gr, rslider, "tta_result_frame")
    rcap = gr.Markdown()
    plot = gr.LinePlot(x="frame", y="area %", color="series", title="predicted area per class (% of the frame)", height=300)
    out_zip = gr.File(label="masks (zip: text_only/<class>/, text_tta/<class>/, per_frame.csv, info.json)")
    table = gr.Dataframe(interactive=False, wrap=True)

    path = lambda x: None if x is None else (x if isinstance(x, str) else x.name)

    def refresh(s, msg=""):
        """(session, frame view, status) - handlers that do not move the frame."""
        if msg:
            gr.Warning(msg)
        return s, R.view(s), (f"**{msg}**\n\n" if msg else "") + R.status(s)

    def refresh_nav(s, msg=""):
        """+ the frame slider (load / first / middle / last / goto). The slider's own .change handler must NOT output the
        slider: that feeds back (every programmatic slider update fires .change again) and keeps the single-worker queue
        busy, so clicks waited behind an endless stream of re-renders."""
        t = R.st(s)
        a = refresh(s, msg)
        return a[0], a[1], gr.update(maximum=max(2, len(t.frames)), value=t.fi + 1), a[2]

    outs = [sess, view, status]
    outs_nav = [sess, view, fslider, status]

    def on_load(s, v, fr, n, m, e, progress=gr.Progress()):
        e = None if e in (None, "(none)") else e
        if not (v or fr or e):
            return (*refresh_nav(s, "Upload a video, a zip of frames or frame images first (or pick an example video)."),
                    gr.update())
        src = e or (os.path.basename(path(v)) if v else f"{len(fr)} frame images")
        progress(0, desc=f"decoding {src} ...")
        try:
            R.load(s, path(v), [path(x) for x in (fr or [])], n, m, e)
        except ValueError as err:
            return (*refresh_nav(s, str(err)), gr.update())
        except Exception as err:                          # unreadable video etc.: tell the user which file
            return (*refresh_nav(s, f"could not read {src}: {err}"), gr.update())
        R.st(s).load_src = src
        progress(1, desc=f"{src}: {len(R.st(s).frames)} frames")
        t = R.st(s)
        return (*refresh_nav(s), gr.update(value=t.example_prompt) if t.example_prompt else gr.update())

    def wrap(fn, nav_out=False):
        r = refresh_nav if nav_out else refresh

        def f(s, *a):
            _debug("handler", getattr(fn, "__name__", fn), a[:3])
            try:
                fn(s, *a)
                return r(s)
            except ValueError as err:
                return r(s, str(err))
        return f

    def nav(where):
        def f(s):
            t = R.st(s)
            n = len(t.frames)
            if not n:
                return refresh_nav(s, "No frames loaded yet: upload a video first.")
            R.set_frame(s, {"first": 0, "middle": n // 2, "last": n - 1}[where])
            return refresh_nav(s)
        return f

    def on_select(s, lab, name, evt: gr.SelectData):
        _debug("select", evt.index, lab, repr(name))
        try:
            R.click(s, evt.index[0], evt.index[1], lab, name)
            return refresh(s)
        except ValueError as err:
            return refresh(s, str(err))

    def on_run(s, c, up, g, gi, rs, f, progress=gr.Progress()):
        try:
            r = R.run(s, c, path(up), path(g), rs, f or None, progress=lambda k, d: progress(k, desc=d), gt_ids=gi)
        except ValueError as err:
            gr.Warning(str(err))
            return s, None, None, None, None, f"**{err}**", None, gr.update(), ""
        hdr = list(r["rows"][0])
        k = len(r["rows"]) // 2
        im, cap = R.result_frame(s, k)
        # a NEW plot (title + colour map) built from exactly this run's classes, so the chart never keeps old series
        t = R.st(s)
        cmap = {}
        for c in r["info"]["classes"]:
            col = np.array(t.classes[c]["color"], float) if c in t.classes else np.array((128, 128, 128), float)
            cmap[f"{c} | text + TTA"] = "#%02x%02x%02x" % tuple(int(x) for x in col)
            cmap[f"{c} | text-only"] = "#%02x%02x%02x" % tuple(int(x) for x in 0.45 * col + 0.55 * 200)
        plot_new = gr.LinePlot(value=r["plot"], x="frame", y="area %", color="series", color_map=cmap, height=300,
                               title=f"predicted area per class (% of the frame): {', '.join(r['info']['classes'])}")
        return (s, r["video"], plot_new, r["zip"], gr.update(value=[[x[h] for h in hdr] for x in r["rows"]], headers=hdr),
                r["summary"], im, gr.update(maximum=max(2, len(r["rows"])), value=k + 1), cap)

    def on_rframe(s, k):
        im, cap = R.result_frame(s, (k or 1) - 1)
        return im, cap

    ex_in = ex if ex is not None else gr.State(None)
    load_in = [sess, vid, frames, every, maxf, ex_in]
    H = dict(show_progress="hidden")

    def on_gt(s, g, gi, sg):
        t = R.st(s)
        key = (path(g), (gi or "").strip(), bool(sg), len(t.frames), id(t.frames))
        if getattr(t, "_gt_key", None) == key:            # nothing changed (e.g. a blur): no re-render (it could swallow
            return s, gr.update(), gr.update()            # a click on the frame, as in the medical demo)
        t._gt_key = key
        try:
            R.set_gt(s, path(g), gi, sg)
            return refresh(s)
        except (ValueError, OSError) as err:
            return refresh(s, f"GT masks: {err}")

    gt_in = [sess, gtz, gtid, show_gt]
    busy = [load, b_run]                                   # disabled while the frames are decoded
    lock = lambda: [gr.update(interactive=False)] * len(busy)
    unlock = lambda: [gr.update(interactive=True)] * len(busy)
    P = dict(show_progress_on=[status])                    # progress on the status text, never over the click canvas

    def chain(ev, api=False):
        ev(lock, None, busy, queue=False, api_name=False, show_progress="hidden").then(
            on_load, load_in, outs_nav + [cname], api_name=api, **P).then(
            unlock, None, busy, queue=False, api_name=False, show_progress="hidden").then(
            on_gt, gt_in, outs, api_name=False, **H)

    chain(load.click, "tta_load")
    chain(vid.upload)                                      # auto-load: no separate button press needed
    chain(frames.upload)
    if ex is not None:
        chain(ex.change)
    gtz.change(on_gt, gt_in, outs, api_name="tta_gt", **H)
    gtid.blur(on_gt, gt_in, outs, api_name=False, **H)
    gtid.submit(on_gt, gt_in, outs, api_name=False, **H)
    show_gt.change(on_gt, gt_in, outs, api_name=False, **H)
    # drag end, typed number + Enter, steppers and programmatic updates; always_last = debounced
    fslider.change(wrap(lambda s, k: R.set_frame(s, int(k or 1) - 1)), [sess, fslider], outs, api_name=False,
                   trigger_mode="always_last", show_progress="hidden")
    b_goto.click(wrap(lambda s, k: R.set_frame(s, int(k)), True), [sess, fnum], outs_nav, api_name="tta_goto")
    b_first.click(nav("first"), [sess], outs_nav, api_name="tta_first", show_progress="hidden")
    b_mid.click(nav("middle"), [sess], outs_nav, api_name="tta_middle", show_progress="hidden")
    b_last.click(nav("last"), [sess], outs_nav, api_name="tta_last", show_progress="hidden")
    b_add.click(wrap(lambda s, n: R.add_class(s, n)), [sess, cname], outs, api_name="tta_add_class", **H)
    res_outs = [out_vid, plot, out_zip, table, info, rview, rcap]

    def on_remove(s, n):
        """Remove a class; results of an earlier run that included it are cleared (they no longer match the classes)."""
        name = " ".join((n or "").split())
        t = R.st(s)
        old = list(t.result_classes) if getattr(t, "result_classes", None) else []
        a = wrap(lambda s_: R.remove_class(s_, name))(s)
        if old and name in old:
            t.result, t.result_classes = None, None
            msg = (f"**Class '{name}' removed: the previous results (classes {', '.join(old)}) were cleared - press Run "
                   "again.**")
            return (*a, None, gr.LinePlot(value=None, x="frame", y="area %", color="series", height=300,
                                          title="predicted area per class (% of the frame)"),
                    None, gr.update(value=None), msg, None, "")
        return (*a, *[gr.update()] * len(res_outs))

    b_rm.click(on_remove, [sess, cname], outs + res_outs, api_name="tta_remove_class", **H)
    view.select(on_select, [sess, ctype, cname], outs, api_name=False, **H)

    def on_size(s, v):                                     # redraw only (no SAM3 run)
        R.st(s).click_size = float(v)
        return s, R.view(s)

    csize.change(on_size, [sess, csize], [sess, view], api_name=False, trigger_mode="always_last", **H)
    b_xy.click(wrap(lambda s, x, y, l, n: R.click(s, x, y, l, n)), [sess, cx, cy, ctype, cname], outs, api_name="tta_click", **H)
    b_undo.click(wrap(lambda s: R.undo(s)), [sess], outs, api_name="tta_undo", **H)
    b_clear.click(wrap(lambda s: R.clear_frame(s)), [sess], outs, api_name="tta_clear_frame", **H)
    b_run.click(on_run, [sess, steer, pup, gtz, gtid, resolve_cb, fps],
                [sess, out_vid, plot, out_zip, table, info, rview, rslider, rcap], api_name="tta_run")
    rslider.change(on_rframe, [sess, rslider], [rview, rcap], api_name=False, trigger_mode="always_last",
                   show_progress="hidden")
    return R
