""""Video (frame by frame)" tab of the CMAS demo: SAM3's IMAGE model on every (n-th) frame of a video, text-only vs
text + CMAS, as in the paper's MoCA-Mask experiment. No tracking and no memory between frames: every frame is an
independent image.

Inputs: a video file (mp4 / avi / mov / mkv / webm / gif), a zip of frame images, or several frame images (e.g. all files
of a folder); optional ground-truth masks (zip of PNGs, matched to the frames by file name or frame number) for Dice.
Outputs: one video with two panels [text-only | text + CMAS] (tinted masks, GT outline in yellow), per-frame plots
(predicted area, best instance score, Dice), a per-frame table and a zip with the binary masks of both arms.

Pure-Python logic (``VideoRunner``) is separate from the Gradio wiring (``add_tab``) so it can be driven from scripts.
The sub-tabs "Build a pack from support videos" and "Test-time adaptation (clicks on frames)" are in ``video_build.py`` /
``video_tta.py``.
"""
import csv
import io
import json
import os
import re
import tempfile
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from cmas import SteeringPack, Steerer, predict

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".gif")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
SESSION_PACK = "pack built in this session (Video 'Build a pack' sub-tab, or tabs 2-3)"
UPLOADED_PACK = "uploaded pack (.pt below)"
MAX_INPUT_SIDE = 1280      # frames are downscaled to this longer side before SAM3 (SAM3 itself works at 1008 px)
PANEL_HEIGHT = 360         # height of each panel in the output video
MAX_ZIP_MEMBERS = 5000
BLUE, GREEN, YELLOW = (40, 120, 230), (40, 200, 70), (250, 210, 30)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACK_DIR = os.path.join(HERE, "assets", "packs")


# ------------------------------------------------------------------------------------------------ inputs
def _natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _frame_number(stem):
    m = re.findall(r"\d+", stem)
    return int(m[-1]) if m else None


def _fit(a, max_side=MAX_INPUT_SIDE):
    im = Image.fromarray(np.asarray(a)).convert("RGB")
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BILINEAR)
    return np.asarray(im)


def read_video(path, every=1, max_frames=150):
    """[(name, frame uint8 HxWx3)], fps of the source (None if unknown). Frame names are the 0-based frame numbers."""
    import imageio.v2 as iio
    every = max(1, int(every))
    reader = iio.get_reader(path) if path.lower().endswith(".gif") else iio.get_reader(path, format="FFMPEG")
    meta = reader.get_meta_data()
    fps = meta.get("fps") or (1000.0 / meta["duration"] if meta.get("duration") else None)
    out = []
    try:
        for i, fr in enumerate(reader):
            if i % every:
                continue
            fr = np.asarray(fr)
            if fr.ndim == 2:
                fr = np.stack([fr] * 3, -1)
            out.append((f"{i:05d}", _fit(fr[..., :3])))
            if len(out) >= max_frames:
                break
    finally:
        reader.close()
    return out, fps


def _zip_images(path):
    """{stem: bytes} of the image members of a zip (no extraction to disk; directories and __MACOSX skipped)."""
    out = {}
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n
                 and os.path.splitext(n)[1].lower() in IMG_EXT and not os.path.basename(n).startswith(".")]
        if len(names) > MAX_ZIP_MEMBERS:
            raise ValueError(f"zip has {len(names)} images (max {MAX_ZIP_MEMBERS})")
        for n in sorted(names, key=_natural_key):
            out[os.path.splitext(os.path.basename(n))[0]] = z.read(n)
    return out


def read_frames(video=None, frame_files=None, frames_dir=None, every=1, max_frames=150):
    """Frames from a video file, a zip of images, a list of image files or a folder -> ([(name, frame)], fps or None)."""
    every = max(1, int(every))
    if video and os.path.splitext(video)[1].lower() == ".zip":
        items = list(_zip_images(video).items())[::every][:max_frames]
        return [(n, _fit(Image.open(io.BytesIO(b)).convert("RGB"))) for n, b in items], None
    if video:
        if os.path.splitext(video)[1].lower() not in VIDEO_EXT:
            raise ValueError(f"unsupported file {os.path.basename(video)} (video: {', '.join(VIDEO_EXT)}; or a .zip of frames)")
        return read_video(video, every, max_frames)
    files = list(frame_files or [])
    if frames_dir:
        files = [os.path.join(frames_dir, f) for f in os.listdir(frames_dir)]
    files = sorted([f for f in files if os.path.splitext(f)[1].lower() in IMG_EXT], key=lambda f: _natural_key(os.path.basename(f)))
    files = files[::every][:max_frames]
    return [(os.path.splitext(os.path.basename(f))[0], _fit(Image.open(f).convert("RGB"))) for f in files], None


def read_gt(gt_zip=None, gt_dir=None):
    """{stem: mask bytes or path} of ground-truth masks."""
    if gt_zip:
        return _zip_images(gt_zip)
    if gt_dir:
        return {os.path.splitext(f)[0]: os.path.join(gt_dir, f) for f in os.listdir(gt_dir)
                if os.path.splitext(f)[1].lower() in IMG_EXT}
    return {}


def decode_mask(a, ids=None):
    """GT array -> (foreground bool, void bool or None).
    * Binary masks (values within {0, 1} or {0, 255}, or exactly one non-zero value): foreground = non-zero, no void;
      with ids given, the foreground belongs to the class whose ids contain that value or 1 (e.g. 'animal=1' on 0 / 255
      PNGs), other classes get an empty mask.
    * Label maps (several non-zero labels, e.g. DAVIS instance PNGs: 0 background, 1..K objects, 255 void): foreground =
      the given ids (all labels except 255 if ids is None); 255 = void only here."""
    a = np.asarray(a)
    if a.ndim == 3:
        a = a[..., 0]
    vals = np.unique(a)
    nz = vals[vals != 0]
    if len(nz) <= 1:
        if ids is not None and len(nz) and int(nz[0]) not in ids and 1 not in ids:
            return np.zeros(a.shape, bool), None        # binary file, but the mapping names other labels
        return a != 0, None
    void = a == 255 if 255 in nz else None
    if ids is None:
        fg = (a != 0) & (a != 255)
    else:
        fg = np.isin(a, list(ids))
    return fg, (void if void is not None and void.any() else None)


def read_mask(src, shape, ids=None):
    """bytes / path of a GT PNG -> (foreground, void) at frame size (nearest resize). Palette PNGs keep their indices."""
    im = Image.open(io.BytesIO(src) if isinstance(src, bytes) else src)
    if im.mode not in ("P", "L", "1", "I", "I;16"):
        im = im.convert("L")
    if im.size != (shape[1], shape[0]):
        im = im.resize((shape[1], shape[0]), Image.NEAREST)
    return decode_mask(np.asarray(im), ids)


def match_plan(frame_names, gt_keys, from_video=False):
    """Frame name -> GT key, and how they were matched. Keys are file stems (folders inside a zip are ignored).
    1. same stem for every frame; 2. same stem, else the same frame number (e.g. 'frame_12' <-> '00012');
    3. frames decoded from a video (names = 0-based frame index): the k-th GT file (natural order) <-> video frame k,
       used when it matches more frames than 2. (e.g. MoCA-Mask videos that contain only the annotated frames, whose GT
       files are named 00000, 00005, ...)."""
    keys = list(gt_keys)
    if not keys:
        return {}, "no GT"
    ks = set(keys)
    if all(n in ks for n in frame_names):
        return {n: n for n in frame_names}, "by file name"
    bynum = {}
    for k in keys:
        bynum.setdefault(_frame_number(k), k)
    plan = {}
    for n in frame_names:
        if n in ks:
            plan[n] = n
        elif _frame_number(n) in bynum:
            plan[n] = bynum[_frame_number(n)]
    method = "by file name / frame number"
    if from_video:
        srt = sorted(keys, key=_natural_key)
        order = {n: srt[int(n)] for n in frame_names if n.isdigit() and int(n) < len(srt)}
        if len(order) > len(plan):
            plan, method = order, f"by order (video frame k = k-th of the {len(srt)} GT files)"
    return plan, method


def zip_mask_groups(path):
    """{folder: {stem: bytes}} of the PNG / image members of a mask zip, grouped by their parent folder ('' = top level)."""
    out = {}
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n
                 and os.path.splitext(n)[1].lower() in IMG_EXT and not os.path.basename(n).startswith(".")]
        if len(names) > MAX_ZIP_MEMBERS:
            raise ValueError(f"mask zip has {len(names)} images (max {MAX_ZIP_MEMBERS})")
        for n in names:
            parts = n.split("/")
            out.setdefault(parts[-2] if len(parts) > 1 else "", {})[os.path.splitext(parts[-1])[0]] = z.read(n)
    return out


def gt_report(plan, method, n_frames, label="GT"):
    return f"{label}: {len(plan)}/{n_frames} frames matched ({method})"


def match_gt(gts, name, shape):
    """GT mask (bool, frame size) for a frame name: same stem, else the same frame number; None if there is none."""
    src = gts.get(name)
    if src is None:
        n = _frame_number(name)
        if n is not None:
            src = next((v for k, v in gts.items() if _frame_number(k) == n), None)
    if src is None:
        return None
    return read_mask(src, shape)[0]


# ------------------------------------------------------------------------------------------------ rendering
def _outline(m):
    m = np.asarray(m, bool)
    inner = m.copy()
    inner[1:] &= m[:-1]; inner[:-1] &= m[1:]; inner[:, 1:] &= m[:, :-1]; inner[:, :-1] &= m[:, 1:]
    edge = m & ~inner
    thick = edge.copy()                               # 2 px
    thick[1:] |= edge[:-1]; thick[:, 1:] |= edge[:, :-1]
    return thick


def _small(m, size):
    """bool mask -> panel size (any pixel of the object survives: max-pool via a box filter + threshold > 0)."""
    im = Image.fromarray(np.asarray(m, np.uint8) * 255).resize(size, Image.BOX)
    return np.asarray(im) > 0


def panel(frame, mask, color, title, gt=None, height=PANEL_HEIGHT, outlines=()):
    """Frame at panel height with the mask tinted + outlined and the GT outlined (yellow). Outlines are drawn AFTER the
    resize (2 px at panel resolution), so small objects / thin GT outlines stay visible. outlines: extra [(mask, colour)]."""
    im = Image.fromarray(np.asarray(frame).astype(np.uint8))
    w = max(2, round(im.size[0] * height / im.size[1]))
    a = np.asarray(im.resize((w, height), Image.BILINEAR)).astype(np.float32).copy()
    if mask is not None and np.any(mask):
        m = _small(mask, (w, height))
        a[m] = 0.5 * a[m] + 0.5 * np.array(color, np.float32)
        a[_outline(m)] = color
    for m, col in list(outlines) + ([(gt, YELLOW)] if gt is not None else []):
        if m is not None and np.any(m):
            a[_outline(_small(m, (w, height)))] = col
    im = Image.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 18], fill=(0, 0, 0))
    d.text((4, 3), title, fill=(255, 255, 255))
    return np.asarray(im)


def side_by_side(left, right, gap=6):
    h = max(left.shape[0], right.shape[0])
    w = left.shape[1] + gap + right.shape[1]
    w += w % 2
    h += h % 2
    out = np.full((h, w, 3), 255, np.uint8)
    out[:left.shape[0], :left.shape[1]] = left
    out[:right.shape[0], left.shape[1] + gap:left.shape[1] + gap + right.shape[1]] = right
    return out


def write_video(frames, path, fps):
    import imageio.v2 as iio
    w = iio.get_writer(path, format="FFMPEG", fps=max(0.5, float(fps)), codec="libx264", quality=7,
                       pixelformat="yuv420p", macro_block_size=2)
    try:
        for f in frames:
            w.append_data(f)
    finally:
        w.close()
    return path


def dice(p, g):
    tot = int(p.sum()) + int(g.sum())
    return float(2 * int((p & g).sum()) / tot) if tot else 1.0


# ------------------------------------------------------------------------------------------------ runner
class VideoRunner:
    def __init__(self, app, examples=None):
        self.app = app
        self.packs = {}
        self.example_videos = {v["label"]: v for v in (getattr(examples, "videos", None) or [])}
        self.example_pack_paths = getattr(examples, "pack_paths", {}) if examples is not None else {}

    @staticmethod
    def shipped_packs():
        if not os.path.isdir(PACK_DIR):
            return []
        return sorted(f for f in os.listdir(PACK_DIR) if f.endswith(".pt"))

    def pack_choices(self):
        return [SESSION_PACK] + self.shipped_packs() + [UPLOADED_PACK]

    def _load(self, path):
        if path not in self.packs:
            self.packs[path] = SteeringPack.load(path)
        return self.packs[path]

    def resolve_pack(self, session, choice, upload):
        if choice == SESSION_PACK:
            if session is None or session.pack is None:
                raise ValueError("No pack in this session yet: build one in tabs 2-3 (or load a .pt there), or pick a shipped pack.")
            return session.pack, "session pack"
        if choice == UPLOADED_PACK:
            if not upload:
                raise ValueError("Upload a steering pack (.pt) first.")
            return SteeringPack.load(upload), os.path.basename(upload)
        if choice in self.example_pack_paths:
            return self._load(self.example_pack_paths[choice]), choice
        return self._load(os.path.join(PACK_DIR, choice)), choice

    def pack_prompts(self, choice):
        try:
            return self.resolve_pack(None, choice, None)[0].prompts
        except Exception:
            return []

    def run(self, session, prompt, pack_choice, pack_upload=None, video=None, frame_files=None, gt_zip=None, every=1,
            max_frames=150, fps=None, example=None, progress=None, out_dir=None, gt_ids="", show_gt=True):
        """-> dict(video, zip, rows (per frame), summary (markdown), plots (pandas frames or None)).
        gt_ids: GT are label maps (e.g. DAVIS instance PNGs); the prompt's class = these ids ('1' / '1,2' / 'bicycle=1'),
        255 = void (ignored in Dice)."""
        frames_dir = gt_dir = None
        if example:
            ex = self.example_videos[example]
            frames_dir, gt_dir, prompt = ex["frames_dir"], ex.get("gt_dir"), ex["prompt"]
            pack_choice = ex["pack"]
            video = frame_files = gt_zip = None
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("Enter the text prompt.")
        pack, pack_name = self.resolve_pack(session, pack_choice, pack_upload)
        if pack.site is not None and prompt not in pack.vectors:
            raise ValueError(f"The pack {pack_name} has no vector for {prompt!r} (its prompts: {pack.prompts}).")
        frames, src_fps = read_frames(video, frame_files, frames_dir, every, int(max_frames))
        if not frames:
            raise ValueError("No frames: upload a video, a zip of frames or frame images.")
        gts = read_gt(gt_zip, gt_dir)
        ids = None
        if (gt_ids or "").strip():
            txt = gt_ids.split("=", 1)[-1] if "=" in gt_ids else gt_ids
            ids = [int(x) for x in txt.replace(";", ",").replace(" ", "").split(",") if x]
        plan, method = match_plan([n for n, _ in frames], gts, src_fps is not None and not frames_dir)
        out_fps = float(fps) if fps else (src_fps / max(1, int(every)) if src_fps else 6.0)
        out_dir = out_dir or tempfile.mkdtemp(prefix="cmas_video_")
        os.makedirs(out_dir, exist_ok=True)
        rows, panels, masks = [], [], []
        sam = self.app.sam
        with self.app.lock:
            steerer = Steerer(sam, pack)
            try:
                for k, (name, fr) in enumerate(frames):
                    if progress:
                        progress(k / len(frames), f"frame {k + 1}/{len(frames)}")
                    st = sam.encode(fr)
                    pt, pc = predict(sam, st, prompt), predict(sam, st, prompt, steerer)
                    mt, mc = pt.mask.cpu().numpy(), pc.mask.cpu().numpy()
                    gt, void = read_mask(gts[plan[name]], fr.shape, ids) if name in plan else (None, None)
                    dv = (lambda p_, g_: dice(p_ & ~void, g_ & ~void)) if void is not None else dice
                    r = {"frame": k, "name": name,
                         "text_area_%": round(100 * float(mt.mean()), 3), "cmas_area_%": round(100 * float(mc.mean()), 3),
                         "text_best_score": round(pt.top1_score, 4), "cmas_best_score": round(pc.top1_score, 4),
                         "text_instances": len(pt.scores), "cmas_instances": len(pc.scores),
                         "text_dice": None if gt is None else round(dv(mt, gt), 4),
                         "cmas_dice": None if gt is None else round(dv(mc, gt), 4)}
                    rows.append(r)
                    cap = lambda tag, p, d: (f"{tag}: " + ("EMPTY" if p.empty else f"{len(p.scores)} inst, max {float(p.scores.max()):.2f}")
                                             + ("" if d is None else f", Dice {d:.2f}") + f"  [{name}]")
                    g_show = gt if show_gt else None
                    panels.append(side_by_side(panel(fr, mt, BLUE, cap("text-only", pt, r["text_dice"]), g_show),
                                               panel(fr, mc, GREEN, cap("text + CMAS", pc, r["cmas_dice"]), g_show)))
                    masks.append((name, mt, mc))
            finally:
                steerer.remove()
        if progress:
            progress(1.0, "writing video")
        vpath = write_video(panels, os.path.join(out_dir, "text_vs_cmas.mp4"), out_fps)
        zpath = os.path.join(out_dir, "masks.zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for name, mt, mc in masks:
                for arm, m in (("text_only", mt), ("text_cmas", mc)):
                    b = io.BytesIO()
                    Image.fromarray(m.astype(np.uint8) * 255).save(b, format="PNG")
                    z.writestr(f"{arm}/{name}.png", b.getvalue())
            s = io.StringIO()
            wr = csv.DictWriter(s, fieldnames=list(rows[0]))
            wr.writeheader(); wr.writerows(rows)
            z.writestr("per_frame.csv", s.getvalue())
            z.writestr("info.json", json.dumps({"prompt": prompt, "pack": pack_name, "site": pack.site, "alpha": pack.alpha,
                                                "every_nth_frame": int(every), "frames": len(frames)}, indent=1))
        n = len(rows)
        n_gt = sum(r["text_dice"] is not None for r in rows)
        lines = [f"**{n} frames** (every n-th frame: n = {int(every)}{'; capped at ' + str(int(max_frames)) if n >= int(max_frames) else ''}), "
                 f"prompt **{prompt}**, pack {pack_name}: " + (f"site `{pack.site}`, alpha {pack.alpha:.3f}" if pack.site
                                                                 else "no steering (text-only)"),
                 f"- empty frames: text-only **{sum(r['text_instances'] == 0 for r in rows)}/{n}**, text + CMAS "
                 f"**{sum(r['cmas_instances'] == 0 for r in rows)}/{n}**",
                 f"- mean predicted area: text-only {np.mean([r['text_area_%'] for r in rows]):.2f} %, text + CMAS "
                 f"{np.mean([r['cmas_area_%'] for r in rows]):.2f} %"]
        if n_gt:
            dt = [r["text_dice"] for r in rows if r["text_dice"] is not None]
            dc = [r["cmas_dice"] for r in rows if r["cmas_dice"] is not None]
            lines.append(f"- **Dice** (default output, {n_gt} frames with GT; empty prediction + empty GT = 1): video mean "
                         f"text-only **{np.mean(dt):.3f}** -> text + CMAS **{np.mean(dc):.3f}**")
        if gts:
            lines.append(f"- {gt_report(plan, method, n)} ({len(gts)} mask files)"
                         + ("" if plan else ": check that the mask files are named like the frames (or are one per video frame)"))
        return {"video": vpath, "zip": zpath, "rows": rows, "summary": "\n".join(lines), "plots": _plots(rows)}


def _plots(rows):
    import pandas as pd
    long = lambda key, unit: pd.DataFrame(
        [{"frame": r["frame"], "value": r[f"{a}_{key}"], "arm": lab} for r in rows
         for a, lab in (("text", "text-only"), ("cmas", "text + CMAS")) if r[f"{a}_{key}"] is not None])
    area, score = long("area_%", "%"), long("best_score", "")
    d = long("dice", "")
    return {"area": area, "score": score, "dice": d if len(d) else None}


# ------------------------------------------------------------------------------------------------ UI
def add_tab(app, sess, examples=None):
    """Called inside the gr.Blocks of demo/app.py (sess = the session gr.State)."""
    import gradio as gr
    runner = VideoRunner(app, examples)
    with gr.Tab("Video (frame by frame)"):
        with gr.Tabs(selected="vbuild") as vtabs:
            with gr.Tab("Build a pack from support videos", id="vbuild"):
                from video_build import add_ui as add_build_ui
                built = add_build_ui(app, sess)
            with gr.Tab("With a steering pack", id="vpack"):
                gr.Markdown("SAM3's **image model on every (n-th) frame**, text-only vs text + CMAS, exactly as in the paper's "
                            "MoCA-Mask experiment: **no tracking, no memory between frames** (each frame is an independent image). "
                            "Upload a video (mp4 / avi / mov / webm / gif) or a zip of frames, or select frame images; enter the "
                            "prompt; choose a steering pack (a shipped one, e.g. `moca_animal.pt` = the paper's MoCA-Mask \"animal\" "
                            "vector from 5 annotated frames, or the pack built in the first sub-tab / tabs 2-3). Optional: a zip of ground-truth masks "
                            "(PNG, matched by file name or frame number) for per-frame and video Dice. Blue = text-only, green = "
                            "text + CMAS, yellow outline = GT. Frames are downscaled to a longer side of "
                            f"{MAX_INPUT_SIDE} px; ~0.3 s per frame on an RTX 5090.")
                with gr.Row():
                    vid = gr.File(label="Video file or zip of frames", file_types=list(VIDEO_EXT) + [".zip"])
                    frames = gr.File(label="... or frame images (select all images of a folder)", file_count="multiple",
                                     file_types=["image"])
                    with gr.Column():
                        gtz = gr.File(label="Ground-truth masks (optional zip of PNGs)", file_types=[".zip"])
                        gtid = gr.Textbox(label="GT label maps (e.g. DAVIS instance PNGs): ids of the prompt's class, e.g. '1'; "
                                                "empty = binary masks (0 / 255 or 0 / 1, auto-detected)", value="")
                        show_gt = gr.Checkbox(label="show GT outline (yellow) in the output video", value=True)
                ex_choice = None
                if runner.example_videos:
                    ex_choice = gr.Dropdown(["(none)"] + list(runner.example_videos), value="(none)",
                                            label="... or a local example video (from the --examples manifest; overrides the inputs)")
                with gr.Row():
                    vprompt = gr.Textbox(label="Text prompt", value="animal")
                    pchoice = gr.Dropdown(runner.pack_choices(), value=("moca_animal.pt" if "moca_animal.pt" in runner.shipped_packs()
                                                                        else SESSION_PACK), label="Steering pack")
                    pup = gr.File(label="Upload a pack (.pt)", file_types=[".pt"])
                with gr.Row():
                    every = gr.Slider(1, 30, value=1, step=1, label="every n-th frame")
                    maxf = gr.Slider(1, 600, value=120, step=1, label="max frames")
                    fps = gr.Number(value=0, label="output fps (0 = source fps / n, or 6 for frame sets)")
                btn = gr.Button("Run text-only vs text + CMAS on the frames", variant="primary")
                info = gr.Markdown()
                out_vid = gr.Video(label="text-only (left) | text + CMAS (right)", interactive=False)
                with gr.Row():
                    p_area = gr.LinePlot(x="frame", y="value", color="arm", title="predicted area (% of the frame)", height=260)
                    p_score = gr.LinePlot(x="frame", y="value", color="arm", title="best instance score (default output keeps > 0.5)",
                                          height=260)
                    p_dice = gr.LinePlot(x="frame", y="value", color="arm", title="Dice vs GT", height=260)
                out_zip = gr.File(label="masks (zip: text_only/, text_cmas/, per_frame.csv)")
                table = gr.Dataframe(interactive=False, wrap=True)

                def on_pack(c, p):
                    prs = runner.pack_prompts(c)
                    return gr.update(value=prs[0]) if prs and p not in prs else gr.update()

                def on_run(s, p, c, up, v, fr, g, n, m, f, ex, gi, sg, progress=gr.Progress()):
                    path = lambda x: None if x is None else (x if isinstance(x, str) else x.name)
                    try:
                        r = runner.run(s, p, c, path(up), path(v), [path(x) for x in (fr or [])], path(g), n, m, f or None,
                                       None if ex in (None, "(none)") else ex, progress=lambda k, d: progress(k, desc=d),
                                       gt_ids=gi, show_gt=sg)
                    except ValueError as e:
                        return s, None, None, None, None, None, None, f"**{e}**"
                    pl = r["plots"]
                    hdr = list(r["rows"][0])
                    return (s, r["video"], pl["area"], pl["score"], pl["dice"], r["zip"],
                            gr.update(value=[[x[h] for h in hdr] for x in r["rows"]], headers=hdr), r["summary"])

                pchoice.change(on_pack, [pchoice, vprompt], [vprompt], api_name=False)
                def on_upload(v, fr):
                    p_ = lambda x: x if isinstance(x, str) else x.name
                    files = ([p_(v)] if v else []) + [p_(x) for x in (fr or [])]
                    if not files:
                        return ""
                    mb = sum(os.path.getsize(f) for f in files) / 1e6
                    return (f"**{os.path.basename(files[0]) if len(files) == 1 else f'{len(files)} frame images'} uploaded "
                            f"({mb:.1f} MB)**: press *Run* (frames are decoded then, with a progress bar here).")

                vid.upload(on_upload, [vid, frames], [info], api_name=False, show_progress="hidden")
                frames.upload(on_upload, [vid, frames], [info], api_name=False, show_progress="hidden")
                btn.click(lambda: gr.update(interactive=False), None, [btn], queue=False, api_name=False,
                          show_progress="hidden").then(
                    on_run, [sess, vprompt, pchoice, pup, vid, frames, gtz, every, maxf, fps,
                             ex_choice if ex_choice is not None else gr.State(None), gtid, show_gt],
                    [sess, out_vid, p_area, p_score, p_dice, out_zip, table, info], api_name="run_video",
                    show_progress_on=[info]).then(
                    lambda: gr.update(interactive=True), None, [btn], queue=False, api_name=False, show_progress="hidden")
            with gr.Tab("Test-time adaptation (clicks on frames)", id="vtta"):
                from video_tta import add_ui
                add_ui(app, sess, runner)
        # hand-off after a build in the first sub-tab: pre-select this session's pack in "With a steering pack" (the
        # TTA site / alpha list always offers it), and the "Use this pack on a video" button switches to that sub-tab
        def after_build(s, p):
            pk = getattr(s, "pack", None)
            if pk is None:
                return gr.update(), gr.update()
            return gr.update(value=SESSION_PACK), (gr.update(value=pk.prompts[0]) if pk.prompts and p not in pk.prompts
                                                   else gr.update())

        built["done"].then(after_build, [sess, vprompt], [pchoice, vprompt], api_name=False, queue=False,
                           show_progress="hidden")
        built["use_btn"].click(lambda: gr.Tabs(selected="vpack"), None, [vtabs], api_name=False, queue=False)
    return runner
