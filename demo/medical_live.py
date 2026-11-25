"""LIVE tabs of the Medical-SAM3 demo (imported by demo/medical_app.py): the model runs on the user's own volumes.

  Your own target (3D)            build a CMAS pack from 1-5 annotated support volumes (or load one: the paper's RAOS /
                                  MRISegmenter / ToothFairy2 packs in assets/packs_medical), then segment a target volume
                                  with text-only and text + CMAS (the one-pass detector path of Table 2).
  Annotate with clicks            reverse steering (text -> click): click on the object in any slices; each clicked slice
                                  shows click-only (blue) vs click + reverse vector (green); accepted slices form a label map.
GPU work is done by demo/medical_live_engine.py (the release package cmas.medical; no research code).
"""
import os
import tempfile
import time
import uuid
from collections import OrderedDict

import gradio
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

import medical_live_engine as E
from medical_app import (BLUE, GREEN, METHODS, PLANE_AXIS, YELLOW, best_slice, gt_buttons, gt_index, mesh_figure, n_slices,
                         render_panel, slice_gallery, slice_slider, slice_steppers, surface, take, view_controls)

# per-session uploads, packs and exports (served to the browser for download)
WORK = os.environ.get("CMAS_LIVE_DIR") or os.path.join(tempfile.gettempdir(), "cmas_medical_live")
MAX_SESSIONS = 6
ENGINE = None
SESS = OrderedDict()


def engine():
    global ENGINE
    if ENGINE is None:
        ENGINE = E.Engine()
    return ENGINE


def session(key):
    """Server-side per-browser-session store (volumes, packs and predictions stay out of the gradio payloads)."""
    if not key or key not in SESS:
        key = uuid.uuid4().hex[:12]
        SESS[key] = {"dir": os.path.join(WORK, key)}
        os.makedirs(SESS[key]["dir"], exist_ok=True)
        while len(SESS) > MAX_SESSIONS:
            SESS.popitem(last=False)
    SESS.move_to_end(key)
    return key, SESS[key]


def _paths(files):
    if not files:
        return []
    files = files if isinstance(files, list) else [files]
    # by file NAME: gradio stores each upload in a content-hash folder, so sorting full paths would pair support
    # images and label maps in random order
    return sorted(((f if isinstance(f, str) else f.name) for f in files), key=lambda p: (os.path.basename(p), p))


def _pair_supports(imgs, labs, preset, orient):
    imgs, labs = _paths(imgs), _paths(labs)
    if not 1 <= len(imgs) <= 5:
        raise ValueError(f"upload 1-5 support volumes (got {len(imgs)})")
    if labs and len(labs) != len(imgs):
        raise ValueError(f"{len(imgs)} support volumes but {len(labs)} label maps (matched by sorted file name)")
    vols = []
    for i, p in enumerate(imgs):
        v = E.load_volume(p, preset, orient, label_path=labs[i] if labs else None)
        if v.labels is None:
            raise ValueError(f"{os.path.basename(p)}: no label map (upload one, or an npz with 'gts')")
        vols.append(v)
    return vols


def _class_map(pack, labels_max, gt_map=""):
    """{GT label value: class id} or None (= GT ids are the class ids). An explicit mapping 'class id: GT value(s)' per
    line wins (e.g. '2: 1' = MSD spleen label 1 is RAOS class 2); user-built packs merge label values as in their class
    lines; ToothFairy2 raw labels (42 ids) are merged into the paper's 14 groups. Unmapped values -> background."""
    if gt_map and gt_map.strip():
        m = {}
        for ln in (x for x in gt_map.splitlines() if x.strip()):
            if ":" not in ln:
                raise ValueError(f"'{ln}' must look like '2: 1'")
            c, v = ln.split(":", 1)
            for x in v.replace(";", ",").split(","):
                if x.strip():
                    m[int(x)] = int(c)
        return m
    if pack and pack.get("label_values"):
        return {int(v): int(c) for c, vs in pack["label_values"].items() for v in vs}
    if _by_name(pack):                                                 # ids mean nothing in the GT: map by name only
        return {}
    if pack and pack.get("dataset") == "ToothFairy2" and labels_max > 14:
        return {int(v): int(c) for c, ids in E.tf2_groups().items() for v in ids}
    return None


def _by_name(pack):
    """True for packs whose class ids are NOT GT label values (built from clicks, or any custom pack without
    label values): their classes are matched to a GT by name (``_auto_name_map``), never by id."""
    return bool(pack) and not pack.get("label_values") and pack.get("dataset") not in ("RAOS", "MRISEG", "ToothFairy2")


def _auto_name_map(pack, labels, volume_name=""):
    """GT-id mapping text 'class id: GT value(s)' per line for a by-name pack (``_auto_gt_values`` on each class name);
    '' if no class can be matched."""
    if not _by_name(pack) or labels is None:
        return ""
    lines = []
    for c in sorted(pack.get("vectors") or pack.get("names") or {}):
        vals = _auto_gt_values(pack.get("names", {}).get(c, ""), labels, volume_name)
        if vals:
            lines.append(f"{c}: {', '.join(map(str, vals))}")
    return "\n".join(lines)


def _gt_for(pack, labels, gt_map=""):
    """Target GT in the pack's class ids (see _class_map)."""
    if labels is None:
        return None
    m = _class_map(pack, int(labels.max()), gt_map)
    if m is None:
        return labels
    lut = np.zeros(max(int(labels.max()), max(m, default=0)) + 1, labels.dtype)
    for v, c in m.items():
        if 0 <= v < len(lut):
            lut[v] = c
    return lut[np.clip(labels, 0, None)]


def _slices_of(labels):
    """{label value: sorted axial slice indices (0-based) where it occurs}, one pass over the slices."""
    out = {}
    for z in range(labels.shape[0]):
        for u in np.unique(labels[z]):
            if u:
                out.setdefault(int(u), []).append(z)
    return out


def _extent(zs):
    """(first, last, middle) 0-based; middle = zs[len // 2] as the support protocol."""
    return zs[0], zs[-1], zs[len(zs) // 2]


def gt_summary(labels, spacing, pack=None, gt_map="", ext=None):
    """GT table rows [label value, name, voxels, ml, slices 'a-b', middle] (slices 1-based = the slider) + a note on
    labels missing from the pack / pack classes missing from the GT."""
    vals, cnt = np.unique(labels, return_counts=True)
    zs = _slices_of(labels)
    m = _class_map(pack, int(labels.max()), gt_map) if pack is not None or (gt_map or "").strip() else None
    names = (pack or {}).get("names", {})
    in_pack = set((pack or {}).get("vectors", {}))
    ml = float(np.prod(spacing)) / 1000.0
    rows, cls_present, not_in_pack = [], set(), []
    for v, n in zip(vals, cnt):
        if v == 0:
            continue
        v = int(v)
        c = (m.get(v, 0) if m is not None else v)
        if pack is None:
            nm = names.get(c) or "(load a pack for names)"
        elif c and c in in_pack:
            nm = f"{c}: {names.get(c, c)}"
            cls_present.add(c)
        else:
            nm = "not in the pack" if c else "not mapped (background)"
            not_in_pack.append(v)
        a, b, mid = _extent(zs[v])
        rows.append([v, nm, int(n), round(int(n) * ml, 1), f"{a + 1}-{b + 1}", mid + 1])
    note = f"{len(rows)} label value(s) in the GT"
    if pack is not None:
        if not_in_pack:
            note += f"; not in the pack: {', '.join(map(str, not_in_pack))} (use the GT-id mapping field if they are pack classes)"
        miss = [c for c in sorted(in_pack) if c not in cls_present]
        if miss:
            note += (f"; pack classes absent from this GT ({len(miss)}): "
                     + ", ".join(f"{c} {names.get(c, '')}" for c in miss[:12]) + (" …" if len(miss) > 12 else ""))
    return rows, note


def class_extents(gt):
    """{class id: (first, last, middle)} 0-based axial, of a GT already in class ids."""
    return {c: _extent(z) for c, z in _slices_of(gt).items()} if gt is not None else {}


GT_HEADERS = ["label value", "class (pack)", "voxels", "ml", "slices", "middle slice"]


def support_summary(vols, cls_text):
    """Rows [support, label value, used as, voxels, ml, slices, middle] for the support label maps."""
    try:
        used = {v: f"{c}: {n}" for c, vs, n in E.parse_classes(cls_text) for v in vs}
    except ValueError:
        used = {}
    rows = []
    for v in vols:
        vals, cnt = np.unique(v.labels, return_counts=True)
        zs = _slices_of(v.labels)
        ml = float(np.prod(v.spacing)) / 1000.0
        for x, n in zip(vals, cnt):
            if x == 0:
                continue
            a, b, mid = _extent(zs[int(x)])
            rows.append([v.name[-28:], int(x), used.get(int(x), "not used"), int(n), round(int(n) * ml, 1),
                         f"{a + 1}-{b + 1}", mid + 1])
    return rows


SUPPORT_HEADERS = ["support", "label value", "used as (class line)", "voxels", "ml", "slices", "middle slice (= support slice)"]


def _pack_md(pack, grid=None):
    if pack is None:
        return "*no pack yet*"
    kind = "CMAS (click -> text)" if pack["kind"] == "cmas_text" else "reverse steering (text -> click)"
    s = pack.get("search") or {}
    sc = pack.get("site_choice") or {}
    chosen = (f" (chosen by you; auto pick was `{sc.get('auto')}`)" if sc.get("by") == "user" else
              " (auto pick: top of the leave-one-out ranking)" if pack.get("_ranking") else "")
    md = (f"**{kind}** pack ({pack['source']}): site **`{pack['target']}`**{chosen}, alpha **{pack['alpha']:.3f}** ("
          f"alpha = mean rms(a) / mean rms(V_c)), {len(pack['vectors'])} class vector(s): "
          + ", ".join(f"{c} = {pack['names'].get(c, c)}" for c in sorted(pack["vectors"])[:40]))
    if sc.get("by") == "user":
        g = (pack.get("search") or {}).get("chosen_gain")
        md += f"  \nLOO gain of the chosen site: **{g:+.4f}**" if g is not None else ""
        if g is not None and g <= 0:
            md += " — ⚠ steering this site hurt (or did not help) on the held-out supports; it is applied because you chose it"
    units = s.get("units") or pack.get("origin") == "clicks"
    sl_txt = {"middle": "the middle slice", "three": "3 slices (25 / 50 / 75 %)", "all": "all slices"}.get(
        s.get("slices") or "middle", "the middle slice")
    what = ("Dice on your clicked slices (Dice vs your accepted click masks, no ground truth used)" if units else
            f"Dice vs the label maps on {sl_txt} of each class")
    if s.get("loo"):
        md += (f"  \nLeave-one-support-out search over {len(grid) if grid is not None else '?'} sites on "
               f"{s['n_supports']} supports: best LOO gain **{s['gain']:+.3f}** {what} "
               f"(unsteered {s['base_dice']:.3f})")
        if not pack.get("steer", True) and sc.get("by") != "user":
            md += "  \n⚠ no site improves the held-out supports (gain ≤ 0): the protocol says **do not steer**; the CMAS arm will equal text-only unless you tick 'steer anyway'."
    elif s:
        md += f"  \n{s['n_supports']} support(s) < 3: no leave-one-out search, default site `{E.DEFAULT_SITE}` with the alpha rule."
    if s.get("t_total_s") is not None:
        md += f"  \nBuilt in {s['t_total_s']:.0f} s (pair collection {s['t_collect_s']:.0f} s)."
    if s.get("pairs"):
        if pack["kind"] != "cmas_text":
            a_, b_ = "click-only", "optimised text + click"
        else:
            a_, b_ = "text-only", ("optimised click" if s.get("optimise", True) else "your clicks")
        md += (f"  \nPer support pair ({'your clicked slice' if units else sl_txt}; 2D {'Dice vs your accepted mask' if units else 'Dice vs the label map'}"
               f" of Medical-SAM3's output): " + "; ".join(
                   f"{p['support']} {p['class']} z={p['slice']}: {a_} {p['dice_a']:.2f} → {b_} {p['dice_b']:.2f}"
                   for p in s["pairs"][:15]))
    return md


def _site_choices(pack):
    """Dropdown (label, value) for the top 12 sites of a pack built here: site, LOO gain, supports-pairs up / down."""
    rk = (pack or {}).get("_ranking") or []
    return [(f"#{i + 1} {r['site']} — LOO gain {r['gain']:+.4f} ({r['up']} up / {r['down']} down)", r["site"])
            for i, r in enumerate(rk[:12])]


def _site_dd_update(gr, pack):
    ch = _site_choices(pack)
    return gr.update(choices=ch, value=pack["target"] if ch else None, visible=bool(ch))


def _grid_rows(grid):
    if grid is None:
        return []
    g = grid.head(12)
    return [[r.site, round(r.alpha, 3), round(r["LOO Dice"], 3), round(r["LOO gain"], 4), int(r["supports up"])]
            for _, r in g.iterrows()]


def _organ_choices(pack):
    return [(f"{c}: {pack['names'].get(c, c)}", str(c)) for c in sorted(pack["vectors"])]


PREPROC_HELP = """**Preprocessing (must match what Medical-SAM3 saw in training, the CVPR25 BiomedSegFM npz):**
CT: clip to an HU window and scale to 0-255 (our RAOS conversion and the CVPR abdominal CT npz use [-160, 240] HU);
MRI / CBCT: clip to the 0.5-99.5 intensity percentiles of the volume and scale to 0-255 (as our MRISegmenter conversion
and the CVPR MR npz). npz files that are already uint8 (CVPR / our converted data) are used as stored. NIfTI arrays
(x, y, z) become (z, y, x) slices like our conversions, by default after reorienting to LPS (the orientation of all our
RAOS / MRISegmenter volumes: patient right on the image left, anterior up), so left / right organ names match the packs;
exported label maps are written back in the file's own orientation and affine. 'auto' keeps uint8 data, windows CT in
Hounsfield units to [-160, 240] (as the RAOS npz) and uses the percentile rule otherwise. Each axial slice then goes to Medical-SAM3 as an RGB frame at 504 px (their inference code)."""


CLICK_BUILD_HELP = """**Build from clicks (the paper's no-mask setting):** no label maps needed. Upload one or more volumes, type the
organ name, click on the organ (positive) / background (negative) on a slice: each click runs Medical-SAM3 with the name +
your clicks and shows its mask (green; if no object passes 0.5, the top-1 query is shown and labelled). **Accept** the
slice as a support when the mask looks right. Each accepted slice is one support: the paper recipe then optimises a
click against that **accepted mask** (40 Adam steps), collects vectors at every candidate site, runs the
leave-one-support-out site search when you have ≥ 3 supports (incl. `decoder.i.block`; steer only if the gain > 0; else
`encoder.0.cross_attn`), alpha = mean rms(a) / mean rms(V_c). Aim for 3-5 supports; supports from the same volume
are allowed, but neighbouring slices are highly correlated — spread them out (or use several volumes). In the paper, masks
derived from clicks gave a weaker CMAS than annotated masks on RAOS."""

TTA_HELP = """**Clicked slices = test-time adaptation (paper supplement):** on the volume you want to segment, click the
organ on one or more slices (positive / negative; the mask of the organ name + your clicks is shown live). Run computes,
on every slice where the organ has a positive click, the per-case vector v = act(text + that slice's clicks) − act(text)
(no optimisation), averages them into the organ's vector (like a CMAS class vector over its supports) and adds
alpha · vector at the chosen site on all other slices of the text-only run; each clicked slice keeps its own text +
clicks output (variant a). More slices (spread over the organ) give a more stable vector. Free-text organs work too.
Several organs: type each name and click on it before Run. Undo / clear work per slice.

**Which pack?** TTA always builds its **own** vector from your clicks on this volume; the pack below only supplies
**where** (site) and **how strongly** (alpha) it is added — so a pack built for another organ or dataset can be used.
Choices: the three paper packs, every pack of this session's 'With a CMAS pack' sub-tabs (built from label maps, built
from clicks, loaded), a pack .pt you upload here, or 'none' (default site `encoder.0.cross_attn`, alpha = mean rms(a)
over the clicked slices / rms(vector)). Optionally the pack's own class vector for the organ (same name) is averaged with
the case vector: v = mean(case vector, pack V_c), added at the pack's site and alpha."""

MODE_LABEL = {"labelmaps": "built from label maps", "clicks": "built from clicked slices", "load": "loaded pack",
              "tta": "clicked slices (TTA)"}
PACK_MODES = ("labelmaps", "clicks", "load")                         # the sub-tabs of 'With a CMAS pack' 
TTA_PRESETS = ["RAOS paper pack: encoder.0.cross_attn, alpha 1.675",
               "MRISegmenter paper pack: encoder.0.cross_attn, alpha 1.844",
               "ToothFairy2 paper pack: encoder.1, alpha 2.789"]
TTA_UPLOAD = "upload a pack (.pt) here"
TTA_NONE = "none: default site encoder.0.cross_attn, alpha = rms rule on the case vector"
TTA_SITES = TTA_PRESETS + [TTA_UPLOAD, TTA_NONE]                     # without session packs (see _tta_choices)
TTA_SUB = {"clicks": "built from clicks", "labelmaps": "built from label maps", "load": "loaded pack"}


def _pack_classes(pk, n=4):
    names = [str(x) for x in (pk.get("names") or {}).values()]
    return ", ".join(f"'{x}'" for x in names[:n]) + (f" +{len(names) - n}" if len(names) > n else "")


def _tta_sub_label(m, pk):
    what = f"'{pk['source']}' ({_pack_classes(pk)})" if m == "load" else _pack_classes(pk)
    return f"{TTA_SUB[m]}: {what} — site {pk['target']}, alpha {pk['alpha']:.3f}"


def _tta_choices(S):
    """Dropdown (label, value) pairs: paper packs, this session's sub-tab packs, upload, none."""
    out = [(t, t) for t in TTA_PRESETS]
    for m in TTA_SUB:
        pk = ((S or {}).get("T") or {}).get(m, {}).get("pack")
        if pk is not None and pk.get("target") and pk.get("alpha") is not None:
            out.append((_tta_sub_label(m, pk), f"session:{m}"))
    return out + [(TTA_UPLOAD, TTA_UPLOAD), (TTA_NONE, TTA_NONE)]


def _tta_site(choice, S, upload=None):
    """(site, alpha, label, pack or None) for a TTA site choice (site None = default site + rms rule).
    choice: a TTA_PRESETS label, 'session:<sub-tab>' (that sub-tab's pack; the legacy 'the pack loaded in ...' label =
    the last built / loaded pack), TTA_UPLOAD (upload = the .pt file) or TTA_NONE."""
    choice = choice or TTA_NONE
    if choice in TTA_PRESETS:
        pk = E.load_pack(list(E.PRESETS)[TTA_PRESETS.index(choice)], "cmas_text")
        return pk["target"], pk["alpha"], choice, pk
    if choice.startswith("session:") or choice.startswith("the pack loaded in"):
        m = choice.split(":", 1)[1] if choice.startswith("session:") else None
        pk = ((S.get("T") or {}).get(m, {}).get("pack")) if m else S.get("pack")
        if pk is None:
            raise ValueError("that pack is not in this session any more: build / load it in 'With a CMAS pack', or "
                             "choose another option")
        return pk["target"], pk["alpha"], (_tta_sub_label(m, pk) if m in TTA_SUB else
                                           f"pack ({pk['source']}): {pk['target']}, alpha {pk['alpha']:.3f}"), pk
    if choice == TTA_UPLOAD:
        if not upload:
            raise ValueError("upload a pack .pt next to the site choice first")
        pk = E.load_pack(_paths(upload)[0])
        if pk.get("alpha") is None:
            raise ValueError("the uploaded pack has no alpha")
        return pk["target"], pk["alpha"], f"uploaded pack '{pk['source']}': {pk['target']}, alpha {pk['alpha']:.3f}", pk
    return None, None, TTA_NONE, None


def _pack_class_of(pk, text):
    """Class id of pack ``pk`` whose prompt equals ``text`` (case / space insensitive), else None."""
    t = " ".join(str(text).lower().split())
    for c, n in (pk.get("names") or {}).items():
        if " ".join(str(n).lower().split()) == t and c in (pk.get("vectors") or {}):
            return c
    return None


def _preproc_controls(gr):
    """Intensity preset + orientation for every volume of the tab; changing either (or 'Apply') re-loads the volumes
    already uploaded and clears what was computed with the old setting."""
    with gr.Row(equal_height=True):
        pre = gr.Dropdown(E.PREPROC_CHOICES, value=E.AUTO_PRESET, label="Intensity preprocessing (all volumes of this tab)",
                          scale=3)
        ori = gr.Radio(E.ORIENT_CHOICES, value=E.ORIENT_CHOICES[0], label="NIfTI orientation", scale=2)
        apply = gr.Button("Apply", scale=0, min_width=90)
    return pre, ori, apply


def _prep_events(pre, ori, apply):
    return (pre.change, ori.change, apply.click)


VOL_TYPES = [".nii", ".gz", ".npz"]
SLICE_CHOICES = {"middle slice (paper default)": "middle", "3 slices (25 / 50 / 75 % of the class extent)": "three",
                 "all slices of the class": "all"}
LONG_BUILD_S = 600


def _file_list(gr, label, noun="volume", partner=None):
    """Multi-file upload made explicit: a drop zone for several files, an 'Add more files' button that APPENDS to the
    list (the drop zone itself replaces it), one checkbox per uploaded file (untick = remove) and the count. With
    ``partner`` (the image list of these label maps) the list also shows the image <-> label pairing (by sorted file
    name, as used everywhere) and warns about unpaired files. Returns the gr.File (its value = the kept files)."""
    f = gr.File(file_count="multiple", file_types=VOL_TYPES,
                label=f"{label} — you can upload several (drag & drop here, or 'Add more files' below to append)")
    with gr.Row():
        add = gr.UploadButton("➕ Add more files", file_count="multiple", file_types=VOL_TYPES, size="sm", scale=1)
        keep = gr.CheckboxGroup([], label=f"Uploaded {noun}s (untick to remove)", scale=4)
    cnt = gr.Markdown(f"*no {noun} yet — you can upload several*")

    def merged(cur, new):
        cur = _paths(cur)
        have = {os.path.basename(x) for x in cur}
        out = cur + [x for x in _paths(new) if os.path.basename(x) not in have]
        return out or None

    def listing(cur, other=None):
        ps = _paths(cur)
        names = [os.path.basename(x) for x in ps]
        md = f"**{len(ps)} {noun}(s) loaded**" if ps else f"*no {noun} yet — you can upload several*"
        if partner is not None:
            imgs = [os.path.basename(x) for x in _paths(other)]
            if ps and imgs:
                md += "  \nPairing (sorted by file name): " + "; ".join(f"`{a}` ↔ `{b}`" for a, b in zip(imgs, names))
                if len(imgs) != len(names):
                    extra = imgs[len(names):] or names[len(imgs):]
                    md += f"  \n⚠ {len(imgs)} volume(s) but {len(names)} label map(s): unpaired: " + ", ".join(f"`{x}`" for x in extra)
        return gr.update(choices=names, value=names), md

    def remove(cur, kept):
        return [x for x in _paths(cur) if os.path.basename(x) in (kept or [])] or None

    add.upload(merged, [f, add], f, api_name=False)
    keep.input(remove, [f, keep], f, api_name=False)
    if partner is None:
        f.change(listing, [f], [keep, cnt], api_name=False)
    else:
        for ev in (f.change, partner.change):
            ev(listing, [f, partner], [keep, cnt], api_name=False)
    return f


def _support_handler():
    """Upload / class-line change in a build section -> (summary line, label table of the support label maps)."""
    def on_supports(k, imgs, labs, p, o, text, slices_label=None):
        k, S = session(k)
        if not _paths(imgs):
            return k, "", []
        try:
            vols = _pair_supports(imgs, labs, p, o)
        except Exception as e:                                         # noqa: BLE001
            return k, f"⚠ {e}", []
        lines = [f"`{v.name}` {v.img.shape[2]}×{v.img.shape[1]}×{v.img.shape[0]}, {v.note}" for v in vols]
        try:
            want = {c: (vs, n) for c, vs, n in E.parse_classes(text)}
            for c, (vs, n) in want.items():
                miss = [v.name[-28:] for v in vols if not np.isin(v.labels, vs).any()]
                if miss:
                    lines.append(f"⚠ class line {c}: {n} (values {vs}) is absent from: {', '.join(miss)}")
        except ValueError as e:
            lines.append(f"⚠ class lines: {e}")
        if slices_label is not None:
            try:
                sl_ = SLICE_CHOICES.get(slices_label, "middle")
                n = engine().count_pairs(vols, E.parse_classes(text), sl_)
                t = engine().estimate_build_s(n, len(vols))
                lines.append(f"**{n} (volume, class, slice) pair(s)** with '{slices_label}' — build estimate ≈ **{t / 60:.1f} min**"
                             + (f" ⚠ long: tick 'I accept a long build' to run it" if t > LONG_BUILD_S else ""))
            except ValueError:
                pass
        return k, "  \n".join(lines), support_summary(vols, text)
    return on_supports


def _support_viewer(gr, key, s_img, s_lab, pre, ori, cls, sk):
    """Preview of the uploaded support volumes + label maps in any plane (yellow = the labels of the class lines)."""
    with gr.Accordion("Preview the supports (any plane)", open=False):
        with gr.Row():
            vdd = gr.Dropdown([], label="Support volume", scale=2)
            pl = gr.Radio(PLANES, value="axial", label="Plane", scale=1)
        psl = slice_slider(gr, label="Slice", elem_id=f"{sk}_sup_slice")
        slice_steppers(gr, psl, f"{sk}_sup_slice")
        gtrow, gtb = gt_buttons(gr, visible=False)
        img = gr.Image(label="support (yellow = labels of the class lines)", interactive=False, type="numpy", height=480, elem_classes=["cmas-fit-img"],
                       buttons=[])

    def vols(S, imgs, labs, p, o):
        fk = (tuple(_paths(imgs)), tuple(_paths(labs)), p, o)
        c = S.get(sk + "_supv")
        if c is None or c[0] != fk:
            c = S[sk + "_supv"] = (fk, OrderedDict((v.name, v) for v in _pair_supports(imgs, labs, p, o)))
        return c[1]

    def render(v, plane, i, text):
        try:
            vals = sorted({x for _, vs, _ in E.parse_classes(text) for x in vs})
        except ValueError:
            vals = []
        g = np.isin(v.labels, vals) if vals else (v.labels > 0)
        n = v.img.shape[PLANE_AXIS[plane]]
        i = int(min(max(0, i), n - 1))
        rs = 1.0 if plane == "axial" else v.spacing[2] / (v.spacing[0] if plane == "coronal" else v.spacing[1])
        return render_panel(take(v.img, plane, i), [], YELLOW, [("GT", take(g, plane, i))], labels_gt=True, min_side=480,
                            row_scale=rs), n, i

    def labels_of(v, text):
        try:
            vals = sorted({x for _, vs, _ in E.parse_classes(text) for x in vs})
        except ValueError:
            vals = []
        return np.isin(v.labels, vals) if vals else (v.labels > 0)

    def on_any(k, imgs, labs, p, o, text, name, plane, i, reset):
        k, S = session(k)
        if not _paths(imgs):
            return k, gr.update(choices=[], value=None), gr.update(), None, gr.update(visible=False)
        try:
            V = vols(S, imgs, labs, p, o)
        except Exception as e:                                         # noqa: BLE001
            return k, gr.update(), gr.update(), None, gr.update(visible=False)
        name = name if name in V else next(iter(V))
        v = V[name]
        if reset:                                                      # new volume / plane: middle of the labels
            try:
                vals = sorted({x for _, vs, _ in E.parse_classes(text) for x in vs})
            except ValueError:
                vals = []
            g = np.isin(v.labels, vals) if vals else (v.labels > 0)
            i = _mid_along(g, plane, v.img.shape[PLANE_AXIS[plane]])
        else:
            i = int(i) - 1
        im, n, i = render(v, plane, i, text)
        return (k, gr.update(choices=list(V), value=name), gr.update(maximum=n, value=i + 1), im,
                gr.update(visible=bool(labels_of(v, text).any())))

    def on_gt_jump(which):
        def fn(k, imgs, labs, p, o, text, name, plane):
            k, S = session(k)
            try:
                V = vols(S, imgs, labs, p, o) if _paths(imgs) else {}
            except Exception:                                          # noqa: BLE001
                V = {}
            v = V.get(name) or next(iter(V.values()), None)
            i = gt_index(labels_of(v, text), plane, which) if v is not None else None
            if i is None:
                gr.Warning("load the support label maps (and class lines) first")
                return gr.update()
            return gr.update(value=i + 1)
        return fn

    ins = [key, s_img, s_lab, pre, ori, cls, vdd, pl, psl]
    outs = [key, vdd, psl, img, gtrow]
    for btn, w in gtb:
        btn.click(on_gt_jump(w), ins[:-1], [psl], api_name=False)
    for ev in (s_img.change, s_lab.change, vdd.input, pl.input):
        ev(lambda *a: on_any(*a, True), ins, outs, api_name=False)
    psl.change(lambda *a: on_any(*a, False), ins, outs, api_name=False, trigger_mode="always_last", show_progress="hidden")


# ------------------------------------------------------------------------------------------------- shared click panel
def _organ_names():
    """Organ names offered in the free-text organ fields: the classes of the three paper packs (any text is allowed)."""
    out = []
    for _, (_, ds) in E.PRESETS.items():
        for n in E.class_names(ds).values():
            if n not in out:
                out.append(n)
    return out


_DS_MAX = {"RAOS": 19, "MRISEG": 33, "ToothFairy2": 48}           # largest label value of each paper dataset (TF2 raw)
_DS_HINT = {"RAOS": ("raos",), "MRISEG": ("mriseg", "_ven"), "ToothFairy2": ("toothfairy",)}


def _auto_gt_values(organ, labels, volume_name=""):
    """GT label value(s) of ``organ`` in ``labels`` when they can be inferred, else None:
    1. the organ name (case-insensitive) is a class of a paper dataset (RAOS / MRISegmenter / ToothFairy2): its id, or for a
       ToothFairy2 group on a raw GT (labels > 14) the group's original labels; only values present in the GT count;
       several datasets with different ids (e.g. Spleen = RAOS 2, MRISegmenter 1): the dataset named in the volume's file
       name, else the first whose label range fits the GT (RAOS, MRISegmenter, ToothFairy2);
    2. otherwise, if the GT has exactly one non-zero label (e.g. MSD spleen), that label."""
    text = (organ or "").strip().lower()
    if labels is None or not text:
        return None
    present = {int(x) for x in np.unique(labels) if x}
    if not present:
        return None
    top, cands = max(present), []
    for _, (_, ds) in E.PRESETS.items():
        for cid, n in E.class_names(ds).items():
            if n.strip().lower() != text or top > _DS_MAX[ds]:
                continue
            if ds == "ToothFairy2" and top > 14:
                vals = [v for v in E.tf2_groups().get(cid, []) if v in present]
            else:
                vals = [cid] if cid in present else []
            if vals:
                cands.append((ds, vals))
    if cands:
        nm = (volume_name or "").lower()
        named = [c for c in cands if any(h in nm for h in _DS_HINT[c[0]])]
        return (named or cands)[0][1]
    return sorted(present) if len(present) == 1 else None


PLANES = ["axial", "coronal", "sagittal"]
PLANE_HINT = ("Clicks work on **axial** slices only (Medical-SAM3 segments slice by slice). In coronal / sagittal views "
              "the red line marks the current axial slice; click a row there to jump to that axial slice.")


def _mid_along(mask3, plane, n):
    """Middle index along ``plane``'s axis of the voxels of mask3 (or the volume centre)."""
    if mask3 is not None and mask3.any():
        ax = PLANE_AXIS[plane]
        idx = np.flatnonzero(mask3.any(axis=tuple(a for a in range(3) if a != ax)))
        return int(idx[len(idx) // 2])
    return n // 2


def _plane_canvas(img, spacing, plane, i, z_axial, gt3=None, pred3=None, name="", min_side=None):
    """Coronal / sagittal view of a volume for the click panels: GT outline (gt3), predictions / accepted masks of the
    axial slices (pred3, green) and a red line at the current axial slice. The physical spacing sets the row height
    (as the results viewer). Returns (image, k, row_scale); a click at canvas row y is axial slice
    D - 1 - int(y / (row_scale * k)) (``_plane_row_to_z``)."""
    min_side = min_side or CANVAS_MIN
    rs = spacing[2] / (spacing[0] if plane == "coronal" else spacing[1])
    n = img.shape[PLANE_AXIS[plane]]
    i = int(min(max(0, i), n - 1))
    gray = take(img, plane, i)
    gm = [(name or "GT", take(gt3, plane, i))] if gt3 is not None else None
    pm = [(name, take(pred3, plane, i))] if pred3 is not None else []
    a = np.array(render_panel(gray, pm, GREEN, gm, labels_gt=gm is not None, min_side=min_side, row_scale=rs))
    h, w = gray.shape
    k = max(1, int(np.ceil(min_side / max(1, min(h * rs, w)))))
    row = img.shape[0] - 1 - int(z_axial)                              # take() puts superior (high z) at the top
    yc = int(round((row + 0.5) * rs * k))
    a[max(0, yc - 1):min(a.shape[0], yc + 2), :] = (255, 60, 60)
    return a, k, rs


def _plane_row_to_z(D, y, k, rs):
    return int(min(max(0, D - 1 - int(y / (rs * k))), D - 1))


def _canvas_pred(img2d, clicks, pred=None, gt=None, r=None):
    """Click canvas with the current text + clicks prediction (green tint + box, pred = (name, mask)), the GT (yellow
    outline + dashed box, gt = (name, mask)) and the clicks. Same upscaling as render_panel / _canvas."""
    if pred is not None and pred[1] is not None and pred[1].any():
        base = render_panel(img2d, [pred], GREEN, [gt] if gt is not None else None, labels_gt=gt is not None,
                            min_side=CANVAS_MIN)
        return _canvas(img2d, clicks, None, None, base=np.array(base), r=r)
    return _canvas(img2d, clicks, None, gt, r=r)


class ClickPanel:
    """Volume(s) + optional GT, free-text organ, slice slider with steppers and a canvas where every click runs
    Medical-SAM3 with the organ name + all clicks of that slice (engine.text_click; top-1 fallback if no object > 0.5).
    State per session in S[sk]: vols / paths / cur volume, clicks and results keyed by (volume, organ, slice)."""

    def __init__(self, gr, key, pre, ori, sk, eid, gt_help, apply=None):
        self.gr, self.sk = gr, sk
        with gr.Row():
            with gr.Column():
                self.files = _file_list(gr, "Volume(s) (NIfTI / npz)")
            with gr.Column():
                self.gtf = _file_list(gr, "Optional GT label map(s) (outline, Dice, jump; paired by sorted file name)",
                                      "label map", partner=self.files)
        with gr.Row():
            self.vol_dd = gr.Dropdown([], label="Volume", scale=2)
            self.organ = gr.Dropdown(_organ_names(), value=None, allow_custom_value=True, scale=2,
                                     label="Organ (text prompt; pick or type any name)")
            self.gtv = gr.Textbox("", scale=1, label=gt_help)
        self.hint = gr.Markdown()
        # all slice navigation above the image: view plane + coronal / sagittal slice, then the axial slice + GT jumps
        with gr.Row():
            self.plane = gr.Radio(PLANES, value="axial", label="View plane", scale=1)
            self.psl = slice_slider(gr, label="Coronal / sagittal slice (when that plane is shown)",
                                    elem_id=eid + "_p", scale=3)
        slice_steppers(gr, self.psl, eid + "_p")
        self.sl = slice_slider(gr, label="Axial slice", elem_id=eid)
        with gr.Row(equal_height=True):                                 # click type next to the axial navigation
            with gr.Column(scale=1, min_width=200):                    # own columns: side by side, not one stacked form
                self.mode = gr.Radio(["positive", "negative"], value="positive", label="Next click")
            with gr.Column(scale=1, min_width=170):
                self.csize = gr.Slider(1, 20, value=CLICK_R, step=1, label="Click size (px)")
            with gr.Column(scale=4):
                slice_steppers(gr, self.sl, eid)
                self.gtrow, gtb = gt_buttons(gr, visible=False)        # first / middle / last GT slice (current plane)
        gr.Markdown(PLANE_HINT)
        self.canvas = gr.Image(label="Click on the organ: each click runs Medical-SAM3 with the organ name + your clicks "
                                     "(green = its mask, yellow dashed = GT)", interactive=False, type="numpy", height=620, elem_classes=["cmas-fit-img"],
                               buttons=[])
        self.info = gr.Markdown()
        with gr.Row():
            self.b_undo = gr.Button("Undo last click")
            self.b_clear = gr.Button("Clear clicks on this slice")
        self.cx, self.cy = gr.Number(visible=False), gr.Number(visible=False)
        self.b_api = gr.Button(visible=False)
        self.out = [key, self.canvas, self.info, self.sl, self.hint, self.vol_dd, self.gtv, self.plane, self.psl, self.gtrow]
        for btn, w in gtb:
            btn.click(self.on_gt_jump(w), [key, self.sl, self.organ, self.gtv], [self.sl, self.psl], api_name=f"{sk}_gt_{w}")
        ins = [key, self.files, self.gtf, pre, ori, self.organ]
        self.files.change(self.on_load, ins, self.out, api_name=f"{sk}_load")
        self.reprep = [ev(self.on_reprep, ins, self.out, api_name=False) for ev in _prep_events(pre, ori, apply)] if apply else []
        self.gtf.change(self.on_load, ins, self.out, api_name=False)
        self.vol_dd.input(self.on_pick, [key, self.vol_dd, self.organ, self.gtv, self.sl], self.out, api_name=False)
        for ev in (self.organ.change, self.gtv.blur, self.gtv.submit):    # blur fires on the next canvas click:
            ev(self.on_organ, [key, self.organ, self.gtv, self.sl], self.out, api_name=False,  # no overlay over the canvas
               show_progress="hidden")
        self.b_api_organ = gr.Button(visible=False)
        self.b_api_organ.click(self.on_organ, [key, self.organ, self.gtv, self.sl], self.out, api_name=f"{sk}_organ")
        self.sl.change(self.on_slice, [key, self.sl, self.organ, self.gtv], [key, self.canvas, self.info], api_name=False,
                       trigger_mode="always_last", show_progress="hidden")
        cin = [key, self.sl, self.organ, self.gtv, self.mode]
        self.canvas.select(self.on_select, cin, [key, self.canvas, self.info, self.sl, self.plane], api_name=False)
        self.plane.input(self.on_plane, [key, self.plane, self.sl, self.organ, self.gtv], [key, self.canvas, self.info, self.psl],
                         api_name=f"{sk}_plane")
        self.psl.change(self.on_pslice, [key, self.psl, self.sl, self.organ, self.gtv], [key, self.canvas, self.info],
                        api_name=False, trigger_mode="always_last", show_progress="hidden")
        self.b_api.click(self.on_api_click, cin + [self.cx, self.cy], [key, self.canvas, self.info], api_name=f"{sk}_click")
        self.csize.change(self.on_csize, [key, self.csize, self.sl, self.organ, self.gtv], [key, self.canvas, self.info],
                          api_name=False, trigger_mode="always_last", show_progress="hidden")
        self.b_undo.click(self.on_undo, [key, self.sl, self.organ, self.gtv], [key, self.canvas, self.info], api_name=False)
        self.b_clear.click(self.on_clear, [key, self.sl, self.organ, self.gtv], [key, self.canvas, self.info], api_name=False)

    # -- state helpers
    def st(self, S):
        return S.get(self.sk)

    def on_csize(self, k, r, z, organ, gtv):
        """'Click size': redraw the current canvas with the new marker radius (no prediction re-run)."""
        k, S = session(k)
        S[self.sk + "_r"] = int(r or CLICK_R)
        if self.vol(S) is None:
            return k, self.gr.update(), self.gr.update()
        cv, info = self.view(S, int(z) - 1, organ, gtv)
        return k, cv, info

    def vol(self, S):
        P = self.st(S)
        return P["vols"][P["cur"]] if P and P.get("cur") in P["vols"] else None

    @staticmethod
    def clicked_slices(P, name, text):
        """Slices of volume ``name`` where organ ``text`` has >= 1 positive click (ascending)."""
        return sorted(z for (n, t, z), pts in P["clicks"].items() if n == name and t == text and any(l for _, _, l in pts))

    @staticmethod
    def gt_vals(gtv):
        try:
            return [int(x) for x in str(gtv or "").replace(";", ",").split(",") if x.strip()]
        except ValueError:
            return []

    def gt_mask(self, v, gtv):
        vals = self.gt_vals(gtv)
        return np.isin(v.labels, vals) if v is not None and v.labels is not None and vals else None

    def view(self, S, z, organ, gtv):
        gr = self.gr
        P, v = self.st(S), self.vol(S)
        if v is None:
            return None, "*upload a volume*"
        z = int(min(max(0, z), v.img.shape[0] - 1))
        text = (organ or "").strip()
        clicks = P["clicks"].get((P["cur"], text, z), [])
        res = P["res"].get((P["cur"], text, z))
        g = self.gt_mask(v, gtv)
        plane = P.get("plane", "axial")
        if plane != "axial":
            pred3 = None
            for (n_, t_, zz), r_ in P["res"].items():
                if n_ == P["cur"] and t_ == text and r_ is not None and r_[0] is not None:
                    pred3 = np.zeros(v.img.shape, bool) if pred3 is None else pred3
                    pred3[zz] = r_[0]
            n = v.img.shape[PLANE_AXIS[plane]]
            pi = int(min(max(0, P.get("pi", n // 2)), n - 1))
            cv, P["k"], P["rs"] = _plane_canvas(v.img, v.spacing, plane, pi, z, g, pred3, text)
            return cv, (f"`{P['cur']}` {plane} slice {pi + 1}/{n}; red line = axial slice {z + 1}/{v.img.shape[0]}"
                        + (f" — '{text}' (green = predictions of the clicked axial slices)" if text else "")
                        + " — click a row to go to that axial slice")
        gt = (text or "GT", g[z]) if g is not None else None
        cv, P["k"] = _canvas_pred(v.img[z], clicks, (text, res[0]) if res else None, gt, r=S.get(self.sk + "_r"))
        info = f"`{P['cur']}` slice {z + 1}/{v.img.shape[0]}"
        if not text:
            info += " — **type or pick the organ name first, then click on it**"
        elif res:
            info += f" — '{text}': {len(clicks)} click(s), {res[1]}, {res[2] * 1000:.0f} ms"
            if g is not None and g[z].any():
                info += f", slice Dice vs GT {_d2(g[z], res[0]):.3f}"
        else:
            info += f" — '{text}': click on the organ (positive) or the background (negative)"
        if text and self.sk == "tta":
            zs = self.clicked_slices(P, P["cur"], text)
            info += (f"  \nClicked slices for '{text}' (each one adds to its TTA vector): "
                     + (", ".join(str(zz + 1) for zz in zs) if zs else "none yet"))
        return cv, info

    def hint_of(self, S, gtv, organ=None):
        v = self.vol(S)
        if v is None:
            return ""
        P, text = self.st(S), (organ or "").strip()
        auto = bool(gtv) and P.get("auto", {}).get((P["cur"], text)) == gtv
        return f"{v.note}  \n" + self._gt_hint(v, gtv, text, auto)

    def _gt_hint(self, v, gtv, organ="", auto=False):
        g = self.gt_mask(v, gtv)
        if v.labels is None:
            return ""
        if g is None:
            vals = [int(x) for x in np.unique(v.labels) if x]
            return (f"GT label values in this volume: {', '.join(map(str, vals[:20]))}{' …' if len(vals) > 20 else ''} — "
                    + (f"type the value(s) of '{organ}'" if organ else "enter the organ's value(s) to see it"))
        zs = np.flatnonzero(g.any(axis=(1, 2)))
        if not len(zs):
            return "these GT values are not in this volume"
        return (f"**GT present on slices {zs[0] + 1}-{zs[-1] + 1} (middle {zs[len(zs) // 2] + 1})** — GT value(s) {gtv}"
                + (" (auto)" if auto else ""))

    def resolve_gtv(self, S, organ, typed=""):
        """GT value(s) for the current volume + organ: the user's own value for this pair if there is one, else the
        automatic one (``_auto_gt_values``, remembered for the '(auto)' tag), else what is typed (if it is not a value
        auto-filled or typed for another organ), else empty."""
        P, v = self.st(S), self.vol(S)
        if P is None or v is None:
            return typed or ""
        text = (organ or "").strip()
        man = P.setdefault("manual", {}).get((P["cur"], text))
        if man:
            return man
        vals = _auto_gt_values(text, v.labels, v.name)
        if vals:
            a = ", ".join(map(str, vals))
            P.setdefault("auto", {})[(P["cur"], text)] = a
            return a
        if typed and typed not in P.get("auto", {}).values() and typed not in P["manual"].values():
            P["manual"][(P["cur"], text)] = typed
            return typed
        return ""

    def full(self, k, S, z, organ, gtv, jump=False):
        gr = self.gr
        P, v = self.st(S), self.vol(S)
        if v is None:
            return (k, None, "*upload a volume*", gr.update(), "", gr.update(), gr.update(), gr.update(), gr.update(),
                    gr.update(visible=False))
        plane = P.setdefault("plane", "axial")
        if jump:
            g = self.gt_mask(v, gtv)
            if g is not None and g.any():
                zs = np.flatnonzero(g.any(axis=(1, 2)))
                z = int(zs[len(zs) // 2])
                if plane != "axial":
                    P["pi"] = _mid_along(g, plane, v.img.shape[PLANE_AXIS[plane]])
        z = int(min(max(0, z), v.img.shape[0] - 1))
        cv, info = self.view(S, z, organ, gtv)
        P["og"] = ((organ or "").strip(), gtv or "")                    # the blur that follows is a no-op
        return (k, cv, info, gr.update(maximum=v.img.shape[0], value=z + 1), self.hint_of(S, gtv, organ),
                gr.update(choices=list(P["vols"]), value=P["cur"]), gr.update(value=gtv or ""), gr.update(value=plane),
                self._psl_update(P, v), gr.update(visible=self._has_gt(v, gtv)))

    def _has_gt(self, v, gtv):
        g = self.gt_mask(v, gtv)
        return bool(g is not None and g.any())

    def on_gt_jump(self, which):
        """First / middle / last slice of the organ's GT (box values) in the current plane: axial -> the axial slider,
        coronal / sagittal -> the plane slider (their .change events re-render once, debounced)."""
        def fn(k, z, organ, gtv):
            k, S = session(k)
            P, v = self.st(S), self.vol(S)
            g = self.gt_mask(v, gtv) if v is not None else None
            plane = (P or {}).get("plane", "axial")
            i = gt_index(g, plane, which)
            if i is None:
                self.gr.Warning("load the GT and choose the organ (GT value(s)) first")
                return self.gr.update(), self.gr.update()
            if plane == "axial":
                return self.gr.update(value=i + 1), self.gr.update()
            P["pi"] = i
            return self.gr.update(), self.gr.update(value=i + 1)
        return fn

    def _psl_update(self, P, v):
        plane = P.get("plane", "axial")
        if plane == "axial":
            return self.gr.update()
        n = v.img.shape[PLANE_AXIS[plane]]
        return self.gr.update(maximum=n, value=int(min(max(0, P.get("pi", n // 2)), n - 1)) + 1,
                              label=f"{plane.capitalize()} slice")

    def on_plane(self, k, plane, z, organ, gtv):
        """View plane change: coronal / sagittal start at the middle of the organ's GT (or the volume centre)."""
        k, S = session(k)
        P, v = self.st(S), self.vol(S)
        if v is None:
            return k, None, "*upload a volume*", self.gr.update()
        P["plane"] = plane
        if plane != "axial":
            P["pi"] = _mid_along(self.gt_mask(v, gtv), plane, v.img.shape[PLANE_AXIS[plane]])
        cv, info = self.view(S, int(z) - 1, organ, gtv)
        return k, cv, info, self._psl_update(P, v)

    def on_pslice(self, k, i, z, organ, gtv):
        k, S = session(k)
        P, v = self.st(S), self.vol(S)
        if v is None or P.get("plane", "axial") == "axial":
            return k, self.gr.update(), self.gr.update()
        P["pi"] = int(i) - 1
        cv, info = self.view(S, int(z) - 1, organ, gtv)
        return k, cv, info

    # -- handlers
    def on_load(self, k, files, gtf, p, o, organ=None):
        gr = self.gr
        k, S = session(k)
        fs, gs = _paths(files), _paths(gtf)
        if not fs:
            S[self.sk] = None
            return self.full(k, S, 0, organ, "")
        if gs and len(gs) != len(fs):
            gr.Warning(f"{len(fs)} volume(s) but {len(gs)} GT file(s): GT ignored (they are matched by sorted name)")
            gs = []
        vols, paths = OrderedDict(), {}
        for i, f in enumerate(fs):
            try:
                v = E.load_volume(f, p, o, label_path=gs[i] if gs else None)
            except Exception as e:                                     # noqa: BLE001
                gr.Warning(f"could not read {os.path.basename(f)}: {e}")
                continue
            vols[v.name], paths[v.name] = v, (f, gs[i] if gs else None)
        old = S.get(self.sk) or {}
        P = {"vols": vols, "paths": paths, "cur": next(iter(vols), None), "clicks": {}, "res": {}}
        for kk in ("units",):                                          # accepted supports survive a re-upload
            if kk in old:
                P[kk] = old[kk]
        S[self.sk] = P
        v = self.vol(S)
        gtv = self.resolve_gtv(S, organ)                               # GT uploaded after the organ was chosen
        return self.full(k, S, (v.img.shape[0] // 2) if v is not None else 0, organ, gtv, jump=bool(gtv))

    def on_reprep(self, k, files, gtf, p, o, organ=None):
        """Preprocessing / orientation changed: re-load the uploaded volumes; clicks, masks and accepted supports were
        computed on the old intensities -> cleared (with a warning)."""
        k, S = session(k)
        P = self.st(S)
        if P and (any(P["clicks"].values()) or P.get("units")):
            self.gr.Warning("preprocessing changed: previous clicks, masks and accepted supports were cleared")
        if P:
            P.pop("units", None)
        return self.on_load(k, files, gtf, p, o, organ)

    def on_pick(self, k, name, organ, gtv, z):
        k, S = session(k)
        P = self.st(S)
        if P and name in P["vols"]:
            P["cur"] = name
            gtv = self.resolve_gtv(S, organ)
        return self.full(k, S, int(z) - 1, organ, gtv, jump=True)

    def on_organ(self, k, organ, gtv, z):
        """Organ / GT-value change. A blur with unchanged values (it fires when the user next clicks the canvas) returns
        no-op updates: re-sending the canvas there would replace the image under the click and swallow it.
        New organ: GT value(s) = the user's earlier value for it, else automatic (``_auto_gt_values``), else what is typed.
        Same organ, edited value: the user's value (overrides the automatic one; empty = back to automatic)."""
        k, S = session(k)
        P = self.st(S)
        text, gtv = (organ or "").strip(), (gtv or "").strip()
        if P is not None:
            if P.get("og") == (text, gtv):
                return (k, *(self.gr.update() for _ in range(len(self.out) - 1)))
            if self.vol(S) is not None:
                man = P.setdefault("manual", {})
                if P.get("og") is None or P["og"][0] != text:          # organ changed (or first organ)
                    gtv = self.resolve_gtv(S, text, gtv)
                elif gtv and gtv != P.get("auto", {}).get((P["cur"], text)):
                    man[(P["cur"], text)] = gtv                        # the user's own value wins
                else:
                    man.pop((P["cur"], text), None)
                    gtv = self.resolve_gtv(S, text)
        return self.full(k, S, int(z) - 1, organ, gtv, jump=True)

    def on_slice(self, k, z, organ, gtv):
        k, S = session(k)
        return (k, *self.view(S, int(z) - 1, organ, gtv))

    def add_click(self, S, z, x, y, positive, organ, gtv=None):
        P, v = self.st(S), self.vol(S)
        if v is None:
            return "upload a volume first"
        text = (organ or "").strip()
        if not text:
            return "type or pick the organ name first"
        h, w = v.img.shape[1:]
        if not (0 <= x < w and 0 <= y < h):
            return "click inside the image"
        key = (P["cur"], text, z)
        P["clicks"].setdefault(key, []).append((float(x), float(y), 1 if positive else 0))
        P.setdefault("gtv", {})[(P["cur"], text)] = gtv or ""
        return self.predict(S, key)

    def predict(self, S, key):
        P, v = self.st(S), self.vol(S)
        pts = P["clicks"].get(key, [])
        if not any(l for _, _, l in pts):
            P["res"].pop(key, None)
            return None if not pts else "add at least one positive click"
        try:
            m, src, t = engine().text_click(v.img[key[2]], key[1], [(x, y) for x, y, _ in pts], [l for _, _, l in pts])
        except (E.Busy, ValueError, RuntimeError) as e:
            pts.pop()
            return str(e)
        P["res"][key] = (m, src, t)
        return None

    def done(self, k, S, z, organ, gtv, msg):
        if msg:
            self.gr.Warning(msg)
        cv, info = self.view(S, z, organ, gtv)
        return (k, cv, (f"⚠ {msg}  \n" if msg else "") + info)

    def on_select(self, k, z, organ, gtv, mode, evt: gradio.SelectData):
        k, S = session(k)
        z = int(z) - 1
        P, v = self.st(S) or {}, self.vol(S)
        if v is not None and P.get("plane", "axial") != "axial":   # coronal / sagittal: select the axial slice of the row
            z = _plane_row_to_z(v.img.shape[0], evt.index[1], P.get("k", 1), P.get("rs", 1.0))
            P["plane"] = "axial"
            cv, info = self.view(S, z, organ, gtv)
            return (k, cv, f"jumped to axial slice {z + 1} (clicks work on axial slices)  \n" + info,
                    self.gr.update(value=z + 1), self.gr.update(value="axial"))
        kk = P.get("k", 1)
        x, y = evt.index[0] / kk - 0.5, evt.index[1] / kk - 0.5
        return (*self.done(k, S, z, organ, gtv, self.add_click(S, z, x, y, mode == "positive", organ, gtv)),
                self.gr.update(), self.gr.update())

    def on_api_click(self, k, z, organ, gtv, mode, x, y):
        k, S = session(k)
        z = int(z) - 1
        return self.done(k, S, z, organ, gtv, self.add_click(S, z, float(x), float(y), mode == "positive", organ, gtv))

    def on_undo(self, k, z, organ, gtv):
        k, S = session(k)
        z = int(z) - 1
        P, msg = self.st(S), None
        if P and P.get("cur"):
            key = (P["cur"], (organ or "").strip(), z)
            if P["clicks"].get(key):
                P["clicks"][key].pop()
                msg = self.predict(S, key)
        return self.done(k, S, z, organ, gtv, msg)

    def on_clear(self, k, z, organ, gtv):
        k, S = session(k)
        z = int(z) - 1
        P = self.st(S)
        if P and P.get("cur"):
            key = (P["cur"], (organ or "").strip(), z)
            P["clicks"].pop(key, None)
            P["res"].pop(key, None)
        return self.done(k, S, z, organ, gtv, None)


# ------------------------------------------------------------------------------------------------- Tab A
def tab_target(gr):
    gr.Markdown("""### Segment your own 3D volume with text + CMAS
1. **Steering pack**: build one from 1-5 annotated support volumes (paper protocol: the middle slice of each class per
support, an optimised click there (40 Adam steps), vectors at every candidate site, leave-one-support-out site search
incl. `decoder.i.block` when you give ≥ 3 supports, else `encoder.0.cross_attn`; alpha = mean rms(a) / mean
rms(V_c), one site and one alpha for all classes) — or load one (the paper's packs, or one you downloaded here).
2. **Target**: upload a volume (+ optional GT), pick the classes and run text-only and text + CMAS over every slice
(the one-pass detector path of Table 2: one detector call per slice and class, classes merged by pixel score).""")
    with gr.Accordion("Preprocessing", open=False):
        gr.Markdown(PREPROC_HELP)
    pre, ori, b_apply = _preproc_controls(gr)
    key = gr.State(None)
    TB = {}                                                            # pack sub-tab -> its pack + target components

    def target_block(m):
        """Pack summary + target volume / GT + classes + Run of one 'With a CMAS pack' sub-tab (each sub-tab has its own
        pack, target and results)."""
        c = {}
        c["pack_md"] = gr.Markdown("*no pack yet*")
        c["grid"] = gr.Dataframe(headers=["site", "alpha", "LOO Dice", "LOO gain", "supports up"], interactive=False,
                                 label="Site search (top 12 by leave-one-support-out gain)", visible=False)
        c["site_dd"] = gr.Dropdown([], label="Steering site (default: top of the leave-one-out ranking; pick another, or click "
                                             "a row of the table above, to switch the pack to it — no re-collection)",
                                   visible=False, allow_custom_value=True)
        c["pack_dl"] = gr.File(label="Download pack (.pt)", interactive=False)
        gr.Markdown(f"### Target volume ({MODE_LABEL[m]})")
        with gr.Row():
            c["t_img"] = gr.File(label="Target volume (NIfTI / npz)", file_types=[".nii", ".gz", ".npz"])
            c["t_gt"] = gr.File(label="Optional GT label map (for Dice; npz with 'gts' needs none)",
                                file_types=[".nii", ".gz", ".npz"])
        c["gtmap"] = gr.Textbox("", label="GT label ids differ from the class ids? 'class id: GT value(s)' per line (e.g. "
                                          "'2: 1' = MSD spleen label 1 is RAOS class 2 Spleen)")
        c["gt_note"] = gr.Markdown()
        c["gt_tab"] = gr.Dataframe(headers=GT_HEADERS, interactive=False,
                                   label="Labels in the target GT (slices = axial slider; click a row to see it in 'Slices')")
        c["organs"] = gr.CheckboxGroup([], label="Classes to segment (all classes of a pack = the paper's setting; fewer = faster)")
        with gr.Row():
            c["anyway"] = gr.Checkbox(False, label="steer anyway (if the search found no gain)")
            c["b_run"] = gr.Button("Run text-only and text + CMAS", variant="primary")
        TB[m] = c
        return c

    with gr.Tab("With a CMAS pack (from supports or the paper)") as tab_pack:
        with gr.Tab("Build from label maps") as st_lab:
            with gr.Row():
                with gr.Column():
                    s_img = _file_list(gr, "Support volumes (1-5; NIfTI or npz with imgs, gts, spacing)")
                with gr.Column():
                    s_lab = _file_list(gr, "Support label maps (NIfTI / npz; paired by sorted file name; not needed for "
                                           "npz with 'gts')", "label map", partner=s_img)
            s_info = gr.Markdown()
            s_tab = gr.Dataframe(headers=SUPPORT_HEADERS, interactive=False, label="Labels in the support label maps")
            cls = gr.Textbox("16: Left head of femur", lines=2, label="Classes: 'label value(s): organ name' per line "
                                                                        "(the name is the text prompt; '1,2: kidney' merges labels)")
            _support_viewer(gr, key, s_img, s_lab, pre, ori, cls, "tsup")
            with gr.Row():
                s_slices = gr.Radio(list(SLICE_CHOICES), value=list(SLICE_CHOICES)[0], scale=3,
                                    label="Slices per class for the vector (class vector = mean over all (volume, slice) "
                                          "pairs; leave-one-VOLUME-out search)")
                s_long = gr.Checkbox(False, label=f"I accept a long build (> {LONG_BUILD_S // 60} min)", scale=1)
            b_build = gr.Button("Build CMAS pack", variant="primary")
            target_block("labelmaps")
        with gr.Tab("Build from clicks (no masks)") as st_clk:
            gr.Markdown(CLICK_BUILD_HELP)
            cb = ClickPanel(gr, key, pre, ori, "cbuild", "cb_slice", "GT label value(s) of this organ (optional)", b_apply)
            with gr.Row():
                b_cacc = gr.Button("Accept this slice as a support", variant="primary")
                b_crem = gr.Button("Remove the selected support")
                b_ctgt = gr.Button("Use the current volume as the target (below)")
            c_note = gr.Markdown()
            c_gal = gr.Gallery(label="Accepted supports (click one to select it)", columns=5, height="auto",
                               object_fit="contain", preview=False)
            c_from = gr.Radio(["optimised click (paper)", "your clicks as given (no optimisation)"],
                              value="optimised click (paper)", label="Vector from",
                              info="optimised: 40 Adam steps on top of a seeded click inside your accepted mask (the paper); "
                                   "as given: act(text + all your clicks on the slice) − act(text), no optimisation")
            b_cbuild = gr.Button("Build CMAS pack from the accepted supports", variant="primary")
            target_block("clicks")
        with gr.Tab("Load a pack") as st_load:
            with gr.Row():
                preset = gr.Dropdown(["(none)"] + list(E.PRESETS), value="(none)", label="Paper pack (5 annotated support volumes)")
                p_file = gr.File(label="… or a pack .pt downloaded from this demo", file_types=[".pt"])
            b_load = gr.Button("Load pack")
            target_block("load")
    with gr.Tab("Clicked slices (test-time adaptation)") as tab_tta:
        gr.Markdown(TTA_HELP)
        tp = ClickPanel(gr, key, pre, ori, "tta", "tta_slice", "GT label value(s) of this organ (optional: jump + Dice)",
                        b_apply)
        with gr.Row():
            tta_site = gr.Dropdown(_tta_choices(None), value=TTA_PRESETS[0], scale=3, allow_custom_value=True,
                                   label="Pack for site and alpha (the per-case vector is new; the pack only sets where / how "
                                         "strongly it is added; packs built or loaded in 'With a CMAS pack' appear here)")
            tta_up = gr.File(label="… or upload a pack (.pt)", file_types=[".pt"], scale=2, height=130)
        with gr.Row():
            tta_vc = gr.Checkbox(False, scale=3, label="also add the pack's class vector for this organ (if the pack has a "
                                                       "class of the same name): v = mean(case vector, pack V_c)")
            b_tta = gr.Button("Run text-only and text + TTA on this volume", variant="primary", scale=2)
        tta_md = gr.Markdown()
    run_md = gr.Markdown()
    with gr.Row():
        pp_mode = gr.Radio(list(E.PP_CHOICES), value=E.PP_NONE, scale=4,
                           label="Post-processing of the predicted masks (per class, both arms identically, applied after the "
                                 "run: switch without re-running; 3D view, slices, Dice and downloads follow)",
                           info="largest 3D component = 26-connected; along z = keep the longest run of consecutive slices "
                                "containing the class (drops isolated slices; all 2D parts of the kept slices)")
        pp_n = gr.Number(100, precision=0, minimum=0, label="N (voxels) for 'remove components < N voxels'", scale=1)
    with gr.Tabs() as vtabs:
        with gr.Tab("3D view", id="v3d"):
            plot = gr.Plot(show_label=False, elem_id="tgt_plot3d", elem_classes=["cmas-3d"])
            view_controls(gr, "tgt_plot3d")
        with gr.Tab("Slices", id="vsl"):
            with gr.Row():
                plane = gr.Radio(["axial", "coronal", "sagittal"], value="axial", label="Slice plane", scale=1)
                view_org = gr.Dropdown([], multiselect=True, label="Organs shown", scale=3)
            sl = slice_slider(gr, label="Slice", elem_id="tgt_slice")
            slice_steppers(gr, sl, "tgt_slice")
            _, res_gtb = gt_buttons(gr)
            gal = gr.Gallery(elem_classes=["cmas-fit"], label="ground truth | text-only | text + CMAS (before a run: the GT only)", columns=3,
                             height="auto", object_fit="contain", preview=False)
    table = gr.Dataframe(headers=["organ", "GT voxels", "text-only Dice", "text + CMAS Dice", "Δ"], interactive=False,
                         label="3D Dice per organ")
    dl = gr.File(file_count="multiple", label="Predicted label volumes (NIfTI + npz)", interactive=False)

    # ---- handlers
    # The results block below the two modes ('With a CMAS pack' = "cmas", 'Clicked slices (TTA)' = "tta") is shared by
    # both: each mode keeps its own last run (S["runs"][mode]) and the outputs that showed it (S["snaps"][mode]);
    # switching modes shows that mode's results (or nothing / the target-GT preview). S["run"] = current mode's run.
    # Modes = the sub-tabs of 'With a CMAS pack' ("labelmaps", "clicks", "load") and "tta". Each pack sub-tab has its
    # own pack, target, GT preview and results (T(S, m)); the results block below is shared and shows the current mode's.
    def mode_of(S):
        return S.setdefault("mode", "labelmaps")

    def T(S, m):
        return S.setdefault("T", {}).setdefault(m, {})

    def cmas_run(S, m):
        return S.setdefault("runs", {}).get(m)

    def viewer(S):
        m = mode_of(S)
        return S.get("run") or (T(S, m).get("preview") if m in PACK_MODES else None)

    def on_mode(k, mode):
        k, S = session(k)
        S["mode"] = mode
        S["run"] = S.setdefault("runs", {}).get(mode)
        snap = S.setdefault("snaps", {}).get(mode)
        if snap is not None and S["run"] is not None:
            return (k, *snap)
        if S["run"] is not None and "raw" in S["run"]:                 # snapshot dropped (post-processing changed)
            return (k, *render_run(S, S["run"]))
        empty = (k, f"*no results yet for '{MODE_LABEL[mode]}'*", None, gr.update(choices=[], value=[]),
                 gr.update(value="axial"), gr.update(), [], [], None)
        R = T(S, mode).get("preview") if mode in PACK_MODES else None
        if R is None:
            return empty
        ext = class_extents(R["vols"]["gt"]) if R["vols"].get("gt") is not None else {}
        first = next(iter(sorted(ext)), None)
        z = ext[first][2] if first is not None else R["vol"].img.shape[0] // 2
        show = [first] if first is not None else []
        return (k, f"*no results yet for '{MODE_LABEL[mode]}'; preview of the target GT `{R['vol'].name}`*", None,
                gr.update(choices=org_choices(S, R), value=[str(c) for c in show]), gr.update(value="axial"),
                gr.update(maximum=R["vol"].img.shape[0], value=z + 1), _gallery(R, show, "axial", z), [], None)

    def org_choices(S, R):
        names = R["names"]
        cs = sorted(set(R.get("sel", [])) | set(class_extents(R["vols"]["gt"]) if R["vols"].get("gt") is not None else []))
        return [(f"{c}: {names.get(c, 'class ' + str(c))}", str(c)) for c in cs]

    def resolve_gm(St, pack, vol, gm):
        """(GT-id mapping to use, automatic?): the user's text if they typed one (anything but the last automatic
        mapping), else for a by-name pack (built from clicks) the mapping by class name, else ''. St = the sub-tab state."""
        gm = (gm or "").strip()
        if gm and gm != St.get("gm_auto"):
            return gm, False
        a = _auto_name_map(pack, vol.labels if vol is not None else None, vol.name if vol is not None else "")
        St["gm_auto"] = a or None
        return a, bool(a)

    def on_target(k, f, fg, p, o, gm, m):
        """Target / GT upload, GT-id mapping or pack change of sub-tab m: its GT label table + a GT-only slice preview
        (shown in the results block only while m is the current mode)."""
        k, S = session(k)
        St = T(S, m)
        none = (k, "", [], gr.update(), gr.update(), gr.update(), gr.update())
        if not f:
            St["preview"] = St["tvol"] = None
            return none
        fk = (tuple(_paths(f)), tuple(_paths(fg)), p, o)
        if St.get("tvol") is None or St["tvol"][0] != fk:
            try:
                vol = E.load_volume(_paths(f)[0], p, o, label_path=_paths(fg)[0] if fg else None)
            except Exception as e:                                     # noqa: BLE001
                gr.Warning(f"could not read the target / GT: {e}")
                return none
            if cmas_run(S, m) is not None and St.get("tvol") is not None and St["tvol"][0][:2] == fk[:2]:
                gr.Warning("preprocessing changed: the previous run results were cleared (run again)")
            St["tvol"] = (fk, vol)                                     # a new target / preprocessing invalidates the last run
            S.setdefault("runs", {}).pop(m, None)
            S.setdefault("snaps", {}).pop(m, None)
            if mode_of(S) == m:
                S["run"] = None
        vol = St["tvol"][1]
        pack = St.get("pack")
        gm, gm_auto = resolve_gm(St, pack, vol, gm)
        St["_gm_out"] = St["gm"] = gm
        if vol.labels is None:                                         # GT is optional: show the slices anyway
            R = {"vol": vol, "vols": {"gt": None}, "sel": [], "dice": None, "names": dict(pack["names"]) if pack else {},
                 "meshes": {}, "id": uuid.uuid4().hex[:6]}
            St["preview"] = R
            nog = f"`{vol.name}`: {vol.note}  \n*no GT (optional: it adds Dice, outlines and this table)*"
            if cmas_run(S, m) is not None or mode_of(S) != m:
                return (k, nog, [], *none[3:])
            z = vol.img.shape[0] // 2
            return (k, nog, [], gr.update(choices=[], value=[]),
                    gr.update(value="axial"), gr.update(maximum=vol.img.shape[0], value=z + 1), _gallery(R, [], "axial", z))
        try:
            gt = _gt_for(pack, vol.labels, gm)
            rows, note = gt_summary(vol.labels, vol.spacing, pack, gm)
            note = f"`{vol.name}`: {vol.note}  \n" + note
            if gm_auto:
                note += f"  \nGT-id mapping by class name: `{gm.replace(chr(10), '; ')}` (auto; edit the field to override)"
            elif _by_name(pack) and not gm:
                note += ("  \nThis pack's class ids are not GT label values and no class name matched the GT: type "
                         "'class id: GT value(s)' in the GT-id mapping field")
        except ValueError as e:
            gr.Warning(f"GT-id mapping ignored: {e}")
            gt = _gt_for(pack, vol.labels, "")
            rows, note = gt_summary(vol.labels, vol.spacing, pack, "")
        names = dict(pack["names"]) if pack else {}
        R = {"vol": vol, "vols": {"gt": gt}, "sel": [], "dice": None, "names": names, "meshes": {}, "id": uuid.uuid4().hex[:6]}
        St["preview"] = R
        if mode_of(S) != m:                                            # another mode's results are shown: leave them
            return (k, note, rows, *none[3:])
        if cmas_run(S, m) is not None:                                 # keep the run's viewer, refresh its choices
            return (k, note, rows, gr.update(choices=org_choices(S, cmas_run(S, m))), *none[4:])
        ext = class_extents(gt)
        first = next((c for c in sorted(ext) if pack and c in pack["vectors"]), next(iter(sorted(ext)), None))
        if first is None:
            return (k, note, rows, *none[3:])
        z = ext[first][2]
        return (k, note, rows, gr.update(choices=org_choices(S, R), value=[str(first)]), gr.update(value="axial"),
                gr.update(maximum=vol.img.shape[0], value=z + 1), _gallery(R, [first], "axial", z))

    def gt_middle(R, org, plane_):
        """Middle slice (plane index) of the GT of the shown organs, or None without GT."""
        g = R["vols"].get("gt")
        if g is None or not org:
            return None
        ax = PLANE_AXIS[plane_]
        other = tuple(i for i in range(3) if i != ax)
        zs = np.flatnonzero(np.isin(g, org).any(axis=other))
        return int(zs[len(zs) // 2]) if len(zs) else None

    def on_gt_row(k, plane_, evt: gr.SelectData):
        k, S = session(k)
        R = viewer(S)
        if R is None or R["vols"].get("gt") is None or mode_of(S) not in PACK_MODES:
            return gr.update(), gr.update(), gr.update(), gr.update()
        vol = R["vol"]
        v = int(evt.row_value[0])
        St = T(S, mode_of(S))
        mp = _class_map(St.get("pack"), int(vol.labels.max()), St.get("gm", ""))
        c = mp.get(v, 0) if mp is not None else v
        if not c:
            gr.Warning(f"GT label {v} is not mapped to a class (GT-id mapping field)")
            return gr.update(), gr.update(), gr.update(), gr.update()
        i = gt_middle(R, [c], plane_)
        i = n_slices(vol.img, plane_) // 2 if i is None else i
        return (gr.update(choices=org_choices(S, R), value=[str(c)]),
                gr.update(maximum=n_slices(vol.img, plane_), value=i + 1), _gallery(R, [c], plane_, i), gr.Tabs(selected="vsl"))

    def on_build(k, imgs, labs, p, o, text, slices_label=None, long_ok=False, progress=gr.Progress()):
        k, S = session(k)
        slices = SLICE_CHOICES.get(slices_label, "middle")
        try:
            classes = E.parse_classes(text)
            vols = _pair_supports(imgs, labs, p, o)
            n = engine().count_pairs(vols, classes, slices)
            t = engine().estimate_build_s(n, len(vols))
            if t > LONG_BUILD_S and not long_ok:
                gr.Warning(f"{n} pairs ≈ {t / 60:.0f} min: tick 'I accept a long build' (or use fewer slices / classes)")
                return k, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
            pack, g = engine().build_pack(vols, classes, "cmas_text", progress=progress, slices=slices)
        except (E.Busy, ValueError, RuntimeError) as e:
            gr.Warning(f"pack not built: {e}")
            return k, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        pack["label_values"] = {c: v for c, v, _ in classes}
        pack["modality"] = p
        pack["origin"] = "labelmaps"
        S["pack"] = T(S, "labelmaps")["pack"] = pack
        f = E.save_pack(pack, os.path.join(S["dir"], f"cmas_pack_{time.strftime('%H%M%S')}.pt"))
        ch = _organ_choices(pack)
        return (k, _pack_md(pack, g), gr.update(value=_grid_rows(g), visible=g is not None), f,
                gr.update(choices=ch, value=[c for _, c in ch]), _site_dd_update(gr, pack))

    def on_load(k, pre_name, f):
        k, S = session(k)
        try:
            if f:
                pack = E.load_pack(_paths(f)[0])
            elif pre_name in E.PRESETS:
                pack = E.load_pack(pre_name, "cmas_text")
            else:
                raise ValueError("pick a paper pack or upload a .pt")
            if pack["kind"] not in (None, "cmas_text"):
                raise ValueError(f"this is a '{pack['kind']}' pack; Tab 'Annotate with clicks' uses those")
        except (ValueError, KeyError, OSError) as e:
            gr.Warning(str(e))
            return k, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        pack["origin"] = "load"
        S["pack"] = T(S, "load")["pack"] = pack
        ch = _organ_choices(pack)
        return (k, _pack_md(pack), gr.update(value=[], visible=False), None,
                gr.update(choices=ch, value=[c for _, c in ch]), _site_dd_update(gr, pack))

    def estimate(k, f, sel, m):
        k, S = session(k)
        if mode_of(S) != m:                                            # another mode's results are shown: leave them
            return k, gr.update()
        if not f:
            return k, ""
        depth = E.volume_depth(_paths(f)[0])
        n = len(sel or [])
        if depth is None or not n:
            return k, f"{n} class(es) selected"
        s = engine().estimate_s(depth, n)
        return k, (f"Estimate: {depth} slices × {n} class(es) × 2 runs = {2 * depth * n} detector calls ≈ **{s / 60:.1f} min** "
                   f"(~{engine().t_detect * 1000:.0f} ms per call + {E.ARM_OVERHEAD_S:.0f} s per run on the RTX 5090; "
                   f"{engine().status()}). All 19 RAOS classes on a 141-slice volume took 6 min.")

    def on_run(k, f, fg, sel, p, o, anyway_, gm, m, progress=gr.Progress()):
        k, S = session(k)
        St = T(S, m)
        St["gm"] = gm
        pack = St.get("pack")
        keep = (k, *(gr.update() for _ in range(8)))
        sel = [int(c) for c in (sel or [])]
        msg = (f"no pack in this sub-tab yet ({MODE_LABEL[m]}): build or load one here first" if pack is None else
               "upload a target volume" if not f else "select at least one class to segment" if not sel else None)
        if msg:
            gr.Warning(msg)
            return keep
        try:
            vol = E.load_volume(_paths(f)[0], p, o, label_path=_paths(fg)[0] if fg else None)
        except Exception as e:                                         # noqa: BLE001
            gr.Warning(f"could not read the target / GT: {e}")
            return keep
        gm, _ = resolve_gm(St, pack, vol, gm)                         # by-name packs: mapping by class name
        St["gm"] = gm
        try:
            gt = _gt_for(pack, vol.labels, gm)
        except ValueError as e:
            gr.Warning(f"GT-id mapping ignored: {e}")
            gt = _gt_for(pack, vol.labels, "")
        t0 = time.time()
        try:
            segs, times = engine().run_volume(vol, {c: pack["names"][c] for c in sel}, pack,
                                              steer=pack.get("steer", True) or anyway_, progress=progress)
        except (E.Busy, RuntimeError) as e:
            gr.Warning(str(e))
            return keep
        wall = time.time() - t0
        vols = {"gt": gt, "text": segs["text"], "cmas": segs["cmas"]}
        steered = pack.get("steer", True) or anyway_
        extra = (f"CMAS site `{pack['target']}`, alpha {pack['alpha']:.3f}"
                 + ("" if steered else " — NOT applied (protocol: no LOO gain)"))
        return finish(k, S, vol, vols, segs, times, wall, sel, dict(pack["names"]), extra, "CMAS", mode=m)

    def finish(k, S, vol, vols, segs, times, wall, sel, names, extra, arm2, mode=None):
        """Shared tail of the CMAS and TTA runs: keeps the raw outputs, then render_run (post-processing, Dice,
        downloads, viewer state and outputs)."""
        meth = tuple((a, (f"text + {arm2}" if a == "cmas" else t), col) for a, t, col in METHODS)
        mode = "tta" if arm2 == "TTA" else mode
        pk = T(S, mode).get("pack") or {} if mode in PACK_MODES else {}
        se = pk.get("search") or {}
        if mode == "labelmaps":
            label = (f"{MODE_LABEL[mode]} ({se.get('n_supports', '?')} supports, "
                     f"{ {'middle': 'middle slices', 'three': '3 slices per class', 'all': 'all slices'}.get(se.get('slices'), 'middle slices') })")
        elif mode == "clicks":
            label = f"{MODE_LABEL[mode]} ({se.get('n_supports', '?')} clicked slices)"
        elif mode == "load":
            label = f"{MODE_LABEL[mode]} ({pk.get('source', '?')})"
        else:
            label = MODE_LABEL[mode]
        gt = vols.get("gt")
        raw_dice = None
        if gt is not None:
            raw_dice = {arm: {c: d["dice"] for c, d in E.dice3d(gt, segs[arm], sel).items()} for arm in ("text", "cmas")}
        S["run"] = {"vol": vol, "sel": sel, "names": names, "id": uuid.uuid4().hex[:6], "methods": meth, "mode": mode,
                    "raw": {"segs": {a: segs[a] for a in ("text", "cmas")}, "gt": gt, "dice": raw_dice},
                    "ctx": {"label": label, "times": times, "wall": wall, "extra": extra, "arm2": arm2}}
        S["mode"] = mode                                               # a run shows its own mode's results
        S.setdefault("runs", {})[mode] = S["run"]
        return (k, *render_run(S, S["run"]))

    def render_run(S, R, keep_view=None):
        """Applies the session's post-processing (S["pp"]) to the raw outputs of run R (both arms identically) and
        builds the results outputs; Dice raw vs post-processed side by side when the GT is there.
        keep_view (organs, plane, slice) = re-render keeping the user's view (switching the post-processing)."""
        ppm, ppn = S.get("pp", (E.PP_NONE, 100))
        vol, sel, names, ctx = R["vol"], R["sel"], R["names"], R["ctx"]
        arm2, times = ctx["arm2"], ctx["times"]
        segs = {a: E.postprocess(R["raw"]["segs"][a], sel, ppm, ppn) for a in ("text", "cmas")}
        gt = R["raw"]["gt"]
        R["vols"] = {"gt": gt, "text": segs["text"], "cmas": segs["cmas"]}
        R["meshes"] = {}
        R["pp"] = (ppm, ppn)
        on = ppm != E.PP_NONE
        R["dice"] = R["raw"]["dice"]
        if gt is not None and on:
            R["dice"] = {arm: {c: d["dice"] for c, d in E.dice3d(gt, segs[arm], sel).items()} for arm in ("text", "cmas")}
        ppl = E.pp_label(ppm, ppn)
        suf = "" if not on else "_pp_" + {E.PP_LCC3D: "lcc3d", E.PP_ZRUN: "zrun", E.PP_SMALL: f"min{int(ppn)}"}[ppm]
        files = []
        for arm in ("text", "cmas"):
            files += E.save_labels(vol, segs[arm], os.path.join(
                S["dir"], f"{vol.name}_{'text_only' if arm == 'text' else 'text_' + arm2.lower()}{suf}"))
        rows = _dice_rows(R)
        md = (f"### Results: {ctx['label']} on `{vol.name}` — post-processing: {ppl}\n`{vol.name}` "
              f"{vol.img.shape[2]}×{vol.img.shape[1]}×{vol.img.shape[0]} voxels, spacing "
              f"{vol.spacing[0]:.2f}×{vol.spacing[1]:.2f}×{vol.spacing[2]:.2f} mm ({vol.note}). "
              f"**Time: text-only {times['text']:.0f} s, text + {arm2} {times['cmas']:.0f} s, total {ctx['wall']:.0f} s** "
              f"({2 * len(sel) * vol.img.shape[0]} detector calls). {ctx['extra']}  \nLabels in the downloads: "
              + ", ".join(f"{c} = {names.get(c, c)}" for c in sel))
        if R["dice"]:
            pr = [r for r in rows if isinstance(r[1], int)]
            if pr:
                md += (f"  \nMean 3D Dice over the selected classes present in the GT ({ppl}): text-only "
                       f"**{np.mean([r[2] for r in pr]):.3f}**, text + {arm2} **{np.mean([r[3] for r in pr]):.3f}**")
                if on:
                    md += (f"; raw (no post-processing): text-only {np.mean([r[5] for r in pr]):.3f}, "
                           f"text + {arm2} {np.mean([r[6] for r in pr]):.3f}")
                md += " (Dice column 'text + CMAS' = this arm)" if arm2 != "CMAS" else ""
        heads = ["organ", "GT voxels", "text-only Dice", f"text + {arm2} Dice", "Δ"]
        if on:
            heads += ["text-only raw", f"text + {arm2} raw", "Δ raw"]
        table_v = gr.update(value={"headers": heads, "data": [r[:len(heads)] for r in rows]} if rows else [],
                            headers=heads)
        if keep_view is not None:
            show, plane_, i = keep_view
        else:
            show, plane_ = sel[:6], "axial"
            i = best_slice(R["vols"], show, "axial")
        out = (md, _figure(R, show), gr.update(choices=[(f"{c}: {names.get(c, c)}", str(c)) for c in sel],
                                               value=[str(c) for c in show]),
               gr.update(value=plane_), gr.update(maximum=n_slices(vol.img, plane_), value=i + 1),
               _gallery(R, show, plane_, i), table_v, files)
        S.setdefault("snaps", {})[R["mode"]] = out
        return out

    def on_pp(k, ppm, ppn, org, plane_, i):
        """Post-processing switched: re-render the current run from its raw outputs (no re-run), keeping the view."""
        k, S = session(k)
        S["pp"] = (ppm or E.PP_NONE, int(ppn or 0))
        for m, Rm in (S.get("runs") or {}).items():                       # other modes' snapshots are stale now
            if Rm is not S.get("run"):
                S.setdefault("snaps", {}).pop(m, None)
        R = S.get("run")
        if R is None or "raw" not in R:
            return (k, *(gr.update() for _ in range(8)))
        show = [int(c) for c in (org or []) if str(c).lstrip("-").isdigit() and int(c) in R["sel"]] or R["sel"][:6]
        try:
            i = max(0, min(int(i) - 1, n_slices(R["vol"].img, plane_ or "axial") - 1))
        except (TypeError, ValueError):
            i = 0
        return (k, *render_run(S, R, (show, plane_ or "axial", i)))

    def on_view(k, org, plane_):
        k, S = session(k)
        R = viewer(S)
        if R is None:
            return gr.update(), [], None
        org = [int(c) for c in (org or [])]
        i = gt_middle(R, org, plane_)                                  # picked organ: the middle of its GT if given
        i = _best(R, org, plane_) if i is None else i
        fig = _figure(R, org) if S.get("run") is not None else gr.update()
        return gr.update(maximum=n_slices(R["vol"].img, plane_), value=i + 1), _gallery(R, org, plane_, i), fig

    def on_plane(k, org, plane_):
        k, S = session(k)
        R = viewer(S)
        if R is None:
            return gr.update(), []
        org = [int(c) for c in (org or [])]
        i = gt_middle(R, org, plane_)
        i = _best(R, org, plane_) if i is None else i
        return gr.update(maximum=n_slices(R["vol"].img, plane_), value=i + 1), _gallery(R, org, plane_, i)

    def on_slice(k, org, plane_, i):
        k, S = session(k)
        R = viewer(S)
        return _gallery(R, [int(c) for c in (org or [])], plane_, int(i) - 1) if R else []

    # ---- build from clicks
    def units_view(S):
        P = S.get("cbuild") or {}
        U = P.get("units", [])
        items = [(render_panel(u["img"], [(u["text"], u["mask"])], GREEN, min_side=220),
                  f"#{i + 1} {u['volume'][-22:]} slice {u['z'] + 1}: {u['text']} ({u['n']} clicks; {u['src'].split(' (')[0]})")
                 for i, u in enumerate(U)]
        notes = [f"**{len(U)} support(s)** accepted" + (" — aim for 3-5 (≥ 3 enables the site search)" if len(U) < 3 else "")]
        texts = sorted({u["text"] for u in U})
        if len(texts) > 1:
            notes.append(f"⚠ different organ names ({', '.join(texts)}): one pack = one organ; the build uses the most common name")
        for i, u in enumerate(U):
            for j in range(i):
                w = U[j]
                if w["volume"] == u["volume"] and abs(w["z"] - u["z"]) <= 3:
                    notes.append(f"⚠ supports #{j + 1} and #{i + 1} are {abs(w['z'] - u['z'])} slice(s) apart in the same volume: "
                                 "neighbouring slices are highly correlated, spread them out")
        return items, "  \n".join(notes)

    def on_cacc(k, z, organ):
        k, S = session(k)
        P, v = S.get("cbuild"), cb.vol(S)
        text, z = (organ or "").strip(), int(z) - 1
        res = P["res"].get((P["cur"], text, z)) if P and v is not None else None
        if res is None or not res[0].any():
            gr.Warning("no mask on this slice yet: type the organ name and click on it first")
            return (k, *units_view(S))
        P.setdefault("units", []).append({"img": v.img[z].copy(), "mask": res[0].copy(), "volume": P["cur"], "z": z,
                                          "text": text, "n": len(P["clicks"].get((P["cur"], text, z), [])),
                                          "clicks": list(P["clicks"].get((P["cur"], text, z), [])), "src": res[1]})
        return (k, *units_view(S))

    def on_csel(k, evt: gr.SelectData):
        k, S = session(k)
        S["cbuild_sel"] = evt.index
        return k

    def on_crem(k):
        k, S = session(k)
        U = (S.get("cbuild") or {}).get("units", [])
        i = S.get("cbuild_sel")
        if i is None or not (0 <= i < len(U)):
            gr.Warning("click a support in the gallery first")
        else:
            U.pop(i)
            S["cbuild_sel"] = None
        return (k, *units_view(S))

    def on_cbuild(k, organ, vec_from=None, progress=gr.Progress()):
        k, S = session(k)
        keep = (k, gr.update(), gr.update(), gr.update(), gr.update(), gr.update())
        U = (S.get("cbuild") or {}).get("units", [])
        if not U:
            gr.Warning("accept at least one clicked slice as a support first")
            return keep
        texts = [u["text"] for u in U]
        name = max(set(texts), key=texts.count)
        try:
            pack, g = engine().build_pack_from_units(U, name, progress=progress,
                                                     optimise=not (vec_from or "").startswith("your clicks"))
        except (E.Busy, ValueError, RuntimeError) as e:
            gr.Warning(f"pack not built: {e}")
            return keep
        for prow in (pack.get("search") or {}).get("pairs", []):          # support index -> its volume / slice
            u = U[int(prow["support"][1:]) - 1]
            prow["slice"], prow["support"] = u["z"] + 1, f"{prow['support']} ({u['volume'][-18:]})"
        pack["source"] = f"built from {len(U)} clicked slice(s), no masks"
        pack["origin"] = "clicks"
        S["pack"] = T(S, "clicks")["pack"] = pack
        f = E.save_pack(pack, os.path.join(S["dir"], f"cmas_pack_clicks_{time.strftime('%H%M%S')}.pt"))
        ch = _organ_choices(pack)
        md = _pack_md(pack, g)
        return (k, md, gr.update(value=_grid_rows(g), visible=g is not None), f, gr.update(choices=ch, value=[c for _, c in ch]), _site_dd_update(gr, pack))

    def on_ctgt(k):
        k, S = session(k)
        P = S.get("cbuild")
        if not P or not P.get("cur"):
            gr.Warning("upload a volume first")
            return gr.update(), gr.update()
        img_p, gt_p = P["paths"][P["cur"]]
        return gr.update(value=img_p), gr.update(value=gt_p)

    # ---- clicked slices (TTA)
    def tta_refresh(k, cur=None):
        """TTA pack dropdown: paper packs + this session's sub-tab packs + upload + none (keeps the choice if valid)."""
        k, S = session(k)
        ch = _tta_choices(S)
        vals = [v for _, v in ch]
        return gr.update(choices=ch, value=cur if cur in vals else TTA_PRESETS[0])

    def on_tta(k, choice, upload=None, add_vc=False, progress=gr.Progress()):
        k, S = session(k)
        keep = (k, *(gr.update() for _ in range(9)))
        P, v = S.get("tta"), tp.vol(S)
        if v is None:
            gr.Warning("upload the volume to segment first")
            return keep
        organs = []                                                     # organs clicked on this volume, first-click order
        for (name, text, z), pts in P["clicks"].items():
            if name == P["cur"] and text and any(l for _, _, l in pts) and text not in organs:
                organs.append(text)
        if not organs:
            gr.Warning("type the organ name and click on it (at least one positive click) first")
            return keep
        try:
            site, alpha, label, tpk = _tta_site(choice, S, upload)
        except (ValueError, KeyError, OSError) as e:
            gr.Warning(str(e))
            return keep
        classes, clicks, used = {}, {}, []
        for i, text in enumerate(organs, start=1):                     # every slice with >= 1 positive click counts
            zs = ClickPanel.clicked_slices(P, P["cur"], text)
            classes[i] = text
            clicks[i] = [(z, [(x, y) for x, y, _ in P["clicks"][(P["cur"], text, z)]],
                          [l for _, _, l in P["clicks"][(P["cur"], text, z)]]) for z in zs]
            npos = sum(sum(l) for _, _, l in clicks[i])
            nneg = sum(len(l) - sum(l) for _, _, l in clicks[i])
            used.append(f"{i} = {text}: vector from {len(zs)} slice(s): z=" + ", ".join(str(z + 1) for z in zs)
                        + f" ({npos} positive / {nneg} negative click(s))")
        pack_vc, vc_note = {}, ""
        if add_vc:
            if tpk is None:
                vc_note = "  \n(no pack chosen: case vector only)"
            else:
                for c, text in classes.items():
                    pc = _pack_class_of(tpk, text)
                    if pc is not None:
                        pack_vc[c] = {q: x / max(1e-8, float(tpk["alpha"])) for q, x in tpk["vectors"][pc].items()}
                miss = [t for c, t in classes.items() if c not in pack_vc]
                vc_note = ("  \nPack class vector averaged in for: " + (", ".join(classes[c] for c in pack_vc) or "none")
                           + (f"; not in the pack (case vector only): {', '.join(miss)}" if miss else ""))
        t0 = time.time()
        try:
            segs, times, info = engine().tta_run(v, classes, clicks, site, alpha, progress=progress, pack_vectors=pack_vc)
        except (E.Busy, ValueError, RuntimeError) as e:
            gr.Warning(str(e))
            return keep
        wall = time.time() - t0
        gt = None
        if v.labels is not None:
            gtv = P.get("gtv", {})
            gt = np.zeros(v.labels.shape, np.int32)
            for c, text in classes.items():
                vals = ClickPanel.gt_vals(gtv.get((P["cur"], text), ""))
                if vals:
                    gt[np.isin(v.labels, vals)] = c
            if not gt.any():
                gt = None
        vols = {"gt": gt, "text": segs["text"], "cmas": segs["cmas"]}
        extra = (f"TTA: {label}; alpha used {info['alpha']:.3f} ({info['alpha_rule']}); per-case (mean) vector rms "
                 + ", ".join(f"{classes[c]} {r:.3f}" for c, r in info["rms_v"].items()) + ".  \nClicked: " + "; ".join(used)
                 + vc_note
                 + ("" if gt is not None else "  \n(no Dice: upload the GT and give the organ's GT value(s) before clicking)"))
        return finish(k, S, v, vols, segs, times, wall, sorted(classes), classes, extra, "TTA")

    c_gal.select(on_csel, [key], [key], api_name=False)
    for ev in cb.reprep:
        ev.then(lambda k: (k, *units_view(session(k)[1])), [key], [key, c_gal, c_note], api_name=False)
    b_cacc.click(on_cacc, [key, cb.sl, cb.organ], [key, c_gal, c_note], api_name="cbuild_accept")
    b_crem.click(on_crem, [key], [key, c_gal, c_note], api_name=False)
    b_ctgt.click(on_ctgt, [key], [TB["clicks"]["t_img"], TB["clicks"]["t_gt"]], api_name=False)
    b_tta.click(on_tta, [key, tta_site, tta_up, tta_vc], [key, run_md, plot, view_org, plane, sl, gal, table, dl],
                api_name="run_tta")
    tta_up.upload(lambda k: tta_refresh(k, TTA_UPLOAD), [key], [tta_site], api_name=False)
    tab_tta.select(tta_refresh, [key, tta_site], [tta_site], api_name=False)
    on_sup = _support_handler()
    for ev in (s_img.change, s_lab.change, cls.blur, s_slices.change) + _prep_events(pre, ori, b_apply):
        ev(on_sup, [key, s_img, s_lab, pre, ori, cls, s_slices], [key, s_info, s_tab], api_name=False)
    def on_target_gm(m):
        def fn(k, f, fg, p, o, gm):
            k, S = session(k)
            St = T(S, m)
            St["gm"] = gm
            St.pop("_gm_out", None)
            out = on_target(k, f, fg, p, o, gm, m)
            g = St.pop("_gm_out", None)
            return (*out, gr.update() if g is None else gr.update(value=g))
        return fn

    def on_site(m):
        """Switch the sub-tab's pack to another site of its ranking (vectors + alpha from the session DB)."""
        def fn(k, site):
            k, S = session(k)
            St = T(S, m)
            pk = St.get("pack")
            if pk is None or not site or site == pk.get("target"):
                return k, gr.update(), gr.update()
            try:
                pk = E.with_site(pk, site)
            except ValueError as e:
                gr.Warning(str(e))
                return k, gr.update(), gr.update()
            S["pack"] = St["pack"] = pk
            f = E.save_pack(pk, os.path.join(S["dir"], f"cmas_pack_{m}_{site}_{time.strftime('%H%M%S')}.pt"))
            return k, _pack_md(pk, None), f
        return fn

    def on_grid_site(m):
        def fn(k, evt: gr.SelectData):
            k, S = session(k)
            site = evt.row_value[0] if evt is not None and evt.row_value else None
            k, md, f = on_site(m)(k, site)
            return k, (gr.update(value=site) if site else gr.update()), md, f
        return fn

    builders = {"labelmaps": (b_build, on_build, [key, s_img, s_lab, pre, ori, cls, s_slices, s_long], "build_cmas_pack"),
                "clicks": (b_cbuild, on_cbuild, [key, cb.organ, c_from], "cbuild_build"),
                "load": (b_load, on_load, [key, preset, p_file], "load_cmas_pack")}
    for m, c in TB.items():
        tgt_in = [key, c["t_img"], c["t_gt"], pre, ori, c["gtmap"]]
        tgt_out = [key, c["gt_note"], c["gt_tab"], view_org, plane, sl, gal, c["gtmap"]]
        btn, fn, ins, api = builders[m]
        btn.click(fn, ins, [key, c["pack_md"], c["grid"], c["pack_dl"], c["organs"], c["site_dd"]], api_name=api).then(
            on_target_gm(m), tgt_in, tgt_out, api_name=False).then(tta_refresh, [key, tta_site], [tta_site], api_name=False)
        c["site_dd"].input(on_site(m), [key, c["site_dd"]], [key, c["pack_md"], c["pack_dl"]], api_name=f"site_{m}").then(
            tta_refresh, [key, tta_site], [tta_site], api_name=False)
        c["grid"].select(on_grid_site(m), [key], [key, c["site_dd"], c["pack_md"], c["pack_dl"]], api_name=False).then(
            tta_refresh, [key, tta_site], [tta_site], api_name=False)
        est = (lambda m_: lambda k, f, sel: estimate(k, f, sel, m_))(m)
        c["t_img"].change(est, [key, c["t_img"], c["organs"]], [key, run_md], api_name=False)
        c["organs"].change(est, [key, c["t_img"], c["organs"]], [key, run_md], api_name=False)
        for ev in (c["t_img"].change, c["t_gt"].change, c["gtmap"].blur, c["gtmap"].submit) + _prep_events(pre, ori, b_apply):
            ev(on_target_gm(m), tgt_in, tgt_out, api_name=False)
        c["gt_tab"].select(on_gt_row, [key, plane], [view_org, sl, gal, vtabs], api_name=False)
        run = (lambda m_: lambda k, f, fg, sel, p, o, anyway_, gm, progress=gr.Progress():
               on_run(k, f, fg, sel, p, o, anyway_, gm, m_, progress=progress))(m)
        c["b_run"].click(run, [key, c["t_img"], c["t_gt"], c["organs"], pre, ori, c["anyway"], c["gtmap"]],
                         [key, run_md, plot, view_org, plane, sl, gal, table, dl],
                         api_name="run_target" if m == "load" else f"run_target_{m}")
    res_out = [key, run_md, plot, view_org, plane, sl, gal, table, dl]
    pp_mode.input(on_pp, [key, pp_mode, pp_n, view_org, plane, sl], res_out, api_name="postprocess")
    pp_n.submit(on_pp, [key, pp_mode, pp_n, view_org, plane, sl], res_out, api_name=False)
    pp_n.blur(lambda k, m_, n_, o_, p_, i_: on_pp(k, m_, n_, o_, p_, i_) if m_ == E.PP_SMALL else (k, *(gr.update() for _ in range(8))),
              [key, pp_mode, pp_n, view_org, plane, sl], res_out, api_name=False)

    def on_res_gt_jump(which):
        def fn(k, org, plane_):
            k, S = session(k)
            R = viewer(S)
            g = R["vols"].get("gt") if R is not None else None
            org = [int(c) for c in (org or [])]
            i = gt_index(np.isin(g, org) if g is not None and org else None, plane_, which)
            if i is None:
                gr.Warning("load the target GT and choose an organ in 'Organs shown' first")
                return gr.update()
            return gr.update(value=i + 1)
        return fn
    for btn, w in res_gtb:
        btn.click(on_res_gt_jump(w), [key, view_org, plane], [sl], api_name=f"target_gt_{w}")
    def on_pack_tab(k):                                                # back to the last chosen pack sub-tab
        k, S = session(k)
        return on_mode(k, S.get("pack_sub", "labelmaps"))

    def on_sub(m):
        def fn(k):
            k, S = session(k)
            S["pack_sub"] = m
            return on_mode(k, m)
        return fn
    tab_pack.select(on_pack_tab, [key], res_out, api_name="mode_cmas")
    st_lab.select(on_sub("labelmaps"), [key], res_out, api_name="mode_labelmaps")
    st_clk.select(on_sub("clicks"), [key], res_out, api_name="mode_clicks")
    st_load.select(on_sub("load"), [key], res_out, api_name="mode_load")
    tab_tta.select(lambda k: on_mode(k, "tta"), [key], res_out, api_name="mode_tta")
    view_org.input(on_view, [key, view_org, plane], [sl, gal, plot], api_name=False)
    plane.input(on_plane, [key, view_org, plane], [sl, gal], api_name=False)
    sl.change(on_slice, [key, view_org, plane, sl], [gal], api_name=False, trigger_mode="always_last")


def _best(R, org, plane):
    """best_slice of medical_app, or the middle slice when there is nothing to compare (no GT, no run)."""
    if all(v is None for v in R["vols"].values()):
        return n_slices(R["vol"].img, plane) // 2
    return best_slice(R["vols"], org, plane)


def _dice_rows(R):
    out = []
    for c in R["sel"]:
        nm = R["names"].get(c, c)
        if R["dice"] is None:
            out.append([nm, "no GT", None, None, None, None, None, None])
            continue
        g = int((R["vols"]["gt"] == c).sum())
        t, m = R["dice"]["text"][c], R["dice"]["cmas"][c]
        row = [nm, g if g else "absent", round(t, 3), round(m, 3), round(m - t, 3)]
        raw = (R.get("raw") or {}).get("dice")
        if raw is not None:
            rt, rm = raw["text"][c], raw["cmas"][c]
            row += [round(rt, 3), round(rm, 3), round(rm - rt, 3)]
        out.append(row)
    return out


def _gallery(R, org, plane, i):
    if R is None:
        return []
    if all(v is None for v in R["vols"].values()):                     # target without GT, before a run: the image
        n = n_slices(R["vol"].img, plane)
        i = int(min(max(0, i), n - 1))
        sp = R["vol"].spacing
        rs = 1.0 if plane == "axial" else sp[2] / (sp[0] if plane == "coronal" else sp[1])
        return [(render_panel(take(R["vol"].img, plane, i), [], BLUE, row_scale=rs), f"target ({plane} slice {i + 1}/{n})")]
    return slice_gallery(R["vol"].img, R["vol"].spacing, R["vols"], org, lambda k: R["names"].get(int(k), str(k)), plane, i,
                         R["dice"], methods=R.get("methods", METHODS))


def _figure(R, org):
    meth = [m for m in R.get("methods", METHODS) if R["vols"].get(m[0]) is not None]

    def get(arm, k):
        key = (arm, int(k))
        if key not in R["meshes"]:
            R["meshes"][key] = surface(R["vols"][arm] == int(k), R["vol"].spacing)
        return R["meshes"][key]
    return mesh_figure(get, org, lambda k: R["names"].get(int(k), str(k)), R["dice"], uirev=R["id"], methods=meth)


# ------------------------------------------------------------------------------------------------- Tab B
CANVAS_MIN = 560


CLICK_R = 4                                                        # default marker radius (canvas px); 'Click size'


def _canvas(img2d, clicks, accepted=None, gt=None, base=None, r=None):
    """Upscaled slice with the GT (yellow outline + dashed box, gt = (name, 2D mask)), the accepted mask (white outline)
    and the clicks (green + = positive, red x = negative; radius r canvas px, thin unfilled rings so the mask under
    them stays visible). Same upscaling as render_panel (min side CANVAS_MIN)."""
    h, w = img2d.shape
    k = max(1, int(np.ceil(CANVAS_MIN / min(h, w))))
    if base is not None:
        a = base
    elif gt is not None and gt[1].any():
        a = np.array(render_panel(img2d, [], YELLOW, [gt], labels_gt=True, min_side=CANVAS_MIN))
    else:
        a = np.repeat(np.repeat(img2d, k, 0), k, 1)
        a = np.repeat(a[..., None], 3, 2).astype(np.uint8)
    if accepted is not None and accepted.any():
        m = np.repeat(np.repeat(accepted, k, 0), k, 1)
        a[m & ~ndi.binary_erosion(m, iterations=2)] = (255, 255, 255)
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    r = max(1, int(round(CLICK_R if r is None else r)))
    for x, y, lab in clicks:
        cx, cy = (x + 0.5) * k, (y + 0.5) * k
        col = GREEN if lab else (230, 50, 50)
        if lab:                                                         # +
            segs = [(cx - r, cy, cx + r, cy), (cx, cy - r, cx, cy + r)]
        else:                                                           # x
            q = r * 0.7
            segs = [(cx - q, cy - q, cx + q, cy + q), (cx - q, cy + q, cx + q, cy - q)]
        if r >= 3:                                                      # thin dark halo + coloured 1 px ring
            d.ellipse([cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1], outline=(0, 0, 0), width=1)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=1)
        for sg in segs:
            d.line(sg, fill=col, width=1)
        if r < 3:                                                       # tiny: a single coloured dot
            d.point((cx, cy), fill=col)
    return np.asarray(im), k


def _d2(g, m):
    s = int(g.sum()) + int(m.sum())
    return 2.0 * int((g & m).sum()) / s if s else float("nan")


RSUB = {"build": "built from your supports", "load": "loaded pack"}


def _rpack_choices(S):
    """'Annotate a volume' pack dropdown: (label, value) of the paper reverse packs + this session's built / loaded."""
    out = [(f"paper reverse pack: {n}", f"preset:{n}") for n in E.PRESETS]
    for m, what in RSUB.items():
        pk = ((S or {}).get("rpacks") or {}).get(m)
        if pk is not None:
            src = f"'{pk.get('source', '?')}' " if m == "load" else ""
            out.append((f"{what}: {src}({_pack_classes(pk)}) — site {pk['target']}, alpha {pk['alpha']:.3f}",
                        f"session:{m}"))
    return out


def tab_clicks(gr):
    gr.Markdown("""### Click-only annotation with reverse steering (text -> click)
A **reverse vector** moves Medical-SAM3's activations from 'click only' towards 'organ name + click' (built like CMAS:
per support and class the middle slice, a seeded click and an optimised text embedding with that click (40 Adam steps);
vector = act(optimised text + click) − act(click only); site by leave-one-support-out search incl. `decoder.i.block`).
Upload a volume, pick the class, then click on the object in any axial slice (**positive** = on it, **negative** =
background). Each clicked slice shows **click-only** (blue) and **click + vector** (green); accept the one you like.
Accepted slices form a label volume you can download. No text prompt is given to the model in either arm.""")
    with gr.Accordion("Preprocessing", open=False):
        gr.Markdown(PREPROC_HELP)
    pre, ori, b_apply = _preproc_controls(gr)
    key = gr.State(None)
    # Sub-tabs: three ways to get a reverse pack (each with its own pack summary / download) and 'Annotate a volume'
    # (its own volume, GT, viewer and results) where the pack is an explicit choice among the paper packs and the
    # packs of this session (S["rpacks"][source]); nothing is shared implicitly between the sub-tabs.
    with gr.Tab("Paper vector"):
        with gr.Row():
            preset = gr.Dropdown(list(E.PRESETS), value=list(E.PRESETS)[0], label="Reverse (text -> click) pack, 5 supports")
            b_preset = gr.Button("Load")
        pm_paper = gr.Markdown("*no paper vector loaded* (or pick a paper pack directly in 'Annotate a volume')")
    with gr.Tab("Build from your supports"):
        with gr.Row():
            with gr.Column():
                s_img = _file_list(gr, "Support volumes (1-5)")
            with gr.Column():
                s_lab = _file_list(gr, "Support label maps (paired by sorted file name; not for npz with 'gts')", "label map",
                                   partner=s_img)
        s_info = gr.Markdown()
        s_tab = gr.Dataframe(headers=SUPPORT_HEADERS, interactive=False, label="Labels in the support label maps")
        cls = gr.Textbox("16: Left head of femur", lines=2, label="Classes: 'label value(s): organ name' per line")
        _support_viewer(gr, key, s_img, s_lab, pre, ori, cls, "asup")
        b_build = gr.Button("Build reverse vector")
        pm_build = gr.Markdown("*no vector built yet*")
        r_site = gr.Dropdown([], label="Steering site (default: top of the leave-one-out ranking; pick another to switch the "
                                       "vector to it — no re-collection)", visible=False, allow_custom_value=True)
        dl_build = gr.File(label="Download pack (.pt)", interactive=False)
    with gr.Tab("Load a pack"):
        p_file = gr.File(label="reverse pack .pt (from this demo or assets/packs_medical/*_reverse_click.pt)", file_types=[".pt"])
        b_load = gr.Button("Load pack")
        pm_load = gr.Markdown("*no pack loaded*")
    with gr.Tab("Annotate a volume") as rt_ann:
        with gr.Row():
            a_pack = gr.Dropdown(_rpack_choices(None), value=None, scale=3, allow_custom_value=True,
                                 label="Reverse pack used for the clicks (paper packs, or the one built / loaded in the "
                                       "other sub-tabs of this session)")
        a_pack_md = gr.Markdown("*choose a reverse pack*")
        with gr.Row():
            v_img = gr.File(label="Volume to annotate (NIfTI / npz)", file_types=[".nii", ".gz", ".npz"])
            v_gt = gr.File(label="Optional GT (Dice on the annotated slices)", file_types=[".nii", ".gz", ".npz"])
        gtmap = gr.Textbox("", label="GT label ids differ from the class ids? 'class id: GT value(s)' per line (e.g. '2: 1' = MSD spleen label 1 is RAOS class 2 Spleen)")
        gt_note = gr.Markdown()
        gt_tab = gr.Dataframe(headers=GT_HEADERS, interactive=False,
                              label="Labels in the GT (slices = the slider below; click a row to go to its middle slice)")
        with gr.Row():
            cls_dd = gr.Dropdown([], label="Class (its reverse vector is used)", scale=2)
        hint = gr.Markdown()
        # all slice navigation above the image: view plane + coronal / sagittal slice, then the axial slice + GT jumps
        with gr.Row():
            aplane = gr.Radio(PLANES, value="axial", label="View plane", scale=1)
            apsl = slice_slider(gr, label="Coronal / sagittal slice (when that plane is shown)",
                                elem_id="ann_pslice", scale=3)
        slice_steppers(gr, apsl, "ann_pslice")
        sl = slice_slider(gr, label="Axial slice", elem_id="ann_slice")
        with gr.Row(equal_height=True):                                 # click type next to the axial navigation
            with gr.Column(scale=1, min_width=200):                    # own columns: side by side, not one stacked form
                mode = gr.Radio(["positive", "negative"], value="positive", label="Next click")
            with gr.Column(scale=1, min_width=170):
                csize = gr.Slider(1, 20, value=CLICK_R, step=1, label="Click size (px)")
            with gr.Column(scale=4):
                slice_steppers(gr, sl, "ann_slice")
                agtrow, agtb = gt_buttons(gr, visible=False)
        gr.Markdown(PLANE_HINT)
        with gr.Row():
            canvas = gr.Image(label="Click on the object (green + positive, red x negative; white = accepted mask)",
                              interactive=False, type="numpy", height=600, elem_classes=["cmas-fit-img"], buttons=[])
            gal = gr.Gallery(elem_classes=["cmas-fit"], label="click-only | click + vector", columns=2, height="auto", object_fit="contain", preview=False)
        b_info = gr.Markdown()
        with gr.Row():
            b_acc_v = gr.Button("Accept click + vector (green)", variant="primary")
            b_acc_c = gr.Button("Accept click-only (blue)")
            b_undo = gr.Button("Undo last click")
            b_clear = gr.Button("Clear slice (clicks + accepted)")
        acc = gr.Dataframe(headers=["class", "slice", "accepted", "clicks", "area px", "Dice click-only", "Dice click + vector",
                                    "Dice accepted"], interactive=False, label="Annotated slices")
        with gr.Row():
            b_export = gr.Button("Export label volume")
            dl = gr.File(file_count="multiple", label="Label volume (NIfTI + npz)", interactive=False)
        # API helpers (hidden): a click at (x, y) in slice pixels
        cx, cy = gr.Number(visible=False), gr.Number(visible=False)
        b_api_click = gr.Button(visible=False)

    # Order-independent: a volume (with or without GT) can come before / after the pack; the pack and a class are only
    # needed for clicks, the GT only adds outlines, Dice and the label table. Problems are shown as warnings in the
    # page (gr.Warning) and the views stay as they are, never as an exception that blanks the outputs.
    def name_of(A, c):
        if c is None:
            return "GT"
        names = (A["pack"] or {}).get("names", {})
        return f"{names.get(c, 'class ' + str(c))}"

    def clamp(A, z):
        return int(min(max(0, int(z)), A["vol"].img.shape[0] - 1))

    def view(S, z):
        A = S.get("ann")
        if A is None:
            return None, [], "*upload a volume to annotate*"
        z = clamp(A, z)
        c = A["cls"]
        img = A["vol"].img[z]
        clicks = A["clicks"].get((c, z), [])
        accm = A["accepted"].get((c, z), (None,))[0]
        if A["gt"] is None:
            gt = None
        else:
            gt = (A["gt"][z] == c) if c is not None else (A["gt"][z] > 0)
        res = A["res"].get((c, z))
        nm = name_of(A, c)
        if A.get("plane", "axial") != "axial":
            plane, D = A["plane"], A["vol"].img.shape[0]
            g3 = None if A["gt"] is None else ((A["gt"] == c) if c is not None else (A["gt"] > 0))
            acc3 = None
            for (cc, zz), (m, _) in A["accepted"].items():
                if cc == c and m is not None:
                    acc3 = np.zeros(A["vol"].img.shape, bool) if acc3 is None else acc3
                    acc3[zz] = m
            n = A["vol"].img.shape[PLANE_AXIS[plane]]
            pi = int(min(max(0, A.get("pi", n // 2)), n - 1))
            cv, A["k"], A["rs"] = _plane_canvas(A["vol"].img, A["vol"].spacing, plane, pi, z, g3, acc3, nm)
        else:
            cv, A["k"] = _canvas(img, clicks, accm, (nm, gt) if gt is not None else None, r=S.get("ann_r"))
        gtm = [(nm, gt)] if gt is not None else None
        info = (f"`{A['vol'].name}`: {A['vol'].note}  \nslice {z + 1}/{A['vol'].img.shape[0]}"
                + (f", class {c}: {nm}" if c is not None else ""))
        if A.get("plane", "axial") != "axial":
            info += (f" — {A['plane']} view (green = accepted slices, red line = this axial slice); click a row to go "
                     "to that axial slice")
        if A["pack"] is None:
            info += " — choose a reverse pack (dropdown above) to start clicking"
        panels = []
        if res is not None:
            for m, col, t in ((res[0], BLUE, "click-only (blue)"), (res[1], GREEN, "click + vector (green)")):
                cap = t + (f" | slice Dice {_d2(gt, m):.3f}" if gt is not None else "")
                panels.append((render_panel(img, [(nm, m)], col, gtm), cap))
            info += f" — {len(clicks)} click(s), {res[2] * 1000:.0f} ms"
        else:
            panels.append((render_panel(img, [], BLUE, gtm, labels_gt=gtm is not None),
                           "no prediction on this slice yet: click on the object"))
        return cv, panels, info

    def gt_info(A):
        """(note, rows, hint) for the GT panel and the selected class."""
        if A["vol"].labels is None:
            return "*no GT uploaded (optional: it only adds outlines, Dice and this table)*", [], ""
        rows, note = gt_summary(A["vol"].labels, A["vol"].spacing, A["pack"], A.get("gm", ""))
        return note, rows, hint_of(A)

    def hint_of(A):
        if A["gt"] is None or A["cls"] is None:
            return ""
        c, nm = A["cls"], name_of(A, A["cls"])
        e = A["ext"].get(c)
        if e is None:
            return f"Class {c}: {nm} is **not in the GT** (check the GT-id mapping)."
        return (f"**GT present on slices {e[0] + 1}-{e[1] + 1} (middle {e[2] + 1})** for class {c}: {nm}."
                + (f" GT-id mapping '{A['gm']}' (auto)" if A.get("gm_auto") else ""))

    def auto_gm(A):
        """GT-id mapping filled automatically for the selected class when the GT does not contain its id: the class name
        resolved by ``_auto_gt_values`` (paper dataset ids, or the GT's only label). Only while the mapping box is empty
        or holds an earlier automatic mapping; a mapping typed by the user is never changed."""
        v, c = A["vol"], A["cls"]
        if v.labels is None or c is None or A["pack"] is None or (A.get("gm") and not A.get("gm_auto")):
            return
        if A.get("gm_auto"):                                           # recompute for the (new) class
            A["gm"], A["gm_auto"] = "", False
            regt(A)
        if c in A["ext"]:
            return
        vals = _auto_gt_values(name_of(A, c), v.labels, v.name)
        if vals:
            A["gm"], A["gm_auto"] = f"{c}: {', '.join(map(str, vals))}", True
            regt(A)

    def auto_class(A):
        """Pick a class: keep a valid one; with GT prefer the first pack class present in it; else the first class."""
        vec = (A["pack"] or {}).get("vectors", {})
        if not vec:
            A["cls"] = None
            return gr.update(value=None)
        if A["gt"] is not None and A["cls"] not in A["ext"]:
            A["cls"] = next((c for c in sorted(A["ext"]) if c in vec), A["cls"])
        if A["cls"] not in vec:
            A["cls"] = sorted(vec)[0]
        return gr.update(value=str(A["cls"]))

    def regt(A):
        """(Re)compute the GT in class ids after a volume / GT / mapping / pack change. False on a bad mapping."""
        try:
            A["gt"] = _gt_for(A["pack"], A["vol"].labels, A.get("gm", ""))
        except ValueError as e:
            gr.Warning(f"GT-id mapping: {e}")
            A["gt"] = _gt_for(A["pack"], A["vol"].labels, "")
        A["ext"] = class_extents(A["gt"])

    def jump(A, z):
        """Middle slice of the selected class's GT if there is one, else z (0-based)."""
        e = A["ext"].get(A["cls"]) if A["gt"] is not None and A["cls"] is not None else None
        return e[2] if e else clamp(A, z)

    def table(S):
        A = S.get("ann")
        if A is None:
            return []
        rows = []
        for (c, z) in sorted(set(A["res"]) | set(A["accepted"]), key=lambda t: (t[0], t[1])):
            r = A["res"].get((c, z))
            m, src = A["accepted"].get((c, z), (None, "—"))
            g = A["gt"][z] == c if A["gt"] is not None else None
            f = (lambda x: round(_d2(g, x), 3) if g is not None and x is not None else None)
            rows.append([name_of(A, c), z + 1, src, len(A["clicks"].get((c, z), [])),
                         int(m.sum()) if m is not None else None, f(r[0]) if r else None, f(r[1]) if r else None, f(m)])
        return rows

    def refresh(S, z):
        """Every view output after a state change: canvas, gallery, info, slider, annotated table, GT note / table,
        hint, class dropdown."""
        A, pack = S.get("ann"), S.get("ann_pack")
        ch = _organ_choices(pack) if pack else []
        if A is None:
            first = ch[0][1] if ch else None
            return (None, [], "*upload a volume to annotate*", gr.update(), [], "", [], "", gr.update(choices=ch, value=first),
                    gr.update(), gr.update(value="axial"), gr.update(visible=False))
        auto_gm(A)
        auto_class(A)
        z = jump(A, z)
        note, rows, h = gt_info(A)
        return (*view(S, z), gr.update(maximum=A["vol"].img.shape[0], value=z + 1), table(S), note, rows, h,
                gr.update(choices=ch, value=None if A["cls"] is None else str(A["cls"])), gr.update(value=A.get("gm", "")),
                gr.update(value=A.get("plane", "axial")),
                gr.update(visible=bool(A["gt"] is not None and A["cls"] is not None and A["cls"] in A["ext"])))

    def check_kind(pack):
        if pack["kind"] not in (None, "reverse_click"):
            raise ValueError(f"this is a '{pack['kind']}' pack; reverse steering needs a text -> click pack")
        return pack

    def pack_dd(S, select=None):
        """Annotate's pack dropdown: refreshed choices; ``select`` = the new pack's value, chosen only while annotate has
        no pack yet (the pack used for annotating is always the dropdown's visible choice)."""
        ch = _rpack_choices(S)
        vals = [v for _, v in ch]
        cur = S.get("ann_choice")
        val = cur if cur in vals else None
        if val is None and select in vals:
            val = select
        return gr.update(choices=ch, value=val)

    def resolve(S, choice):
        if not choice:
            return None
        if choice.startswith("preset:"):
            name = choice.split(":", 1)[1]
            cache = S.setdefault("rpresets", {})
            if name not in cache:
                cache[name] = check_kind(E.load_pack(name, "reverse_click"))
            return cache[name]
        if choice.startswith("session:"):
            return (S.get("rpacks") or {}).get(choice.split(":", 1)[1])
        raise ValueError(f"unknown pack choice {choice!r}")

    def apply_choice(S, choice, z):
        """Uses the pack ``choice`` in 'Annotate a volume' (also re-applied after a rebuild / site switch of that source).
        Returns (pack summary, *full outputs); the view is left alone when the pack did not change."""
        try:
            pack = resolve(S, choice)
        except (ValueError, OSError, KeyError) as e:
            gr.Warning(str(e))
            return (gr.update(), *refresh(S, int(z) - 1))
        S["ann_choice"] = choice if pack is not None else None
        md = (_pack_md(pack) if pack is not None else "*choose a reverse pack*")
        if pack is S.get("ann_pack"):                                  # unchanged (e.g. tab re-selected): keep the view
            return (md, *(gr.update() for _ in full))
        S["ann_pack"] = pack
        A = S.get("ann")
        if A:
            A["pack"] = pack
            regt(A)
        return (md, *refresh(S, int(z) - 1))

    def on_apack(k, choice, z):
        k, S = session(k)
        return (k, *apply_choice(S, choice, z))

    def with_apply(k, S, z, head, dd):
        """head outputs + the annotate pack dropdown + (summary, *full) of the pack it now shows (one event, so API
        callers get the same state as the page)."""
        val = dd.get("value") if isinstance(dd, dict) else None
        tail = apply_choice(S, val, z) if val else (gr.update(), *(gr.update() for _ in full))
        return (k, *head, dd, *tail)

    def nochange():                                                      # summary + full outputs unchanged
        return (gr.update(), *(gr.update() for _ in full))

    def on_preset(k, name, z):
        k, S = session(k)
        try:
            pk = resolve(S, f"preset:{name}")
        except (ValueError, OSError) as e:
            gr.Warning(str(e))
            return (k, gr.update(), gr.update(), *nochange())
        return with_apply(k, S, z, (_pack_md(pk) + "  \nUse it in 'Annotate a volume' (pack dropdown).",),
                          pack_dd(S, f"preset:{name}"))

    def on_file(k, f, z):
        k, S = session(k)
        if not f:
            return (k, gr.update(), gr.update(), *nochange())
        try:
            pk = check_kind(E.load_pack(_paths(f)[0]))
        except (ValueError, OSError, IndexError, KeyError) as e:
            gr.Warning(str(e))
            return (k, gr.update(), gr.update(), *nochange())
        S.setdefault("rpacks", {})["load"] = pk
        return with_apply(k, S, z, (_pack_md(pk) + "  \nUse it in 'Annotate a volume' (pack dropdown).",),
                          pack_dd(S, "session:load"))

    def on_build(k, imgs, labs, p, o, text, z, progress=gr.Progress()):
        k, S = session(k)
        try:
            classes = E.parse_classes(text)
            vols = _pair_supports(imgs, labs, p, o)
            pack, g = engine().build_pack(vols, classes, "reverse_click", progress=progress)
        except (E.Busy, ValueError, RuntimeError) as e:
            gr.Warning(f"vector not built: {e}")
            return (k, gr.update(), gr.update(), gr.update(), gr.update(), *nochange())
        pack["label_values"] = {c: v for c, v, _ in classes}
        S.setdefault("rpacks", {})["build"] = pack
        f = E.save_pack(pack, os.path.join(S["dir"], f"reverse_pack_{time.strftime('%H%M%S')}.pt"))
        md = _pack_md(pack, g) + ("" if g is None else "  \nTop sites: " + ", ".join(
            f"`{r.site}` {r['LOO gain']:+.3f}" for _, r in g.head(5).iterrows()))
        if not pack.get("steer", True):
            md += "  \n(The click + vector arm still uses the top site so you can compare.)"
        md += "  \nUse it in 'Annotate a volume' (pack dropdown)."
        return with_apply(k, S, z, (md, f, _site_dd_update(gr, pack)), pack_dd(S, "session:build"))

    def on_rsite(k, site, z):
        k, S = session(k)
        pk = (S.get("rpacks") or {}).get("build")
        if pk is None or not site or site == pk.get("target"):
            return (k, gr.update(), gr.update(), gr.update(), *nochange())
        try:
            pk = E.with_site(pk, site)
        except ValueError as e:
            gr.Warning(str(e))
            return (k, gr.update(), gr.update(), gr.update(), *nochange())
        S["rpacks"]["build"] = pk
        f = E.save_pack(pk, os.path.join(S["dir"], f"reverse_pack_{site}_{time.strftime('%H%M%S')}.pt"))
        return with_apply(k, S, z, (_pack_md(pk), f), pack_dd(S))

    def on_volume(k, f, fg, p, o, c, gm):
        k, S = session(k)
        if not f:
            S["ann"] = None
            return (k, *refresh(S, 0))
        try:
            vol = E.load_volume(_paths(f)[0], p, o, label_path=_paths(fg)[0] if fg else None)
        except Exception as e:                                         # noqa: BLE001
            gr.Warning(f"could not read the volume / GT: {e}")
            return (k, *refresh(S, 0))
        pack = S.get("ann_pack")
        prev = S.get("ann") or {}
        if prev.get("gm_auto") and (gm or "") == prev.get("gm"):         # the box shows an automatic mapping: redo it
            gm = ""
        S["ann"] = A = {"vol": vol, "gm": gm, "pack": pack, "cls": int(c) if c else None, "clicks": {}, "res": {},
                        "accepted": {}}
        regt(A)
        return (k, *refresh(S, vol.img.shape[0] // 2))

    def on_volume_prep(k, f, fg, p, o, c, gm):
        k, S = session(k)
        A = S.get("ann")
        if A is not None and (any(A["clicks"].values()) or A["accepted"]):
            gr.Warning("preprocessing changed: previous clicks, predictions and accepted slices were cleared")
        return on_volume(k, f, fg, p, o, c, gm)

    def on_gtmap(k, gm, z):
        k, S = session(k)
        A = S.get("ann")
        if A is not None:
            if A.get("gm", "") == (gm or ""):                           # blur without a change: leave the canvas alone
                return (k, *(gr.update() for _ in full))
            A["gm"], A["gm_auto"] = gm, False                           # the user's mapping (empty: automatic again)
            regt(A)
        return (k, *refresh(S, int(z) - 1))

    def on_class(k, c, z):
        k, S = session(k)
        A = S.get("ann")
        if A is None or not c:
            return (k, *refresh(S, int(z) - 1))
        A["cls"] = int(c)
        return (k, *refresh(S, int(z) - 1))

    def on_gt_row(k, z, evt: gr.SelectData):
        k, S = session(k)
        A = S.get("ann")
        if A is None or A["vol"].labels is None:
            return (k, *refresh(S, int(z) - 1))
        v = int(evt.row_value[0])
        try:
            m = _class_map(A["pack"], int(A["vol"].labels.max()), A.get("gm", ""))
        except ValueError:
            m = None
        c = m.get(v, 0) if m is not None else v
        if A["pack"] is None:
            ze = class_extents(np.where(A["vol"].labels == v, 1, 0))   # no pack yet: just go to that label
            return (k, *refresh(S, ze[1][2] if 1 in ze else int(z) - 1))
        if c not in A["pack"]["vectors"]:
            gr.Warning(f"GT label {v} is not a class of the pack (set the GT-id mapping, e.g. '2: {v}')")
            return (k, *refresh(S, int(z) - 1))
        A["cls"] = c
        return (k, *refresh(S, int(z) - 1))

    def on_slice(k, z):
        k, S = session(k)
        A = S.get("ann")
        return (k, *view(S, int(z) - 1)) if A is not None else (k, None, [], "*upload a volume to annotate*")

    def predict(S, z):
        A = S["ann"]
        c = A["cls"]
        pts = A["clicks"].get((c, z), [])
        if not any(l for _, _, l in pts):
            A["res"].pop((c, z), None)
            return
        a, b, t = engine().click_slice(A["vol"].img[z], [(x, y) for x, y, _ in pts], [l for _, _, l in pts], A["pack"], c)
        A["res"][(c, z)] = (a, b, t)

    def add_click(S, z, x, y, positive):
        """Adds the click and predicts; returns a warning text instead of raising."""
        A = S.get("ann")
        if A is None:
            return "upload a volume first"
        if A["pack"] is None:
            return "choose a reverse pack first (pack dropdown at the top of 'Annotate a volume'); then click again"
        if A["cls"] is None or A["cls"] not in A["pack"]["vectors"]:
            return "pick a class first"
        h, w = A["vol"].img.shape[1:]
        if not (0 <= x < w and 0 <= y < h):
            return "click inside the image"
        A["clicks"].setdefault((A["cls"], z), []).append((float(x), float(y), 1 if positive else 0))
        try:
            predict(S, z)
        except (E.Busy, ValueError, RuntimeError) as e:
            A["clicks"][(A["cls"], z)].pop()
            return str(e)
        return None

    def click_out(k, S, z, msg):
        if msg:
            gr.Warning(msg)
        cv, gal_, info = view(S, z)
        return (k, cv, gal_, (f"⚠ {msg}  \n" if msg else "") + info, table(S))

    def on_select(k, z, m, evt: gr.SelectData):
        k, S = session(k)
        z = int(z) - 1
        A = S.get("ann") or {}
        if A and A.get("plane", "axial") != "axial":                    # coronal / sagittal: go to the row's axial slice
            z = _plane_row_to_z(A["vol"].img.shape[0], evt.index[1], A.get("k", 1), A.get("rs", 1.0))
            A["plane"] = "axial"
            out = click_out(k, S, z, None)
            return (*out[:3], f"jumped to axial slice {z + 1} (clicks work on axial slices)  \n" + out[3], out[4],
                    gr.update(value=z + 1), gr.update(value="axial"))
        kk = A.get("k", 1)
        x, y = evt.index[0] / kk - 0.5, evt.index[1] / kk - 0.5
        return (*click_out(k, S, z, add_click(S, z, x, y, m == "positive")), gr.update(), gr.update())

    def on_aplane(k, plane, z):
        k, S = session(k)
        A = S.get("ann")
        if A is None:
            return k, gr.update(), gr.update(), gr.update(), gr.update()
        A["plane"] = plane
        n = A["vol"].img.shape[PLANE_AXIS[plane]]
        if plane != "axial":
            c = A["cls"]
            g3 = None if A["gt"] is None else ((A["gt"] == c) if c is not None else (A["gt"] > 0))
            A["pi"] = _mid_along(g3, plane, n)
        cv, gal_, info = view(S, int(z) - 1)
        ps = gr.update() if plane == "axial" else gr.update(maximum=n, value=A["pi"] + 1, label=f"{plane.capitalize()} slice")
        return k, cv, gal_, info, ps

    def on_apslice(k, i, z):
        k, S = session(k)
        A = S.get("ann")
        if A is None or A.get("plane", "axial") == "axial":
            return k, gr.update(), gr.update(), gr.update()
        A["pi"] = int(i) - 1
        return (k, *view(S, int(z) - 1))

    def on_api_click(k, z, x, y, m):
        k, S = session(k)
        z = int(z) - 1
        return click_out(k, S, z, add_click(S, z, float(x), float(y), m == "positive"))

    def on_undo(k, z):
        k, S = session(k)
        z = int(z) - 1
        A = S.get("ann")
        msg = None
        if A and A["clicks"].get((A["cls"], z)):
            A["clicks"][(A["cls"], z)].pop()
            try:
                predict(S, z)
            except (E.Busy, ValueError, RuntimeError) as e:
                msg = str(e)
        return click_out(k, S, z, msg)

    def on_clear(k, z):
        k, S = session(k)
        z = int(z) - 1
        A = S.get("ann")
        if A:
            for d in ("clicks", "res", "accepted"):
                A[d].pop((A["cls"], z), None)
        return click_out(k, S, z, None)

    def on_accept(which):
        def f(k, z):
            k, S = session(k)
            z = int(z) - 1
            A = S.get("ann")
            if A is None or (A["cls"], z) not in A["res"]:
                return click_out(k, S, z, "no prediction on this slice to accept: click on the object first")
            r = A["res"][(A["cls"], z)]
            A["accepted"][(A["cls"], z)] = (r[1], "click + vector") if which == "vec" else (r[0], "click-only")
            return click_out(k, S, z, None)
        return f

    def on_export(k):
        k, S = session(k)
        A = S.get("ann")
        if A is None or not A["accepted"]:
            gr.Warning("accept at least one slice first")
            return None
        seg = np.zeros(A["vol"].img.shape, np.uint8)
        for (c, z), (m, _) in sorted(A["accepted"].items(), key=lambda t: t[0][1]):
            seg[z][m] = c
        return list(E.save_labels(A["vol"], seg, os.path.join(S["dir"], f"{A['vol'].name}_click_annotation")))

    full = [canvas, gal, b_info, sl, acc, gt_note, gt_tab, hint, cls_dd, gtmap, aplane, agtrow]  # = refresh()

    def on_agt_jump(which):
        def fn(k, z):
            k, S = session(k)
            A = S.get("ann")
            g3 = (A["gt"] == A["cls"]) if A and A["gt"] is not None and A["cls"] is not None else None
            plane = (A or {}).get("plane", "axial")
            i = gt_index(g3, plane, which)
            if i is None:
                gr.Warning("load the GT and choose a class present in it first")
                return gr.update(), gr.update()
            if plane == "axial":
                return gr.update(value=i + 1), gr.update()
            A["pi"] = i
            return gr.update(), gr.update(value=i + 1)
        return fn
    for btn, w in agtb:
        btn.click(on_agt_jump(w), [key, sl], [sl, apsl], api_name=f"annot_gt_{w}")
    ann_out = [a_pack, a_pack_md, *full]
    b_preset.click(on_preset, [key, preset, sl], [key, pm_paper, *ann_out], api_name="load_reverse_preset")
    b_load.click(on_file, [key, p_file, sl], [key, pm_load, *ann_out], api_name=False)
    r_site.input(on_rsite, [key, r_site, sl], [key, pm_build, dl_build, *ann_out], api_name="reverse_site")
    b_build.click(on_build, [key, s_img, s_lab, pre, ori, cls, sl], [key, pm_build, dl_build, r_site, *ann_out],
                  api_name="build_reverse_pack")
    a_pack.input(on_apack, [key, a_pack, sl], [key, a_pack_md, *full], api_name="annot_pack")
    rt_ann.select(lambda k, z: with_apply(*session(k), z, (), pack_dd(session(k)[1])), [key, sl], [key, *ann_out],
                  api_name=False)
    v_img.change(on_volume, [key, v_img, v_gt, pre, ori, cls_dd, gtmap], [key, *full], api_name="load_annot_volume")
    v_gt.change(on_volume, [key, v_img, v_gt, pre, ori, cls_dd, gtmap], [key, *full], api_name=False)
    for ev in _prep_events(pre, ori, b_apply):
        ev(on_volume_prep, [key, v_img, v_gt, pre, ori, cls_dd, gtmap], [key, *full], api_name=False)
    gtmap.blur(on_gtmap, [key, gtmap, sl], [key, *full], api_name="annot_gtmap", show_progress="hidden")
    gtmap.submit(on_gtmap, [key, gtmap, sl], [key, *full], api_name=False, show_progress="hidden")
    cls_dd.input(on_class, [key, cls_dd, sl], [key, *full], api_name="annot_class")
    gt_tab.select(on_gt_row, [key, sl], [key, *full], api_name=False)
    on_sup = _support_handler()
    for ev in (s_img.change, s_lab.change, cls.blur) + _prep_events(pre, ori, b_apply):
        ev(on_sup, [key, s_img, s_lab, pre, ori, cls], [key, s_info, s_tab], api_name=False)
    sl.change(on_slice, [key, sl], [key, canvas, gal, b_info], api_name="annot_slice", trigger_mode="always_last",
              show_progress="hidden")
    canvas.select(on_select, [key, sl, mode], [key, canvas, gal, b_info, acc, sl, aplane], api_name=False)
    aplane.input(on_aplane, [key, aplane, sl], [key, canvas, gal, b_info, apsl], api_name="annot_plane")
    apsl.change(on_apslice, [key, apsl, sl], [key, canvas, gal, b_info], api_name=False, trigger_mode="always_last",
                show_progress="hidden")
    b_api_click.click(on_api_click, [key, sl, cx, cy, mode], [key, canvas, gal, b_info, acc], api_name="annot_click")
    b_undo.click(on_undo, [key, sl], [key, canvas, gal, b_info, acc], api_name=False)

    def on_csize(k, r, z):
        k, S = session(k)
        S["ann_r"] = int(r or CLICK_R)
        if S.get("ann") is None:
            return k, gr.update()
        return k, view(S, int(z) - 1)[0]
    csize.change(on_csize, [key, csize, sl], [key, canvas], api_name=False, trigger_mode="always_last",
                 show_progress="hidden")
    b_clear.click(on_clear, [key, sl], [key, canvas, gal, b_info, acc], api_name=False)
    b_acc_v.click(on_accept("vec"), [key, sl], [key, canvas, gal, b_info, acc], api_name="accept_vector")
    b_acc_c.click(on_accept("click"), [key, sl], [key, canvas, gal, b_info, acc], api_name="accept_click")
    b_export.click(on_export, [key], [dl], api_name="export_annotation")


def build_live_tabs(gr):
    os.makedirs(WORK, exist_ok=True)
    with gr.Tab("Your own target (3D)"):
        tab_target(gr)
    with gr.Tab("Annotate with clicks (reverse steering)"):
        tab_clicks(gr)
