"""Building medical steering packs from annotated support volumes (the paper's protocol).

Supports = a few annotated volumes (paper: the 5 validation volumes of each dataset's 5/5 split). Per support volume and
class only ONE slice is used by default (``slices="middle"``; "three" / "all" use more slices of each class, see
``data.support_clicks``): the middle of the class's z-extent (``zs[len(zs) // 2]``), with one seeded random click
inside the class there (``data.middle_clicks``, seed 0).

CMAS (click -> text; ``collect_cmas``), per (volume, class) pair, = ``medical_sam3_steer_lovo.py --slices middle --click
optimized --keep_all_pairs --collect_only`` of the research code:
  a      = activations of a text-only detector pass on the slice (first forward of the call),
  delta  = geometry-token perturbation [2, 1, 256] on top of the click, Adam (40 steps, lr 0.1) on 1 - soft Dice of the
           merged output of the differentiable grounding forward (queries with score >= 0.5, top-1 if none), best step
           by hard Dice (``DetectorProcessor`` forward),
  pos    = activations of the detector pass with text + click + delta,   v = pos - a   (every pair kept, no filter).
Reverse steering (text -> click; ``collect_reverse``), = ``medical_sam3_click_transfer.py collect``:
  a = click-only detector pass (visual text id); delta = perturbation of the text features [T, 1, 256] optimised the same
  way with text + click; pos = text + click + delta pass; v = pos - a.

DB layout (identical to the research ``db.pt``): {"vsum": {(volume, class): {part: sum v}}, "n": {(volume, class): count},
"arms": {volume: {part: sum rms(a)}}, "an": {volume: count}, "pairs": [...]}.

Site search (``loo_search``) = ``medical_sam3_steer_slice_lovo.py`` + ``block_site_search.py`` (site rule: the
decoder.i.block site replaces separate .queries / .presence sites): leave-one-VOLUME-out; for held-out volume h and site s,
V_c = mean pair vector of the other volumes, alpha = r * rmsA / mean_c rms(V_c) (rmsA = pair-weighted mean rms(a) over
those volumes; for a block site both rms are joint over the 201 rows, combined from the per-part values), text-only
(CMAS) or click-only (reverse) detector pass on h's middle slice of each class with alpha * V_c added, 2D Dice of the
class mask. Score = mean (steered - unsteered) Dice over (volume, class); best site if > 0, else no steering.
Final pack (``build_pack``): same rule on all support volumes.
Per-case test-time adaptation (``case_vector``, paper supplement): v_case = act(text + clicks) - act(text) on one clicked
slice of the test volume itself (no optimisation), used like a class vector; ``mean_case_vector`` averages it over
several clicked slices of the class.
"""
import time

import numpy as np
import torch

from ..sites import SITES, all_parts, site_parts
from .backend import DetectorProcessor, DetectorTextDelta, FirstCapture, GeometryDelta
from .data import middle_clicks, support_clicks
from .pack import MedicalPack


def rms(x):
    return float(x.float().pow(2).mean().sqrt())


def rows_of(v):
    return v.numel() // v.shape[-1]


def rms_all(vals, counts):
    """Row-count-weighted root mean square of per-part rms values."""
    return float(np.sqrt(sum(x ** 2 * k for x, k in zip(vals, counts)) / sum(counts)))


def smooth_dice(pred, gt, smooth=1e-5):
    return float((2.0 * (pred * gt).sum() + smooth) / (pred.sum() + gt.sum() + smooth))


def merged_probs(mask_logits, scores, thr=0.5):
    probs = torch.sigmoid(mask_logits)
    keep = scores >= thr
    if keep.sum() == 0:
        keep = scores >= scores.max()
    return probs[keep].amax(dim=0)


def _optimise(proc, st, text, pt, gt, steps, lr, delta, before_step=None):
    """Shared Adam loop; returns (best delta, best Dice). ``delta`` is already wired into the forward."""
    opt = torch.optim.Adam([delta], lr=lr)
    gt_t = torch.as_tensor(gt, dtype=torch.float32, device=proc.device)
    best, best_delta = -1.0, None
    for _ in range(steps):
        opt.zero_grad()
        out = proc.ground(st, text, points=[list(pt)])
        ml, sc = proc.logits_scores(out, st)
        merged = merged_probs(ml, sc, 0.5)
        loss = 1.0 - (2.0 * (merged * gt_t).sum() + 1e-5) / (merged.sum() + gt_t.sum() + 1e-5)
        loss.backward()
        opt.step()
        with torch.no_grad():
            d = smooth_dice((merged > 0.5).cpu().numpy(), gt)
            if d > best:
                best, best_delta = d, delta.detach().clone()
    return best_delta, best


def optimize_click(proc, geo, frame, text, pt, gt, steps=40, lr=0.1):
    """Optimised click (CMAS teacher): geometry delta on top of the raw click. Returns (best delta, Dice)."""
    with torch.inference_mode(False), torch.enable_grad():
        with torch.no_grad():
            st = proc.encode_image(frame)
            proc.ground(st, text, points=[list(pt)])          # geometry output shape -> geo.last_embeds
        delta = torch.zeros_like(geo.last_embeds, dtype=torch.float32, requires_grad=True)
        geo.delta = delta
        try:
            return _optimise(proc, st, text, pt, gt, steps, lr, delta)
        finally:
            geo.delta = None


def optimize_text_click(proc, frame, text, pt, gt, steps=40, lr=0.1):
    """Reverse-steering teacher: text-feature delta optimised with the raw click present. Returns (best delta, Dice)."""
    with torch.inference_mode(False), torch.enable_grad():
        with torch.no_grad():
            st = proc.encode_image(frame)
            feats = proc.encode_text(text)["language_features"]
        delta = torch.zeros_like(feats, dtype=torch.float32, requires_grad=True)
        proc.text_delta = delta
        try:
            return _optimise(proc, st, text, pt, gt, steps, lr, delta)
        finally:
            proc.text_delta = None


def _mask_dice(msam3, o, gt, shape):
    pred = msam3.mask_of(o, shape)
    s = gt.sum() + pred.sum()
    return float(2 * (gt & pred).sum() / s) if s else 0.0


def _add(db, case, c, a, pos, parts):
    for t in parts:
        if pos[t].shape != a[t].shape:
            continue
        k = (case, c)
        db["vsum"].setdefault(k, {})
        db["n"].setdefault(k, 0)
        db["vsum"][k][t] = db["vsum"][k].get(t, 0) + (pos[t] - a[t]).cpu()
        db["arms"].setdefault(case, {})
        db["arms"][case][t] = db["arms"][case].get(t, 0.0) + rms(a[t])
    db["n"][(case, c)] += 1
    db["an"][case] = db["an"].get(case, 0) + 1


def _support_state(msam3, imgs, ck, subvolume):
    """(state, {z: frame index}, frames, shape) of a support volume: all slices, or with ``subvolume`` only the slices
    of ``ck`` (each slice is its own single-frame input in the one-pass detector path, so per-slice outputs do not
    depend on the other slices of the state; a sub-volume state is just cheaper to build)."""
    zs = sorted({z for _, z in ck}) if subvolume else range(len(imgs))
    frames, shape = msam3.frames(imgs[list(zs)] if subvolume else imgs)
    return msam3.init_state(frames), {z: i for i, z in enumerate(zs)}, frames, shape


def collect(msam3, supports, prompts, kind="cmas_text", sites=SITES, seed=0, steps=40, lr=0.1, log=print, progress=None,
            subvolume=False, slices="middle", optimise=True, clicks=None):
    """supports: [(name, imgs [D, H, W] uint8, gts [D, H, W])] (GT already in the prompts' class ids);
    prompts: {class id: text} (iteration order = click-drawing order). Returns the DB (see module docstring).
    progress(i, n, pair): optional callback before each pair (i pairs done of n; pair = {"volume", "class_id", "slice"}).
    subvolume: build each support's detector state over its middle slices only (same outputs, faster; see
    ``_support_state``).
    slices: support slices per (volume, class) (``data.support_clicks``): "middle" (the paper's protocol, default),
    "three" (25 / 50 / 75 % of the class extent) or "all". Each (volume, class, slice) is one pair; V_c = mean over all
    pairs of the class and the alpha rule uses the mean rms(a) over all pairs (as with one slice).
    optimise=False (CMAS only): no click optimisation; pos = act(text + the given clicks) on the pair's slice, i.e. the
    per-case vector of ``case_vector`` used as a support pair. clicks: {(volume, class, slice): (points, labels)} (several
    positive / negative clicks in one prompt); pairs without an entry use their seeded click. Default (True) = the paper."""
    parts = all_parts(sites)
    for prm in msam3.model.parameters():
        prm.requires_grad_(False)
    proc = DetectorProcessor(msam3.detector, msam3.device)
    cap = FirstCapture(msam3.detector, parts)
    geo = GeometryDelta(msam3.detector) if kind == "cmas_text" else None
    dtd = DetectorTextDelta(msam3.detector) if kind == "reverse_click" else None
    if kind not in ("cmas_text", "reverse_click"):
        raise ValueError(kind)
    if not optimise and kind != "cmas_text":
        raise ValueError("optimise=False is only defined for CMAS (cmas_text)")
    db = {"vsum": {}, "n": {}, "arms": {}, "an": {}, "pairs": [], "kind": kind}
    cks = [support_clicks(gts, list(prompts), seed, slices) for _, _, gts in supports]
    n_pairs, i_pair = sum(len(ck) for ck in cks), 0
    try:
        for (case, imgs, gts), ck in zip(supports, cks):
            t0 = time.time()
            if subvolume and not ck:
                continue
            with torch.inference_mode():
                state, idx, frames, shape = _support_state(msam3, imgs, ck, subvolume)
                for (c, z), pt in ck.items():
                    if progress is not None:
                        progress(i_pair, n_pairs, {"volume": case, "class_id": c, "slice": z})
                    i_pair += 1
                    txt, g2, zi = prompts[c], gts[z] == c, idx[z]
                    if kind == "cmas_text" and not optimise:              # the given clicks, no optimisation
                        cap.reset(); o0 = msam3.detect(state, zi, txt); a = cap.acts
                        pts, labs = (clicks or {}).get((case, c, z), ([pt], [1]))
                        cap.reset(); o1 = msam3.detect(state, zi, txt, hw=shape, points=list(pts), labels=list(labs))
                        pos, opt_d = cap.acts, None
                        d0, d1 = _mask_dice(msam3, o0, g2, shape), _mask_dice(msam3, o1, g2, shape)
                        db["pairs"].append({"volume": case, "class_id": c, "slice": z, "click": pt, "dice_text": d0,
                                            "dice_click": d1, "dice_opt_proxy": opt_d, "beat_text": d1 > d0,
                                            "clicks_given": len(pts)})
                    elif kind == "cmas_text":
                        cap.reset(); o0 = msam3.detect(state, zi, txt); a = cap.acts
                        dlt, opt_d = optimize_click(proc, geo, frames[zi], txt, pt, g2, steps, lr)
                        geo.delta = dlt
                        cap.reset(); o1 = msam3.detect(state, zi, txt, pt, shape); pos = cap.acts
                        geo.delta = None
                        d0, d1 = _mask_dice(msam3, o0, g2, shape), _mask_dice(msam3, o1, g2, shape)
                        db["pairs"].append({"volume": case, "class_id": c, "slice": z, "click": pt, "dice_text": d0,
                                            "dice_click": d1, "dice_opt_proxy": opt_d, "beat_text": d1 > d0})
                    else:
                        cap.reset(); o0 = msam3.detect(state, zi, None, pt, shape); a = cap.acts
                        o_tc = msam3.detect(state, zi, txt, pt, shape)
                        dlt, opt_d = optimize_text_click(proc, frames[zi], txt, pt, g2, steps, lr)
                        dtd.delta = dlt
                        cap.reset(); o1 = msam3.detect(state, zi, txt, pt, shape); pos = cap.acts
                        dtd.delta = None
                        db["pairs"].append({"volume": case, "class_id": c, "slice": z, "click": pt,
                                            "dice_click": _mask_dice(msam3, o0, g2, shape),
                                            "dice_textclick": _mask_dice(msam3, o_tc, g2, shape),
                                            "dice_src": _mask_dice(msam3, o1, g2, shape), "dice_opt_proxy": opt_d})
                    _add(db, case, c, a, pos, parts)
                del state
            if log:
                log(f"collect {case}: {len(ck)} pairs, {time.time() - t0:.0f}s")
    finally:
        cap.remove()
        if geo is not None:
            geo.remove()
        if dtd is not None:
            dtd.remove()
    return db


# ------------------------------------------------------------------------------------------------------------ vectors
def class_vectors(db, volumes, site, r=1.0):
    """({class: {part: V_c}}, alpha) from the pairs of ``volumes`` (None alpha if the site is unreachable).
    Single part: alpha = r * (sum rms(a) / n pairs) / mean_c rms(V_c) (= medical_sam3_steer_test.vectors);
    block: per-part values combined by row-weighted rms (= medical_sam3_click_transfer.class_vecs)."""
    ps = site_parts(site)
    vec = {}
    for c in sorted({c for _, c in db["vsum"]}):
        # summation order as in the research code (fp32 sums): single part = DB insertion (collection) order,
        # block = order of ``volumes``
        if len(ps) == 1:
            keys = [k for k in db["vsum"] if k[1] == c and k[0] in volumes and all(q in db["vsum"][k] for q in ps)]
        else:
            keys = [(v, c) for v in volumes if (v, c) in db["vsum"] and all(q in db["vsum"][(v, c)] for q in ps)]
        n = sum(db["n"][k] for k in keys)
        if n:
            vec[c] = {q: sum(db["vsum"][k][q] for k in keys) / n for q in ps}
    if not vec:
        return {}, None
    if len(ps) == 1:
        q = ps[0]
        ra = sum(db["arms"][v][q] for v in volumes) / sum(db["an"][v] for v in volumes)
        rv = float(np.mean([rms(d[q]) for d in vec.values()]))
    else:
        cnt = [rows_of(next(iter(vec.values()))[q]) for q in ps]
        rv = float(np.mean([rms_all([rms(d[q]) for q in ps], cnt) for d in vec.values()]))
        ra = rms_all([sum(db["arms"][v][q] for v in volumes) / sum(db["an"][v] for v in volumes) for q in ps], cnt)
    if rv < 1e-8:
        return {}, None
    return vec, r * ra / rv


def build_pack(db, site, r=1.0, names=None, info=None):
    """Final pack for ``site`` from all support volumes of the DB (alpha-scaled vectors)."""
    vols = sorted(db["an"])   # as the research ``vectors`` mode
    if site is None:
        return MedicalPack(None, None, {}, db.get("kind", "cmas_text"), dict(names or {}), dict(info or {}))
    vec, alpha = class_vectors(db, vols, site, r)
    if alpha is None:
        raise ValueError(f"site {site} is not reached by the prompt (zero vectors)")
    scaled = {c: {q: (alpha * x).float() for q, x in d.items()} for c, d in vec.items()}
    inf = {"r": r, "volumes": sorted(vols), "pairs": int(sum(db["n"].values()))}
    inf.update(info or {})
    return MedicalPack(site, alpha, scaled, db.get("kind", "cmas_text"), dict(names or {}), inf)


def case_vector(msam3, img2d, text, points, labels=None, site="encoder.0.cross_attn"):
    """Per-case test-time adaptation vector (no optimisation, no annotation beyond the clicks): on ONE slice of the test
    volume, v_case = act(text + clicks) - act(text) at the parts of ``site`` (first detector forward of each pass, as in
    ``collect``). points [(x, y), ...] in pixels, labels 1 positive / 0 negative (default all positive), all in one point
    prompt. Returns (v {part: tensor [.., 256]}, rms_a, rms_v, out): rms of the text-only activation and of v, joint over
    the site's parts (row-weighted, as ``class_vectors``), and Medical-SAM3's output of the text + clicks pass (e.g. kept
    as the clicked slice's prediction via ``segment_volume(outputs=...)``). Scale and apply v like a pack vector."""
    ps = site_parts(site)
    cap = FirstCapture(msam3.detector, ps)
    try:
        frames, shape = msam3.frames(np.asarray(img2d)[None])
        with torch.inference_mode():
            state = msam3.init_state(frames)
            cap.reset(); msam3.detect(state, 0, text); a0 = cap.acts
            cap.reset(); out = msam3.detect(state, 0, text, hw=shape, points=list(points), labels=labels); a1 = cap.acts
            del state
    finally:
        cap.remove()
    v = {q: a1[q] - a0[q] for q in ps}
    cnt = [rows_of(a0[q]) for q in ps]
    return v, rms_all([rms(a0[q]) for q in ps], cnt), rms_all([rms(v[q]) for q in ps], cnt), out


def mean_case_vector(msam3, imgs, text, slice_clicks, site="encoder.0.cross_attn"):
    """Per-case TTA vector from SEVERAL clicked slices of one class: ``case_vector`` on each slice z of ``slice_clicks``
    {z: (points, labels)} (imgs = the volume [D, H, W]), then averaged like a CMAS class vector over its pairs:
    V = mean_z v_z, rms_a = mean_z rms(a_z) (as ``class_vectors``: mean rms(a) over the pairs), rms_v = rms(V) (joint
    over the site's parts). One slice gives exactly ``case_vector``'s v / rms_a / rms_v.
    Returns (V {part: tensor}, rms_a, rms_v, {z: Medical-SAM3 output of that slice's text + clicks pass})."""
    ps = site_parts(site)
    vs, ras, outs = [], [], {}
    for z in sorted(slice_clicks):
        pts, labs = slice_clicks[z]
        v, ra, _, out = case_vector(msam3, imgs[z], text, pts, labs, site)
        vs.append(v)
        ras.append(ra)
        outs[z] = out
    if not vs:
        raise ValueError("no clicked slice")
    V = {q: sum(v[q] for v in vs) / len(vs) for q in ps}
    cnt = [rows_of(V[q]) for q in ps]
    return V, float(sum(ras) / len(ras)), rms_all([rms(V[q]) for q in ps], cnt), outs


# ------------------------------------------------------------------------------------------------------------- search
def loo_search(msam3, db, supports, prompts, sites=SITES, r=1.0, seed=0, log=print, progress=None, subvolume=False,
               slices="middle"):
    """Leave-one-volume-out middle-slice site search. supports / prompts as in ``collect`` (same volumes as the DB).
    Returns {"site": best site or None, "gain": its mean Dice gain, "ranking": [...], "rows": per (site, volume, class)}.
    progress(j, n, site): optional callback before each candidate (site None = the unsteered baseline first).
    subvolume: detector states over the middle slices only, built once per volume and reused for every site (same
    outputs, much faster; see ``_support_state``).
    slices: as in ``collect``: the held-out volume is scored on all its support slices (all held out together); the gain
    is the mean over (volume, class, slice). "middle" = the paper's search."""
    from .pack import MedicalPack, MedicalSteerer
    kind = db.get("kind", "cmas_text")
    names = [n for n, _, _ in supports]
    data = {n: (imgs, gts, support_clicks(gts, list(prompts), seed, slices)) for n, imgs, gts in supports}
    usable = [s for s in sites if any(all(q in v for q in site_parts(s)) for v in db["vsum"].values())]
    rows = []
    states = {}
    if subvolume:
        with torch.inference_mode():
            states = {h: _support_state(msam3, data[h][0], data[h][2], True) for h in names if data[h][2]}
    cands = [None] + usable
    for j, s in enumerate(cands):
        t0 = time.time()
        if progress is not None:
            progress(j, len(cands), s)
        for h in names:
            imgs, gts, ck = data[h]
            vec, alpha = {}, 0.0
            if s is not None:
                vec, alpha = class_vectors(db, [v for v in names if v != h], s, r)
                if alpha is None:
                    rows += [{"site": s, "volume": h, "class_id": c, "slice": z, "alpha": np.nan, "dice": np.nan}
                             for (c, z) in ck]
                    continue
            pack = MedicalPack(s, alpha, {c: {q: alpha * x for q, x in d.items()} for c, d in vec.items()}, kind)
            if subvolume and h not in states:
                continue
            with MedicalSteerer(msam3, pack) as st, torch.inference_mode():
                if subvolume:
                    state, idx, _, shape = states[h]
                else:
                    frames, shape = msam3.frames(imgs)
                    state, idx = msam3.init_state(frames), None
                for (c, z), pt in ck.items():
                    st.set_class(c)
                    zi = z if idx is None else idx[z]
                    if kind == "cmas_text":
                        o = msam3.detect(state, zi, prompts[c])
                    else:
                        o = msam3.detect(state, zi, None, pt, shape)
                    st.off()
                    g = gts[z] == c
                    pred = msam3.mask_of(o, shape)
                    rows.append({"site": s, "volume": h, "class_id": c, "slice": z, "alpha": alpha,
                                 "dice": float(2 * (g & pred).sum() / (g.sum() + pred.sum()))})
                del state
        if log:
            x = [rw["dice"] for rw in rows if rw["site"] == s]
            log(f"{s or 'none'}: slice Dice {np.nanmean(x):.4f} ({time.time() - t0:.0f}s)")
    states.clear()
    base = {(rw["volume"], rw["class_id"], rw["slice"]): rw["dice"] for rw in rows if rw["site"] is None}
    ranking = []
    for s in usable:
        d = [rw["dice"] - base[(rw["volume"], rw["class_id"], rw["slice"])] for rw in rows if rw["site"] == s]
        d = [x for x in d if not np.isnan(x)]
        if not d:
            continue
        al = [rw["alpha"] for rw in rows if rw["site"] == s and not np.isnan(rw["alpha"])]
        per_vol = {}
        for rw in rows:
            if rw["site"] == s and not np.isnan(rw["dice"]):
                per_vol.setdefault(rw["volume"], []).append(rw["dice"] - base[(rw["volume"], rw["class_id"], rw["slice"])])
        ranking.append({"site": s, "delta": float(np.mean(d)), "alpha_mean": float(np.mean(al)) if al else None,
                        "up": int(sum(x > 0 for x in d)), "down": int(sum(x < 0 for x in d)), "n": len(d),
                        "vols_up": int(sum(np.mean(v) > 0 for v in per_vol.values()))})
    ranking.sort(key=lambda x: -x["delta"])
    best = ranking[0] if ranking else None
    return {"site": best["site"] if best and best["delta"] > 0 else None, "gain": best["delta"] if best else None,
            "ranking": ranking, "rows": rows}


def build(msam3, supports, prompts, kind="cmas_text", sites=SITES, r=1.0, seed=0, log=print, slices="middle",
          optimise=True, clicks=None):
    """collect -> loo_search -> build_pack. Returns (pack, db, search). slices / optimise / clicks: see ``collect``
    (defaults: the paper's middle slice and optimised click)."""
    db = collect(msam3, supports, prompts, kind, sites, seed, log=log, slices=slices, optimise=optimise, clicks=clicks)
    res = loo_search(msam3, db, supports, prompts, sites, r, seed, log=log, slices=slices)
    info = {"site_rule": "loo (volumes)", "loo_gain": res["gain"], "ranking": res["ranking"][:10], "slices": slices}
    pack = build_pack(db, res["site"], r, names=dict(prompts), info=info)
    return pack, db, res
