"""Shared code of the few-shot examples (lvis_fewshot.py, isaid_fewshot.py): build CMAS for a task, apply it to queries,
render side-by-side panels and report IoU."""
import json
import os

import numpy as np
from PIL import Image, ImageDraw

from cmas import SITES, Steerer, build_cmas, build_pack, collect_supports, predict

FIXED_PAPER_SITE = "encoder.3.self_attn"   # the site all 10 LVIS-92i folds chose


def iou(pred, gt):
    u = int((pred | gt).sum())
    return float((pred & gt).sum() / u) if u else 1.0


def _tint(image, mask, color):
    a = np.asarray(image).astype(np.float32).copy()
    if mask is not None and mask.any():
        a[mask] = 0.45 * a[mask] + 0.55 * np.array(color, np.float32)
    return Image.fromarray(a.astype(np.uint8))


def panel(image, gt, text_pred, cmas_pred, title, height=320):
    """[query | ground truth | text-only | text + CMAS] with captions."""
    tiles = [(Image.fromarray(image), "query"), (_tint(image, gt, (250, 200, 40)), "ground truth"),
             (_tint(image, text_pred.mask.cpu().numpy(), (40, 120, 230)),
              "text-only: " + ("EMPTY" if text_pred.empty else f"IoU {iou(text_pred.mask.cpu().numpy(), gt):.2f}")),
             (_tint(image, cmas_pred.mask.cpu().numpy(), (40, 200, 70)),
              "text + CMAS: " + ("EMPTY" if cmas_pred.empty else f"IoU {iou(cmas_pred.mask.cpu().numpy(), gt):.2f}"))]
    w = round(image.shape[1] * height / image.shape[0])
    tiles = [(t.resize((w, height), Image.BILINEAR), c) for t, c in tiles]
    bar, top = 22, 24
    out = Image.new("RGB", (4 * w + 3 * 6, height + bar + top), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((4, 5), title, fill=(0, 0, 0))
    for k, (t, c) in enumerate(tiles):
        x = k * (w + 6)
        out.paste(t, (x, top))
        d.text((x + 4, top + height + 5), c, fill=(0, 0, 0))
    return out


def parse_site(s):
    """'loo' | 'paper' (LVIS: encoder.3.self_attn; iSAID: the fold's published site) | a site name."""
    if s in ("loo", "paper"):
        return s
    if s not in SITES:
        raise SystemExit(f"--site must be 'loo', 'paper' or one of the 54 sites, got {s!r}")
    return s


def build(sam, task, site, out_dir, log=print):
    """task {prompt: [Support]} (not collected yet) -> SteeringPack (saved to out_dir/pack.pt), search summary."""
    collect_supports(sam, [s for ss in task.values() for s in ss], log=log)
    if site == "loo":
        pack, res = build_cmas(sam, task, log=None)
        info = {"site_rule": "leave-one-support-out" if res else "default (< 3 supports)", "site": pack.site,
                "alpha": pack.alpha, "loo_gain": res.gain if res else None,
                "top_sites": [(x["site"], round(x["delta"], 4)) for x in res.ranking[:5]] if res else None}
    else:
        s = FIXED_PAPER_SITE if site == "paper" else site
        pack = build_pack(task, s, info={"site_rule": "fixed"})
        info = {"site_rule": "fixed", "site": pack.site, "alpha": pack.alpha}
    pack.save(os.path.join(out_dir, "pack.pt"))
    info["supports"] = {p: [{"name": s.name, "text_dice": s.base_dice, "opt_click_dice": s.opt_dice, "usable": s.valid}
                            for s in ss] for p, ss in task.items()}
    return pack, info


def apply(sam, pack, queries, out_dir, log=print):
    """queries: [(prompt, name, image uint8 HxWx3, gt bool HxW, paper dict)] -> rows; writes <out_dir>/<name>.png."""
    steerer = Steerer(sam, pack)
    rows = []
    try:
        for prompt, name, image, gt, paper in queries:
            state = sam.encode(image)
            t, c = predict(sam, state, prompt), predict(sam, state, prompt, steerer)
            tm, cm = t.mask.cpu().numpy(), c.mask.cpu().numpy()
            row = {"prompt": prompt, "query": name, "text_empty": t.empty, "text_iou": round(iou(tm, gt), 4),
                   "cmas_empty": c.empty, "cmas_iou": round(iou(cm, gt), 4), "cmas_instances": len(c.scores),
                   "paper": paper}
            rows.append(row)
            png = os.path.join(out_dir, f"{prompt.replace(' ', '_')}__{os.path.splitext(os.path.basename(name))[0]}.png")
            panel(image, gt, t, c, f"'{prompt}'  {name}").save(png)
            text_s = "EMPTY    " if t.empty else "IoU %.3f" % row["text_iou"]
            cmas_s = "EMPTY" if c.empty else "IoU %.3f" % row["cmas_iou"]
            log(f"{prompt!r:24s} {name:40s} text-only {text_s} -> CMAS {cmas_s}")
    finally:
        steerer.remove()
    return rows


def summarize(rows, info, out_dir, log=print):
    n = len(rows)
    flips = sum(r["text_empty"] and not r["cmas_empty"] for r in rows)
    good = sum(r["text_empty"] and r["cmas_iou"] >= 0.5 for r in rows)
    summary = {"n_queries": n, "text_empty": sum(r["text_empty"] for r in rows),
               "empty_to_nonempty": flips, "empty_to_iou>=0.5": good,
               "mean_iou_text": round(float(np.mean([r["text_iou"] for r in rows])), 4),
               "mean_iou_cmas": round(float(np.mean([r["cmas_iou"] for r in rows])), 4), "build": info, "queries": rows}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    alpha = "n/a" if info["alpha"] is None else f"{info['alpha']:.3f}"
    log(f"\nsite {info['site']} alpha {alpha} ({info['site_rule']}"
        + (f", LOO gain {info['loo_gain']:+.3f})" if info.get("loo_gain") is not None else ")"))
    log(f"{n} queries: text-only empty {summary['text_empty']}, empty -> non-empty with CMAS {flips}, "
        f"empty -> IoU >= 0.5 {good}; mean IoU text {summary['mean_iou_text']:.3f} -> CMAS {summary['mean_iou_cmas']:.3f}")
    log(f"panels and summary.json in {out_dir}")
    return summary
