"""MoCA-Mask (video camouflaged animals) with CMAS: the paper's Table-2 setting, SAM3's image model frame by frame.

  apply   : the shipped pack (assets/packs/moca_animal.pt, the paper's K = 5 vector: site encoder.4, alpha 3.244) on the
            annotated test frames -> text-only vs text + CMAS, prompt "animal", SAM3's default output (score > 0.5).
  rebuild : rebuild the pack from the paper's 5 support frames (middle annotated frame of the first 5 training videos in the
            seed-42 order; optimised click; leave-one-frame-out site search over the 54 sites) -> <out>/rebuild/pack.pt
            and search.json; --apply then tests the rebuilt pack. The click optimisation is not bit-deterministic on GPU and
            with 5 frames the search can flip: 3 of 5 fresh collections picked the paper's encoder.4, the others encoder.1 / encoder.3;
            fresh vectors scored Dice@0.5 .32-.60 vs the shipped vector's .622. --site paper
            fixes the site (alpha still from the supports).
  score   : (re-)score prediction folders written by apply (also works without torch, e.g. in an env with py_sod_metrics).

Scoring (as Table 2): Dice@0.5 = Dice of the binary default output per frame (empty prediction and empty GT = 1), averaged
per video, then over the videos (SLT-Net protocol). With py_sod_metrics installed (`pip install -e ".[moca]"`, best in a
separate environment because it pulls opencv-python-headless) also S_alpha, F_beta^w, E_phi, MAE and mDice / mIoU (mean
over 256 thresholds of the saved uint8 soft maps), else they are skipped. The paper computed Dice@0.5 from its saved uint8
maps (> 127, i.e. probability >= 128/255); that variant is printed too (Dice@0.5*): it differs from the binary default
output only on pixels with probability in (0.5, 128/255] (full test set: .62155 vs .62150 for CMAS).

    python examples/moca_example.py apply --checkpoint checkpoints/sam3.pt [--moca_root data/moca/MoCA_Video] [--max_videos 2]
    python examples/moca_example.py rebuild --checkpoint checkpoints/sam3.pt [--apply]
    python examples/moca_example.py score --out outputs/moca

Writes <out>/<arm>/maps/<video>/<frame>.png (uint8 soft default-output map, the paper's prediction format),
<out>/<arm>/masks/<video>/<frame>.png (binary default output), <out>/panels/*.png ([frame | GT | text-only | text + CMAS],
first annotated frame of each video), <out>/summary.json. Time (RTX 5090): ~0.25 s per frame for both arms (~3 min for the 745 test frames); rebuild ~1 min.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import moca_common as MC  # noqa: E402

DEFAULT_CKPT = "checkpoints/sam3.pt"   # docs/DATA.md layout (relative to the working directory)
SHIPPED_PACK = os.path.join(os.path.dirname(HERE), "assets", "packs", "moca_animal.pt")
PAPER = {"text": {"Dice@0.5": 0.351, "mDice": 0.341}, "cmas": {"Dice@0.5": 0.622, "mDice": 0.608},
         "site": "encoder.4", "alpha": 3.244}


def save_png(a, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(a).save(path)


def apply(sam, pack, root, out, videos=None, max_videos=None, panels=1, log=print):
    from cmas import Steerer
    from fewshot_common import panel
    frames = MC.test_frames(root, videos)
    if max_videos:
        frames = dict(list(frames.items())[:max_videos])
    if MC.PROMPT not in pack.vectors and pack.site is not None:
        raise SystemExit(f"the pack has no vector for {MC.PROMPT!r} (prompts {pack.prompts})")
    steerer = Steerer(sam, pack)
    t0, n = time.time(), 0
    try:
        for v, fr in frames.items():
            for k, (stem, ip, gp) in enumerate(fr):
                im = MC.load_rgb(ip)
                state = sam.encode(im)
                res = {"text": MC.run_frame(sam, im, MC.PROMPT, None, state),
                       "cmas": MC.run_frame(sam, im, MC.PROMPT, steerer, state)}
                for arm, (pred, soft) in res.items():
                    save_png(MC.to_uint8(soft), os.path.join(out, arm, "maps", v, stem + ".png"))
                    save_png(pred.mask.cpu().numpy().astype(np.uint8) * 255, os.path.join(out, arm, "masks", v, stem + ".png"))
                if k < panels:
                    gt = MC.load_gt(gp, im.shape[1::-1])
                    os.makedirs(os.path.join(out, "panels"), exist_ok=True)
                    panel(im, gt, res["text"][0], res["cmas"][0], f"'{MC.PROMPT}'  {v}/{stem}").save(
                        os.path.join(out, "panels", f"{v}__{stem}.png"))
                n += 1
            log(f"{v}: {len(fr)} frames ({n} total, {time.time() - t0:.0f}s)")
    finally:
        steerer.remove()
    return list(frames)


def score(root, out, videos, log=print):
    summary = {}
    for arm in ("text", "cmas"):
        r = MC.score_dir(root, os.path.join(out, arm, "maps"), os.path.join(out, arm, "masks"), videos)
        r.pop("per_frame_dice")
        summary[arm] = r
    t, c = summary["text"], summary["cmas"]
    log(f"\n{t['videos']} videos / {t['frames']} frames, prompt {MC.PROMPT!r}, video-averaged:")
    keys = ["Dice@0.5", "empty_frames"] + [k for k in ("S_alpha", "F_beta_w", "E_phi", "MAE", "mDice", "mIoU") if k in t]
    for k in keys:
        log(f"  {k:12s} text-only {t[k]:.3f}  ->  text + CMAS {c[k]:.3f}")
    log(f"  {'Dice@0.5*':12s} text-only {t['Dice@0.5_from_uint8_maps']:.4f}  ->  text + CMAS {c['Dice@0.5_from_uint8_maps']:.4f}"
        "   (* the paper's computation: saved uint8 maps > 127, i.e. p >= 128/255 instead of p > 0.5)")
    if "sod_metrics" in t:
        log("  S_alpha / F_beta^w / E_phi / mDice: " + t["sod_metrics"])
    if t["videos"] == 16:
        log(f"  paper (Table 2): Dice@0.5 text-only {PAPER['text']['Dice@0.5']} -> CMAS {PAPER['cmas']['Dice@0.5']}, "
            f"mDice {PAPER['text']['mDice']} -> {PAPER['cmas']['mDice']}")
    return summary


def supports(root, k, seed):
    from cmas import Support
    out = []
    for v, ip, gp in MC.train_pairs(root, k, seed):
        im = MC.load_rgb(ip)
        out.append(Support(MC.PROMPT, im, MC.load_gt(gp, im.shape[1::-1]), name=f"{v}/{os.path.basename(gp)}"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["apply", "rebuild", "score"])
    ap.add_argument("--checkpoint", default=os.environ.get("CMAS_SAM3_CKPT") or (DEFAULT_CKPT if os.path.isfile(DEFAULT_CKPT) else None))
    ap.add_argument("--moca_root", default=os.environ.get("CMAS_MOCA_ROOT", MC.DEFAULT_ROOT),
                    help="unpacked MoCA_Video folder (default: $CMAS_MOCA_ROOT or data/moca/MoCA_Video, docs/DATA.md)")
    ap.add_argument("--pack", default=SHIPPED_PACK, help="apply: steering pack (default: the shipped paper pack)")
    ap.add_argument("--out", default="outputs/moca")
    ap.add_argument("--videos", default="", help="comma list of test videos (default: all 16)")
    ap.add_argument("--max_videos", type=int, default=None, help="only the first N test videos (quick run)")
    ap.add_argument("--panels", type=int, default=1, help="panels per video (first N annotated frames)")
    ap.add_argument("--K", type=int, default=5, help="rebuild: number of support frames (paper: 5)")
    ap.add_argument("--seed", type=int, default=42, help="rebuild: order of the training videos (paper: 42)")
    ap.add_argument("--site", default="loo", help="rebuild: loo (default: leave-one-frame-out search over the 54 sites) | "
                    "paper (encoder.4) | any site name")
    ap.add_argument("--apply", action="store_true", help="rebuild: then apply the rebuilt pack to the test frames")
    a = ap.parse_args()
    root = MC.resolve_root(a.moca_root)
    videos = [v for v in a.videos.split(",") if v] or None
    os.makedirs(a.out, exist_ok=True)

    if a.mode == "score":
        done = sorted(os.listdir(os.path.join(a.out, "text", "maps")))
        summary = score(root, a.out, [v for v in done if not videos or v in videos])
        json.dump(summary, open(os.path.join(a.out, "summary_scores.json"), "w"), indent=1)
        return
    if not a.checkpoint:
        raise SystemExit("pass --checkpoint /path/to/sam3.pt or set CMAS_SAM3_CKPT")
    from cmas import Sam3Adapter, SteeringPack, build_cmas, collect_supports
    sam = Sam3Adapter.load(a.checkpoint)
    info = {"mode": a.mode, "moca_root": root, "prompt": MC.PROMPT}
    out = a.out
    if a.mode == "rebuild":
        out = os.path.join(a.out, "rebuild")
        os.makedirs(out, exist_ok=True)
        sups = supports(root, a.K, a.seed)
        t0 = time.time()
        collect_supports(sam, sups)      # full resolution, as in the paper (MoCA frames are 1280x720 or smaller)
        if a.site == "loo":
            pack, res = build_cmas(sam, {MC.PROMPT: sups})
        else:                            # fixed site (e.g. the paper's encoder.4); alpha still by the magnitude-matching rule
            from cmas import build_pack
            pack, res = build_pack({MC.PROMPT: sups}, PAPER["site"] if a.site == "paper" else a.site,
                                   info={"site_rule": "fixed"}), None
        pack.info.update({"dataset": "MoCA-Mask", "K": a.K, "seed": a.seed})
        pack.save(os.path.join(out, "pack.pt"))
        search = {"site": pack.site, "alpha": pack.alpha, "loo_gain": res.gain if res else None,
                  "ranking": res.ranking if res else None, "units": res.units if res else None,
                  "supports": [{"name": s.name, "text_dice": s.base_dice, "opt_click_dice": s.opt_dice, "usable": s.valid,
                                "click": s.click} for s in sups], "seconds": round(time.time() - t0)}
        json.dump(search, open(os.path.join(out, "search.json"), "w"), indent=1)
        print(f"rebuilt in {time.time() - t0:.0f}s: site {pack.site}, alpha {pack.alpha}, LOO gain "
              f"{search['loo_gain']} (paper: {PAPER['site']}, alpha {PAPER['alpha']}, LOO gain +0.333)")
        info.update(search={k: search[k] for k in ("site", "alpha", "loo_gain")})
        if not a.apply:
            return
    else:
        pack = SteeringPack.load(a.pack)
        info["pack"] = os.path.abspath(a.pack)
    alpha = "n/a" if pack.alpha is None else f"{pack.alpha:.3f}"
    print(f"pack: site {pack.site}, alpha {alpha}, prompts {pack.prompts}")
    done = apply(sam, pack, root, out, videos, a.max_videos, a.panels)
    summary = score(root, out, done)
    summary.update(info=info, site=pack.site, alpha=pack.alpha, paper=PAPER)
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"maps, masks, panels and summary.json in {out}")


if __name__ == "__main__":
    main()
