"""Minimal CMAS API example: build a steering pack from a folder of (image, mask) pairs, apply it to a folder of queries.

    python examples/build_and_apply.py --checkpoint sam3.pt --prompt "rubber band" \
        --supports path/to/supports --queries path/to/queries --out outputs/rubber_band

Support folder: <name>.jpg|.png + <name>_mask.png (non-zero = the object) for each support.
Writes <out>/pack.pt, <out>/<query>_text.png and <out>/<query>_cmas.png (mask overlays) and prints a summary.
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image

from cmas import Sam3Adapter, SteeringPack, Steerer, Support, build_cmas, collect_supports, predict

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")



DEFAULT_CKPT = "checkpoints/sam3.pt"   # docs/DATA.md layout (relative to the working directory)

def load_supports(folder, prompt):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "*"))):
        stem, ext = os.path.splitext(p)
        if ext.lower() not in IMG_EXT or stem.endswith("_mask"):
            continue
        m = stem + "_mask.png"
        if not os.path.exists(m):
            print(f"skip {p}: no {os.path.basename(m)}")
            continue
        img = np.asarray(Image.open(p).convert("RGB"))
        mask = np.asarray(Image.open(m).convert("L").resize(img.shape[1::-1], Image.NEAREST)) > 0
        out.append(Support(prompt, img, mask, name=os.path.basename(p)))
    return out


def save_overlay(image, mask, path, color=(40, 200, 70)):
    a = np.asarray(image).astype(np.float32)
    a[mask] = 0.5 * a[mask] + 0.5 * np.array(color, np.float32)
    Image.fromarray(a.astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.environ.get("CMAS_SAM3_CKPT") or (DEFAULT_CKPT if os.path.isfile(DEFAULT_CKPT) else None), required=not (os.environ.get("CMAS_SAM3_CKPT") or os.path.isfile(DEFAULT_CKPT)))
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--supports", help="folder of image + _mask.png pairs (omit with --pack)")
    ap.add_argument("--pack", help="reuse a saved steering pack instead of building one")
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_side", type=int, default=1024, help="downscale supports for the click optimisation (0 = off)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sam = Sam3Adapter.load(a.checkpoint)

    if a.pack:
        pack = SteeringPack.load(a.pack)
    else:
        sups = load_supports(a.supports, a.prompt)
        collect_supports(sam, sups, max_side=a.max_side or None)
        pack, res = build_cmas(sam, {a.prompt: sups})
        pack.save(os.path.join(a.out, "pack.pt"))
        print(f"site {pack.site}, alpha {pack.alpha}" + (f", LOO gain {res.gain:+.3f}" if res else " (default site)"))

    steerer = Steerer(sam, pack)
    for p in sorted(glob.glob(os.path.join(a.queries, "*"))):
        if os.path.splitext(p)[1].lower() not in IMG_EXT:
            continue
        img = np.asarray(Image.open(p).convert("RGB"))
        state = sam.encode(img)
        text = predict(sam, state, a.prompt)
        cmas = predict(sam, state, a.prompt, steerer)
        stem = os.path.splitext(os.path.basename(p))[0]
        save_overlay(img, text.mask.cpu().numpy(), os.path.join(a.out, f"{stem}_text.png"), (40, 120, 230))
        save_overlay(img, cmas.mask.cpu().numpy(), os.path.join(a.out, f"{stem}_cmas.png"))
        print(f"{stem}: text-only {len(text.scores)} instance(s){' (EMPTY)' if text.empty else ''} | "
              f"CMAS {len(cmas.scores)} instance(s){' (EMPTY)' if cmas.empty else ''}")


if __name__ == "__main__":
    main()
