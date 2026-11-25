"""LVIS few-shot example: 5 LVIS-train support images per class -> CMAS -> query images where SAM3 text-only finds nothing.

    python examples/lvis_fewshot.py --checkpoint sam3.pt [--cache ~/.cache/cmas_lvis] [--out outputs/lvis] \
        [--site loo|paper|<site>] [--classes thermometer,pastry]

The classes, support masks (LVIS v1 annotations, CC BY 4.0, as compressed RLE) and query ids are in
examples/data/lvis_examples.json. Images are downloaded from images.cocodataset.org into --cache (COCO images keep their
Flickr licences; they are not part of this repository).

All selected classes form ONE task, as in the paper: one site (leave-one-support-out over all (class, support) units with
--site loo, the default; --site paper = encoder.3.self_attn, the site all 10 LVIS-92i folds chose) and one alpha;
only V_c is per class. Writes one PNG per query [query | ground truth | text-only | text + CMAS], summary.json, pack.pt.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fewshot_common import apply, build, parse_site, summarize  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lvis_examples.json")



DEFAULT_CKPT = "checkpoints/sam3.pt"   # docs/DATA.md layout (relative to the working directory)

def decode_rle(r):
    import pycocotools.mask as mu
    return mu.decode({"size": r["size"], "counts": r["counts"].encode()}).astype(bool)


def fetch(entry, cache):
    path = os.path.join(cache, entry["file"])
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        for k in range(4):
            try:
                urllib.request.urlretrieve(entry["url"], path + ".part")
                os.replace(path + ".part", path)
                break
            except OSError as e:
                if k == 3:
                    raise SystemExit(f"download failed: {entry['url']} ({e})")
                time.sleep(2 * (k + 1))
    img = np.asarray(Image.open(path).convert("RGB"))
    if img.shape[:2] != (entry["height"], entry["width"]):
        raise SystemExit(f"{path}: size {img.shape[:2]} != annotation {(entry['height'], entry['width'])}")
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=os.environ.get("CMAS_SAM3_CKPT") or (DEFAULT_CKPT if os.path.isfile(DEFAULT_CKPT) else None))
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/cmas_lvis"))
    ap.add_argument("--out", default="outputs/lvis_fewshot")
    ap.add_argument("--site", default="loo", help="loo (default) | paper (encoder.3.self_attn) | any site name")
    ap.add_argument("--classes", default="", help="comma list of LVIS names (default: all in the json)")
    ap.add_argument("--download_only", action="store_true")
    a = ap.parse_args()
    site = parse_site(a.site)
    d = json.load(open(DATA))
    classes = [c for c in d["classes"] if not a.classes or c["name"] in a.classes.split(",")]
    print(f"downloading {sum(len(c['supports']) + len(c['queries']) for c in classes)} COCO images to {a.cache} ...")
    imgs = {e["file"]: fetch(e, a.cache) for c in classes for e in c["supports"] + c["queries"]}
    if a.download_only:
        return
    if not a.checkpoint:
        raise SystemExit("pass --checkpoint /path/to/sam3.pt or set CMAS_SAM3_CKPT")

    from cmas import Sam3Adapter, Support
    os.makedirs(a.out, exist_ok=True)
    sam = Sam3Adapter.load(a.checkpoint)
    task = {c["prompt"]: [Support(c["prompt"], imgs[s["file"]], decode_rle(s["mask_rle"]), name=s["file"])
                          for s in c["supports"]] for c in classes}
    t0 = time.time()
    pack, info = build(sam, task, site, a.out)
    print(f"built in {time.time() - t0:.0f}s: site {pack.site}, alpha {pack.alpha}")
    queries = [(c["prompt"], q["file"], imgs[q["file"]], decode_rle(q["mask_rle"]), q["paper"])
               for c in classes for q in c["queries"]]
    summarize(apply(sam, pack, queries, a.out), info, a.out)


if __name__ == "__main__":
    main()
