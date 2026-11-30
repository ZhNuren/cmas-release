"""iSAID-5i few-shot example: 5 iSAID-train support patches per class -> CMAS -> val patches where SAM3 text-only finds
nothing.

    python examples/isaid_fewshot.py --checkpoint sam3.pt --isaid_root /path/to/iSAID_patches [--out outputs/isaid] \
        [--site loo|paper|<site>] [--classes ship,"soccer ball field"]

iSAID / DOTA are for academic use only, so neither images nor masks are in this repository: download the official
iSAID-5i release of SDM-Net (Yao et al., TGRS 2021; 256x256 patches) yourself. Expected layout under --isaid_root:
    {train,val}/images/<patch>.png
    {train,val}/semantic_png/<patch>_instance_color_RGB.png   (single-channel labels, value = iSAID class id + 1)
examples/data/isaid_examples.json lists the tasks, support patches and query patches (names and class ids only).
As in the paper, each iSAID-5i fold is one task: the 5 supports of each of its 5 classes give one site (leave-one-support-out
over the 25 units with --site loo; --site paper, the default here, = the fold's published site: encoder.1 for fold 0,
encoder.3.self_attn for fold 2) and one alpha (always from the supports); V_c is per class. Why not LOO by default:
with 5 classes the top sites are near-tied (fold 2: three sites within 0.01 Dice) and the click optimisation is
GPU-nondeterministic, so a fresh collection can flip the pick (we saw fold 2 pick encoder.2.mlp, which fails on soccer
ball field). Query patches are listed for the showcase classes (ship, basketball court, soccer ball field); --classes restricts the
folds and queries to those classes.
--pack applies saved packs instead of building them (no support patches needed), e.g. the paper's own fold packs:
--pack "assets/packs/isaid5i_fold{fold}.pt" ({fold} = the task's iSAID-5i fold).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fewshot_common import apply, build, parse_site, summarize  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "isaid_examples.json")



DEFAULT_CKPT = "checkpoints/sam3.pt"   # docs/DATA.md layout (relative to the working directory)

def load(root, split, patch, cls):
    ip = os.path.join(root, split, "images", patch + ".png")
    mp = os.path.join(root, split, "semantic_png", patch + "_instance_color_RGB.png")
    for p in (ip, mp):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}: --isaid_root must point to the SDM iSAID-5i patches (see --help)")
    lab = np.array(Image.open(mp))
    if lab.ndim != 2:
        raise SystemExit(f"{mp}: expected a single-channel label image")
    return np.asarray(Image.open(ip).convert("RGB")), lab == cls + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=os.environ.get("CMAS_SAM3_CKPT") or (DEFAULT_CKPT if os.path.isfile(DEFAULT_CKPT) else None))
    ap.add_argument("--isaid_root", default=os.environ.get("CMAS_ISAID_ROOT", "data/isaid5i/iSAID_patches"),
                    help="SDM iSAID-5i patches (default: $CMAS_ISAID_ROOT or data/isaid5i/iSAID_patches, docs/DATA.md)")
    ap.add_argument("--out", default="outputs/isaid_fewshot")
    ap.add_argument("--site", default="paper", help="paper (default: the fold's published site) | loo | any site name")
    ap.add_argument("--classes", default="", help="comma list of class names (default: all in the json)")
    ap.add_argument("--pack", default="", help="apply this saved pack instead of building one; '{fold}' in the path is "
                    "replaced by the task's iSAID-5i fold (e.g. assets/packs/isaid5i_fold{fold}.pt)")
    a = ap.parse_args()
    site = parse_site(a.site)
    if not a.checkpoint:
        raise SystemExit("pass --checkpoint /path/to/sam3.pt or set CMAS_SAM3_CKPT")
    d = json.load(open(DATA))
    want = set(a.classes.split(",")) if a.classes else None

    from cmas import Sam3Adapter, SteeringPack, Support
    sam = None
    totals = []
    for t in d["tasks"]:
        classes = t["classes"]
        if want and not any(c["name"] in want for c in classes):
            continue
        task = {}
        for c in (classes if not a.pack else []):   # supports of ALL classes of the fold (the task), as in the paper
            sups = []
            for sp in c["supports"]:
                img, m = load(a.isaid_root, sp["split"], sp["patch"], c["isaid_id"])
                sups.append(Support(c["prompt"], img, m, name=sp["patch"]))
            task[c["prompt"]] = sups
        queries = []
        for c in classes:
            if want and c["name"] not in want:
                continue
            for q in c["queries"]:
                img, m = load(a.isaid_root, q["split"], q["patch"], c["isaid_id"])
                queries.append((c["prompt"], q["patch"], img, m, q["paper"]))
        out = os.path.join(a.out, f"fold{t['isaid5i_fold']}")
        os.makedirs(out, exist_ok=True)
        if sam is None:
            sam = Sam3Adapter.load(a.checkpoint)
        if a.pack:
            path = a.pack.replace("{fold}", str(t["isaid5i_fold"]))
            pack = SteeringPack.load(path)
            missing = [p for p, *_ in queries if p not in pack.vectors]
            if missing:
                raise SystemExit(f"{path} has no vector for {sorted(set(missing))}")
            info = {"site_rule": f"saved pack {path}", "site": pack.site, "alpha": pack.alpha}
            print(f"\n=== iSAID-5i fold {t['isaid5i_fold']}: {path} (site {pack.site}, alpha {pack.alpha})")
        else:
            print(f"\n=== iSAID-5i fold {t['isaid5i_fold']} task: {', '.join(task)} ({sum(map(len, task.values()))} supports)")
            t0 = time.time()
            pack, info = build(sam, task, t["paper"]["site"] if site == "paper" else site, out)
            print(f"built in {time.time() - t0:.0f}s: site {pack.site}, alpha {pack.alpha}")
        totals.append(summarize(apply(sam, pack, queries, out), info, out))
    n = sum(x["n_queries"] for x in totals)
    print(f"\nALL: {n} queries, text-only empty {sum(x['text_empty'] for x in totals)}, empty -> IoU >= 0.5 with CMAS "
          f"{sum(x['empty_to_iou>=0.5'] for x in totals)}")

if __name__ == "__main__":
    main()
