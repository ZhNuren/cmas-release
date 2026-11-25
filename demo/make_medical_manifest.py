"""Build the LOCAL manifest for demo/medical_app.py (Medical-SAM3 + CMAS, precomputed 3D predictions).

    python demo/make_medical_manifest.py --config /path/medical_demo_config.json --out /path/medical_demo_manifest.json

The config names, per dataset, the test images (npz 'imgs', 'spacing'), the ground truth (npz 'gts'; either in the
image npz or in a separate gt_dir), the two prediction dirs (npz 'segs', label = class id; text-only and text + CMAS)
and the prompts json (class id -> [name, ...]), plus a list of highlighted cases:

    {"datasets": {"RAOS": {"modality": "CT", "title": "...", "img_dir": ..., "gt_dir": ... | null, "text_dir": ...,
                           "cmas_dir": ..., "prompts": ..., "prompts_key": "CT_RAOS"}, ...},
     "highlights": [{"dataset": "RAOS", "case": "<npz stem>", "organs": [class ids], "note": "..."}, ...]}

The builder computes the per-case per-class 3D Dice (text-only and text + CMAS vs GT) of every test case, so the
demo shows the numbers of the stored predictions. No images or predictions are copied; the manifest holds paths only.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def _dice_case(args):
    name, cfg, stem = args
    gt = np.load(os.path.join(cfg["gt_dir"] or cfg["img_dir"], stem + ".npz"))["gts"]
    out = {}
    for arm in ("text", "cmas"):
        p = np.load(os.path.join(cfg[arm + "_dir"], stem + ".npz"))["segs"]
        assert p.shape == gt.shape, (stem, arm, p.shape, gt.shape)
        res = {}
        gb, pb = np.bincount(gt.ravel(), minlength=256), np.bincount(p.ravel(), minlength=256)
        both = np.bincount(gt.ravel()[gt.ravel() == p.ravel()], minlength=256)
        for k in range(1, 256):
            sg, sq = int(gb[k]), int(pb[k])
            if sg or sq:
                res[str(k)] = {"dice": round(2 * int(both[k]) / (sg + sq), 4), "gt_vox": sg, "pred_vox": sq}
        out[arm] = res
    return name, stem, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    man = {"datasets": {}, "cases": []}
    jobs = []
    for name, d in cfg["datasets"].items():
        pr = json.load(open(d["prompts"]))[d["prompts_key"]]
        classes = {k: (v[0] if isinstance(v, list) else v) for k, v in pr.items() if k.isdigit()}
        man["datasets"][name] = dict(d, classes=classes)
        stems = sorted(f[:-4] for f in os.listdir(d["text_dir"]) if f.endswith(".npz"))
        missing = [s for s in stems if not os.path.exists(os.path.join(d["cmas_dir"], s + ".npz"))]
        assert not missing, f"{name}: {len(missing)} cases without a CMAS prediction"
        jobs += [(name, d, s) for s in stems]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_dice_case, jobs))
    hl = {(h["dataset"], h["case"]): h for h in cfg.get("highlights", [])}
    for name, stem, dice in res:
        h = hl.get((name, stem))
        man["cases"].append({"dataset": name, "case": stem, "dice": dice, "highlight": h is not None,
                             "organs": [str(k) for k in h["organs"]] if h else None, "note": h["note"] if h else ""})
    order = {k: i for i, k in enumerate(hl)}
    man["cases"].sort(key=lambda c: (not c["highlight"], order.get((c["dataset"], c["case"]), 0), c["dataset"], c["case"]))
    json.dump(man, open(a.out, "w"))
    print(f"{len(man['cases'])} cases ({sum(c['highlight'] for c in man['cases'])} highlighted) -> {a.out}")


if __name__ == "__main__":
    main()
