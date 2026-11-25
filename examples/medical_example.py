"""Medical-SAM3 + CMAS on RAOS / MRISegmenter / ToothFairy2 test volumes (the paper's setting).

  apply    : the shipped paper vectors (assets/packs_medical) on test volumes -> text-only vs text + CMAS, official DSC / NSD;
             --reverse adds the click arms (click only, click + reverse vector, text + click; one random GT click per
             class on every slice containing it).
  rebuild  : rebuild the vectors from the paper's 5 support volumes (middle slice per class, optimised click, leave-one-
             volume-out site search) -> <out>/pack.pt (+ search.json); --apply then tests the rebuilt pack.
Needs MEDICAL_SAM3_ROOT (Medical-SAM3 clone) and CMAS_MEDSAM3_CKPT (checkpoint_3D_checkpoint8.pt) or --root / --checkpoint,
and the data layout of docs/DATA.md (--data_root or CMAS_RAOS_ROOT / CMAS_MRISEG_ROOT / CMAS_TOOTHFAIRY2_ROOT / CMAS_DATA_ROOT).

    python examples/medical_example.py apply --dataset RAOS --max_cases 5 --out outputs/medical
    python examples/medical_example.py apply --dataset MRISEG --cases MR_MRISEG_test_002_VEN --reverse
    python examples/medical_example.py rebuild --dataset RAOS --out outputs/medical [--kind reverse_click] [--apply --max_cases 5]
Time (RTX 5090): ~10-15 min per volume and arm (one detector pass per slice and class); rebuild ~1.5 h (collection
~15 min, site search over 54 sites ~1 h).
"""
import argparse
import json
import os
import sys
import time

import numpy as np


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from medical_common import DATASETS, load_case, splits, support_volumes  # noqa: E402

from cmas.medical import (MedicalPack, MedicalSteerer, class_names, clicks_for, save_npz, score_volume,  # noqa: E402
                          summarize)
from cmas.medical.metrics import write_results_json  # noqa: E402

ARMS_TEXT = ["text", "cmas"]
ARMS_CLICK = ["click", "click_steer", "textclick"]


def run_arms(m, dataset, cases, arms, packs, out, data_root):
    names = class_names(dataset)
    scores = {a: {} for a in arms}
    for case in cases:
        imgs, gts, spacing = load_case(dataset, case, data_root)
        clicks = clicks_for(gts, list(names), 0) if any(a in ARMS_CLICK for a in arms) else {}
        for arm in arms:
            d = os.path.join(out, arm, "segs")
            os.makedirs(d, exist_ok=True)
            f = os.path.join(d, case + ".npz")
            t0 = time.time()
            if os.path.exists(f):                   # reuse an earlier run's volume
                seg = np.load(f)["segs"]
            else:
                st = MedicalSteerer(m, packs[arm]) if arm in packs else None
                kw = {"on_class": st.set_class} if st else {}
                if arm in ARMS_TEXT:
                    seg = m.segment_volume(imgs, names, **kw)
                else:
                    seg = m.segment_volume(imgs, names, clicks=clicks, text=(arm == "textclick"), only_clicked=True, **kw)
                if st:
                    st.remove()
                save_npz(f, seg)
            scores[arm][case] = score_volume(seg, gts, spacing, names, imgs.shape)
            s = summarize({case: scores[arm][case]})
            print(f"{case} {arm}: DSC {s['DSC']:.4f} NSD {s['NSD']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    summary = {}
    for arm in arms:
        write_results_json(os.path.join(out, arm, "results.json"), scores[arm])
        s = summarize(scores[arm])
        summary[arm] = {"DSC": s["DSC"], "NSD": s["NSD"], "n_cases": s["n_cases"]}
    print(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["apply", "rebuild"])
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--data_root", help="the dataset's CVPR-format folder (default: env / data/, see docs/DATA.md)")
    ap.add_argument("--cases", nargs="*", help="test volume names (default: the paper's test list)")
    ap.add_argument("--max_cases", type=int, help="first N of the test list")
    ap.add_argument("--reverse", action="store_true", help="apply: also the click arms with the reverse-steering pack")
    ap.add_argument("--pack", help="CMAS pack (default: shipped paper pack, or the rebuilt one with rebuild --apply)")
    ap.add_argument("--pack_reverse", help="reverse-steering pack (default: shipped)")
    ap.add_argument("--kind", default="cmas_text", choices=["cmas_text", "reverse_click"], help="rebuild: which pack")
    ap.add_argument("--apply", action="store_true", help="rebuild: test the rebuilt pack afterwards")
    ap.add_argument("--checkpoint", help="Medical-SAM3 checkpoint (default: env CMAS_MEDSAM3_CKPT)")
    ap.add_argument("--root", help="Medical-SAM3 clone (default: env MEDICAL_SAM3_ROOT)")
    ap.add_argument("--out", default="outputs/medical")
    a = ap.parse_args()
    from cmas.medical import MedicalSam3
    from cmas.medical import build as B
    out = os.path.join(a.out, a.dataset)
    os.makedirs(out, exist_ok=True)
    m = MedicalSam3.load(a.checkpoint, a.root)
    cases = a.cases or splits(a.dataset)["test"]
    cases = cases[:a.max_cases] if a.max_cases else cases
    spec = DATASETS[a.dataset]
    pack_c, pack_r = a.pack or spec["pack_cmas"], a.pack_reverse or spec["pack_reverse"]

    if a.mode == "rebuild":
        names = class_names(a.dataset)
        bdir = os.path.join(out, f"rebuild_{a.kind}")
        os.makedirs(bdir, exist_ok=True)
        sups = support_volumes(a.dataset, a.data_root)
        print(f"supports: {[n for n, _, _ in sups]}", flush=True)
        pack, db, res = B.build(m, sups, names, kind=a.kind)
        with open(os.path.join(bdir, "search.json"), "w") as f:
            json.dump({k: res[k] for k in ("site", "gain", "ranking")}, f, indent=1, default=float)
        pack.save(os.path.join(bdir, "pack.pt"))
        print(f"rebuilt {a.kind}: site {pack.site} alpha {pack.alpha} LOO gain {res['gain']}", flush=True)
        if not a.apply:
            return
        if a.kind == "cmas_text":
            pack_c = os.path.join(bdir, "pack.pt")
        else:
            pack_r = os.path.join(bdir, "pack.pt")
        out = bdir
    arms = ARMS_TEXT + (ARMS_CLICK if a.reverse or a.kind == "reverse_click" and a.mode == "rebuild" else [])
    packs = {"cmas": MedicalPack.load(pack_c)}
    if any(x in ARMS_CLICK for x in arms):
        packs["click_steer"] = MedicalPack.load(pack_r)
    summary = run_arms(m, a.dataset, cases, arms, packs, out, a.data_root)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"cases": cases, "packs": {k: (pack_c if k == "cmas" else pack_r) for k in packs}, "scores": summary},
                  f, indent=1)


if __name__ == "__main__":
    main()
