"""Convert RAOS (Luo et al., MICCAI 2024; github.com/Luoxd1996/RAOS) NIfTI CT to the CVPR 2025 BiomedSegFM npz layout used by
the paper (port of the research ``scripts/prepare_raos.py``; same outputs).

Input  <src>/RAOS-Real/{CancerImages(Set1)/{imagesTr,labelsTr,imagesVal,labelsVal,imagesTs,labelsTs},
                       AfterSurgery(Set2)/{imagesTs,labelsTs}, MissingOrgans(Set3)/{imagesTs,labelsTs}}
       (= RAOS-Real.zip unpacked; test images are <uid>_0000.nii.gz, everything else <uid>.nii.gz)
Output <out>  (docs/DATA.md: data/raos/cvpr_format)
  3D_train_npz/CT/CT_RAOS/CT_RAOS_<uid>.npz      imgs, gts, spacing             Set A train (220) + val (30)
  3D_test_npz/<set>/CT_RAOS_<uid>.npz            imgs, spacing, text_prompts    set = setA (67) | setB (22) | setC (74)
  3D_test_gt/<set>/CT_RAOS_<uid>.npz             gts, spacing
  CT_RAOS_prompts.json, splits.json
Preprocessing (cmas.medical.data, preset ct_abdomen): [-160, 240] HU -> uint8, arrays (z, y, x) = NIfTI data transposed
(2, 1, 0), no reorientation; spacing = NIfTI voxel size (x, y, z); labels 0-19 as given (19 organs, see class_names("RAOS")).
    python scripts/prepare_raos.py --src data/raos/raw --out data/raos/cvpr_format [--workers 8]
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

from cmas.medical.data import class_names, load_nifti

SETS = {"setA_train": ("CancerImages(Set1)", "imagesTr", "labelsTr"), "setA_val": ("CancerImages(Set1)", "imagesVal", "labelsVal"),
        "setA_test": ("CancerImages(Set1)", "imagesTs", "labelsTs"), "setB_test": ("AfterSurgery(Set2)", "imagesTs", "labelsTs"),
        "setC_test": ("MissingOrgans(Set3)", "imagesTs", "labelsTs")}


def prompts():
    p = {str(i): [o, f"{o} in abdominal CT"] for i, o in class_names("RAOS").items()}
    p["instance_label"] = 0
    return p


def convert(job):
    import nibabel as nib
    img_path, lab_path, split, out = job
    uid = os.path.basename(lab_path)[:-len(".nii.gz")]
    name = f"CT_RAOS_{uid}.npz"
    if split.endswith("_test"):
        s = split.replace("_test", "")
        targets = (os.path.join(out, "3D_test_npz", s, name), os.path.join(out, "3D_test_gt", s, name))
    else:
        targets = (os.path.join(out, "3D_train_npz", "CT", "CT_RAOS", name),)
    if all(os.path.exists(t) for t in targets):
        return split, name, "skip"
    im, lb = nib.load(img_path), nib.load(lab_path)
    if im.shape != lb.shape or not np.allclose(im.affine, lb.affine, atol=1e-3):
        return split, name, f"MISMATCH image {im.shape} vs label {lb.shape}"
    imgs, gts, spacing = load_nifti(im, lb, preset="ct_abdomen")
    spacing = np.asarray(spacing, dtype=np.float64)
    for t in targets:
        os.makedirs(os.path.dirname(t), exist_ok=True)
    if split.endswith("_test"):
        np.savez_compressed(targets[0], imgs=imgs, spacing=spacing, text_prompts=np.array(prompts(), dtype=object))
        np.savez_compressed(targets[1], gts=gts, spacing=spacing)
    else:
        np.savez_compressed(targets[0], imgs=imgs, gts=gts, spacing=spacing)
    return split, name, f"ok {imgs.shape} labels {sorted(int(v) for v in np.unique(gts) if v)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder containing RAOS-Real/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sets", nargs="*", default=list(SETS), help=f"subset of {list(SETS)}")
    ap.add_argument("--names", nargs="*", help="only these uids (label file names without .nii.gz)")
    a = ap.parse_args()
    root = os.path.join(a.src, "RAOS-Real")
    os.makedirs(a.out, exist_ok=True)
    jobs, splits = [], {}
    for split in a.sets:
        setdir, imd, lbd = SETS[split]
        splits[split] = []
        for lab in sorted(glob.glob(os.path.join(root, setdir, lbd, "*.nii.gz"))):
            uid = os.path.basename(lab)[:-len(".nii.gz")]
            if a.names and uid not in a.names:
                continue
            img = os.path.join(root, setdir, imd, f"{uid}.nii.gz")
            if not os.path.exists(img):
                img = os.path.join(root, setdir, imd, f"{uid}_0000.nii.gz")
            if not os.path.exists(img):
                print(f"[{split}] no image for {uid}")
                continue
            jobs.append((img, lab, split, a.out))
            splits[split].append(f"CT_RAOS_{uid}.npz")
    json.dump({"CT_RAOS": prompts()}, open(os.path.join(a.out, "CT_RAOS_prompts.json"), "w"), indent=1)
    json.dump(splits, open(os.path.join(a.out, "splits.json"), "w"), indent=1)
    print({k: len(v) for k, v in splits.items()}, flush=True)
    with Pool(a.workers) as pool:
        for i, (split, name, msg) in enumerate(pool.imap_unordered(convert, jobs), 1):
            if i % 25 == 0 or i == len(jobs) or "MISMATCH" in msg:
                print(f"{i}/{len(jobs)} {split} {name[:40]} {msg}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
