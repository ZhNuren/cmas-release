"""Convert the MRISegmenter NIH abdominal T1 MRI release (Zhuang et al., Radiology 2025; github.com/rsummers11/MRISegmenter)
to the npz layout used by the paper (port of the research ``scripts/prepare_mriseg.py``; same outputs).

Input  <src>/data.zip  (= MRISegmenter_FINAL_Data_T1only_public_5Aug2025.zip renamed; members
       Release/{ImageTr,labelsTr,ImageTs,labelsTs}/<split>_<id>_<PHASE>[_0000].nii.gz)
Output <out>  (docs/DATA.md: data/mrisegmenter/cvpr_format)
  3D_<test|train>_npz/MR_MRISEG_<split>_<id>_VEN.npz   imgs uint8 (z, y, x), gts uint8 0-33, spacing
  MR_MRISEG_prompts.json
Venous phase only; labels 1-33 kept (34-62 ribs / vertebrae -> background). Preprocessing (cmas.medical.data, preset mri):
reorient to LPS, [0.5, 99.5] percentile clip -> uint8, transpose to (z, y, x); spacing = voxel size of the reoriented axes.
    python scripts/prepare_mriseg.py --src data/mrisegmenter/raw --out data/mrisegmenter/cvpr_format --splits test train
"""
import argparse
import gzip
import json
import os
import zipfile
from multiprocessing import Pool

import numpy as np

from cmas.medical.data import class_names, load_nifti

DS, PHASE = "MR_MRISEG", "VEN"


def convert(job):
    import nibabel as nib
    src, img_member, lab_member, out = job
    if os.path.exists(out):
        return out, "exists"
    with zipfile.ZipFile(os.path.join(src, "data.zip")) as z:
        im = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(img_member)))
        lb = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(lab_member)))
    assert np.allclose(im.affine, lb.affine, atol=1e-3), out
    imgs, gts, spacing = load_nifti(im, lb, preset="mri", max_label=33)
    tmp = out[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, imgs=imgs, gts=gts, spacing=np.asarray(spacing, dtype=np.float64))
    os.replace(tmp, out)
    return out, f"ok {imgs.shape} spacing {np.round(spacing, 4).tolist()} labels {len(np.unique(gts)) - 1}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder containing data.zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["test"], choices=["test", "train"])
    ap.add_argument("--names", nargs="*", help="only these cases (e.g. test_001_VEN)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = {str(k): [v, f"{v} in abdominal MRI"] for k, v in class_names("MRISEG").items()}
    p["instance_label"] = 0
    json.dump({DS: p}, open(os.path.join(a.out, f"{DS}_prompts.json"), "w"), indent=1)
    members = zipfile.ZipFile(os.path.join(a.src, "data.zip")).namelist()
    jobs = []
    for s in a.splits:
        sub = {"test": ("ImageTs", "labelsTs"), "train": ("ImageTr", "labelsTr")}[s]
        d = os.path.join(a.out, f"3D_{s}_npz")
        os.makedirs(d, exist_ok=True)
        for m in sorted(x for x in members if f"/{sub[0]}/" in x and x.endswith(f"_{PHASE}_0000.nii.gz")):
            case = os.path.basename(m)[:-len("_0000.nii.gz")]
            if a.names and case not in a.names:
                continue
            lab = [x for x in members if x.endswith(f"/{sub[1]}/{case}.nii.gz")]
            assert len(lab) == 1, case
            jobs.append((a.src, m, lab[0], os.path.join(d, f"{DS}_{case}.npz")))
    print(len(jobs), "volumes", flush=True)
    with Pool(a.workers) as pool:
        for out, msg in pool.imap_unordered(convert, jobs):
            print(os.path.basename(out), msg, flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
