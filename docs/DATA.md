# Checkpoints and data: what to download, from where, and where to put it

[← Back to README](../README.md)

Everything below was taken from the files the paper's code actually used (download logs, the datasets' own READMEs,
`dataset.json`s and the conversion scripts). Where a source could not be confirmed from those files it says so.
Nothing in this table is redistributed by this repository except volume **names** (`examples/data/medical_splits.json`)
and LVIS-derived masks (`examples/data/lvis_examples.json`, CC BY 4.0).

**Contents**
- [Recommended layout](#recommended-layout)
- [Checkpoints](#checkpoints)
- [Datasets](#datasets): [RAOS](#raos-ct-19-abdominal-organs---medical-example-packs-raos_), [MRISegmenter](#mrisegmenter-abdominal-t1-mri-venous-phase-33-structures---medical-example-packs-mrisegmenter_), [ToothFairy2](#toothfairy2-dental-cbct-14-label-groups---packs-toothfairy2_-only), [CVPR 2025 BiomedSegFM](#cvpr-2025-biomedsegfm-optional), [iSAID-5i](#isaid-5i-examplesisaid_fewshotpy), [MoCA-Mask](#moca-mask-examplesmoca_examplepy-pack-moca_animal-demo-video-tab-examples), [LVIS / COCO](#lvis--coco-exampleslvis_fewshotpy)
- [Environment variables](#environment-variables)

## Recommended layout

Run the examples from the repository root; every path is overridable (flag or env var, last column).

```
cmas-release/
├── checkpoints/
│   ├── sam3.pt                                   # SAM3 (2D examples, demo)                 --checkpoint / CMAS_SAM3_CKPT
│   └── checkpoint_3D_checkpoint8.pt              # Medical-SAM3 V2 3D (10.3 GB)             --checkpoint / CMAS_MEDSAM3_CKPT
├── third_party/
│   └── Medical-SAM3/                             # git clone, commit b610242                --root / MEDICAL_SAM3_ROOT
├── data/                                                                                    # CMAS_DATA_ROOT (default ./data)
│   ├── raos/
│   │   ├── raw/RAOS-Real/...                     # unpacked RAOS-Real.zip (7.3 GB)
│   │   └── cvpr_format/                          # scripts/prepare_raos.py output (3.4 GB)  --data_root / CMAS_RAOS_ROOT
│   │       ├── 3D_train_npz/CT/CT_RAOS/CT_RAOS_<uid>.npz   imgs, gts, spacing  (Set A train + val; the 5 supports)
│   │       ├── 3D_test_npz/setA/CT_RAOS_<uid>.npz          imgs, spacing, text_prompts  (67 test volumes; setB, setC too)
│   │       ├── 3D_test_gt/setA/CT_RAOS_<uid>.npz           gts, spacing
│   │       ├── CT_RAOS_prompts.json
│   │       └── splits.json
│   ├── mrisegmenter/
│   │   ├── raw/data.zip                          # MRISegmenter_FINAL_Data_T1only_public_5Aug2025.zip, renamed (4.8 GB)
│   │   └── cvpr_format/                          # scripts/prepare_mriseg.py output (0.9 GB) --data_root / CMAS_MRISEG_ROOT
│   │       ├── 3D_train_npz/MR_MRISEG_train_<id>_VEN.npz   imgs, gts, spacing  (the 5 supports are train volumes)
│   │       ├── 3D_test_npz/MR_MRISEG_test_<id>_VEN.npz     imgs, gts, spacing  (60 test volumes)
│   │       └── MR_MRISEG_prompts.json
│   ├── toothfairy2/                              # see ToothFairy2 below                    --data_root / CMAS_TOOTHFAIRY2_ROOT
│   │   ├── 3D_val_npz/ToothFairy2{F,P}_<id>.npz            imgs, gts (42 labels), spacing
│   │   └── 3D_test_npz/ToothFairy2{F,P}_<id>.npz
│   ├── moca/
│   │   └── MoCA_Video/                           # unpacked MoCA-Mask.zip (1.3 GB)          --moca_root / CMAS_MOCA_ROOT
│   │       ├── TrainDataset_per_sq/<video>/{Imgs/*.jpg, GT/*.png}   71 videos (the 5 support frames come from here)
│   │       └── TestDataset_per_sq/<video>/{Imgs/*.jpg, GT/*.png}    16 test videos, 745 annotated frames
│   └── isaid5i/
│       └── iSAID_patches/                        # unpacked iSAID_5i.zip (3.0 GB)          --isaid_root / CMAS_ISAID_ROOT
│           ├── train/{images,semantic_png,...}, train/train_list/split{0-2}_train.txt
│           └── val/{images,semantic_png,...},   val/val_list/split{0-2}_val.txt
└── outputs/                                      # everything the examples write             --out
```
LVIS / COCO images need no setup: `examples/lvis_fewshot.py` fetches its 41 COCO images into `~/.cache/cmas_lvis`.

## Checkpoints

| file | source | used by | licence |
|---|---|---|---|
| `sam3.pt` | Hugging Face `facebook/sam3` (request access first): `hf download facebook/sam3 sam3.pt --local-dir checkpoints` | 2D examples, demo, `cmas.Sam3Adapter` | SAM licence (Meta) |
| `checkpoint_3D_checkpoint8.pt` (Medical-SAM3 V2, 3D; 10,302,254,109 bytes, md5 `39d164082f3f0f14c4c4c514664dea12`, LFS sha256 `31fd6a05995800dd1de888d71249d8357d0804a471266343f43d104eda49440e`, HF revision `6ea30a225c29e685f00d526cf064303041567181`) | Hugging Face `Chongcong/Medical-SAM3` (the model page linked from the Medical-SAM3 README and `medical/INFERENCE_3D.md`): `hf download Chongcong/Medical-SAM3 checkpoint_3D_checkpoint8.pt --local-dir checkpoints` | everything in `cmas.medical` | Medical-SAM3's code is under the SAM licence (its `LICENSE`); the licence shown on the HF model page was **not** recorded locally - check it there |

Medical-SAM3 code (not vendored): `git clone https://github.com/AIM-Research-Lab/Medical-SAM3 third_party/Medical-SAM3 &&
git -C third_party/Medical-SAM3 checkout b610242`. Do **not** `pip install` it into the environment that runs the 2D code: its
package is also called `sam3` (a fork). `cmas.medical` puts the clone first on `sys.path` itself (`MEDICAL_SAM3_ROOT`).

## Datasets

### RAOS (CT, 19 abdominal organs) - medical example, packs `raos_*`
- **Source:** github.com/Luoxd1996/RAOS (Luo et al., MICCAI 2024). Its README links a Google Drive folder
  (`https://drive.google.com/drive/folders/1i2xbXxdEYnjNZVUtGZxYdwaeKmNmywnY`); we downloaded `RAOS-Real.zip` (7.55 GB,
  Drive file id `1utotcjFeJGgW4MFgfhgaWEbo_xMJVbUz`, e.g. `gdown 1utotcjFeJGgW4MFgfhgaWEbo_xMJVbUz`).
- **Password:** the zip is encrypted. Per the RAOS README, e-mail the authors from an institutional address with name,
  affiliation, job title and intended use (academic research only); they send the unzip password.
- **Licence / terms:** academic research only, no commercial use or second development (RAOS README); the RAOS code
  repository is GPL-3.0. Cite WORD (Luo et al., MedIA 2022) and RAOS (MICCAI 2024).
- **Convert:** `unzip RAOS-Real.zip -d data/raos/raw` (gives `data/raos/raw/RAOS-Real/`), then
  `python scripts/prepare_raos.py --src data/raos/raw --out data/raos/cvpr_format` (abdominal window [-160, 240] HU -> uint8,
  arrays (z, y, x), no reorientation; verified byte-identical to the paper's files).
- **Paper split:** test = Set A test (67, `3D_test_npz/setA`); supports = 5 Set A train volumes (`medical_splits.json`).

### MRISegmenter (abdominal T1 MRI, venous phase, 33 structures) - medical example, packs `mrisegmenter_*`
- **Source:** github.com/rsummers11/MRISegmenter (Zhuang et al., Radiology 2025). The data link is a Box share (our saved
  page: `app.box.com`, shared name `zbrocs18g9ctrl0gb4n3hq7dlotpuwg5`); file `MRISegmenter_FINAL_Data_T1only_public_5Aug2025.zip`
  (4.8 GB). The exact Box URL and the dataset licence were **not** recorded locally: take both from the MRISegmenter
  repository.
- **Convert:** save the zip as `data/mrisegmenter/raw/data.zip`, then
  `python scripts/prepare_mriseg.py --src data/mrisegmenter/raw --out data/mrisegmenter/cvpr_format --splits test train`
  (venous phase only; labels 34-62 -> background; LPS, [0.5, 99.5] percentile -> uint8; byte-identical to the paper's files).
  `train` is needed only for the 5 support volumes (rebuild).

### ToothFairy2 (dental CBCT, 14 label groups) - packs `toothfairy2_*` only
- **Source:** ToothFairy2, `https://ditto.ing.unimore.it/toothfairy2/` (from the dataset's `dataset.json`; release
  20/04/2024, `ToothFairy2_Dataset.zip`, 26 GB, nnU-Net layout `Dataset112_ToothFairy2/{imagesTr,labelsTr}/*.mha`).
- **Licence:** CC BY-SA 4.0 (`dataset.json`).
- **Conversion: not included.** The paper used npz volumes in `Dataset112_ToothFairy2/3D_val_npz` / `3D_test_npz` (48 + 48
  volumes, `imgs`/`gts`/`spacing`); the script that produced them is not part of the research code, so it could not be
  ported or verified. The 14 groups (`cmas.medical.TOOTHFAIRY2_GROUPS`) and prompts (`class_names("ToothFairy2")`) are
  in the package.

### CVPR 2025 BiomedSegFM (optional)
- Hugging Face dataset `junma/CVPR-BiomedSegFM` (`git lfs` clone or `huggingface_hub.snapshot_download`), licence CC BY-NC-SA 4.0
  (its README); folders `3D_train_npz_all`, `3D_val_npz`, `3D_val_gt`, prompts `CVPR25_TextSegFMData_with_class.json`.
  Not needed for the medical example (RAOS / MRISegmenter / ToothFairy2 are not in it; their prompts ship in
  `cmas/medical/class_names.json`). The npz convention of this repository (`imgs`, `gts`, `spacing`) is theirs; the
  scorer follows their evaluation (github.com/JunMa11/CVPR-MedSegFMCompetition, as linked from the dataset README).

### iSAID-5i (`examples/isaid_fewshot.py`)
- SDM-Net's preprocessed release (Yao et al., TGRS 2021; github.com/caoql98/SDM README): `iSAID_5i.zip` (2.85 GB, md5
  `e94b04706a279d801ceee04ea6eb95ce`), Google Drive file id `17PQ1iKCbaj2OjwBdCn_VBh09ntI4lxgL` (also Baidu pan
  `1kGvYMkHoV1eBM1k4VSG-HA`, password `nwpu`). Unzip so that `data/isaid5i/iSAID_patches/{train,val}` exists.
- **Licence:** iSAID: academic use only, no commercial use (captain-whu.github.io/iSAID/dataset.html); images are DOTA v1.0.
  The SDM repository has no licence file.

### MoCA-Mask (`examples/moca_example.py`, pack `moca_animal`, demo Video tab examples)
- **Source:** the MoCA-Mask release of SLT-Net (Cheng et al., "Implicit Motion Handling for Video Camouflaged Object
  Detection", CVPR 2022, arXiv 2203.07363). The paper's dataset link is the project page
  `https://xueliancheng.github.io/SLT-Net-project`; the file we used is `MoCA-Mask.zip` (1,290,613,133 bytes, md5
  `f8eee78060c1df8359e6cdc3faa5be9f`, top folder `MoCA_Video/` with `TrainDataset_per_sq` and `TestDataset_per_sq`). The exact
  download URL behind the project page was **not** recorded locally.
- **Licence / terms:** **not recorded locally** - check the project page before use. MoCA-Mask re-annotates videos of the
  Moving Camouflaged Animals (MoCA) dataset (Lamdouar et al., "Betrayed by motion: camouflaged object discovery via motion
  segmentation", ACCV 2020), so its terms apply as well. Cite both.
- **Setup:** `unzip MoCA-Mask.zip -d data/moca` (gives `data/moca/MoCA_Video/`). No conversion: frames are read as RGB, GT PNGs
  binarised at > 127 (as the paper's scorer).
- **Paper protocol:** prompt "animal"; supports = the middle annotated frame of each of the first 5 training videos in the
  seed-42 permutation of the sorted `TrainDataset_per_sq` names (`moca_common.train_pairs`); test = all 745 annotated frames of
  the 16 test videos, SAM3's image model frame by frame; Dice@0.5 per frame -> mean per video -> mean over videos (SLT-Net
  protocol). Nothing from MoCA-Mask is redistributed here; `assets/packs/moca_animal.pt` holds only the steering vector.

### LVIS / COCO (`examples/lvis_fewshot.py`)
- Masks: `examples/data/lvis_examples.json` (from LVIS v1, CC BY 4.0). Images: fetched from `images.cocodataset.org` (Flickr
  licences per image). Nothing to download by hand.

## Environment variables

| variable | meaning | default |
|---|---|---|
| `CMAS_SAM3_CKPT` | SAM3 `sam3.pt` | `checkpoints/sam3.pt` if present |
| `CMAS_MEDSAM3_CKPT` | Medical-SAM3 `checkpoint_3D_checkpoint8.pt` | `checkpoints/checkpoint_3D_checkpoint8.pt` if present |
| `MEDICAL_SAM3_ROOT` | Medical-SAM3 clone | `third_party/Medical-SAM3` if present |
| `CMAS_DATA_ROOT` | root of `raos/`, `mrisegmenter/`, `toothfairy2/` | `data` |
| `CMAS_RAOS_ROOT`, `CMAS_MRISEG_ROOT`, `CMAS_TOOTHFAIRY2_ROOT` | one dataset's CVPR-format folder | `$CMAS_DATA_ROOT/<dataset>/...` |
| `CMAS_ISAID_ROOT` | `iSAID_patches` folder | `data/isaid5i/iSAID_patches` |
| `CMAS_MOCA_ROOT` | unpacked `MoCA_Video` folder (or its parent) | `data/moca/MoCA_Video` |
