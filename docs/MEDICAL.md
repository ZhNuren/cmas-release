# Medical-SAM3 (3D volumes): `cmas.medical`

[← Back to README](../README.md)

`cmas.medical` runs the paper's medical pipeline on Medical-SAM3 V2 (the 3D checkpoint `checkpoint_3D_checkpoint8.pt`,
detector only) for CT, MRI and CBCT volumes. It covers both directions of cross-modal steering: text-only inference
steered with click guidance (CMAS, click → text) and click-only inference steered with text guidance (reverse
steering, text → click), plus per-case test-time adaptation from clicked slices. The paper's steering vectors for
RAOS, MRISegmenter and ToothFairy2 ship in [`assets/packs_medical/`](../assets/packs_medical/README.md).

> **Research use only.** CMAS and the shipped medical vectors are research software. They are not a medical device, have not been validated for clinical use, and must not be used for diagnosis, treatment planning or any other clinical decision.

**Contents**
- [The medical pipeline](#the-medical-pipeline)
- [Install](#install)
- [Python API](#python-api)
- [Reverse steering and clicks](#reverse-steering-and-clicks)
- [Volumes, label maps and presets](#volumes-label-maps-and-presets)
- [Scoring](#scoring)
- [Paper results of the shipped vectors](#paper-results-of-the-shipped-vectors)
- [Example script and demo](#example-script-and-demo)

## The medical pipeline

- **Inference ("one-pass").** Each slice of a volume is its own image (uint8 slice, grey -> RGB, no 2.5D context,
  Medical-SAM3's 504 px preprocessing); per class and slice ONE detector pass with the class name as text prompt
  (Medical-SAM3's own output rule: score > 0.5, new objects >= 0.7, hole filling); classes merged with Medical-SAM3's
  pixel-score fusion (`inference_3d.merge_prediction`). Medical-SAM3's released `--clip-length 1` script runs a second,
  tracker-conditioned pass per slice; every paper number uses the one-pass path, and so does this package.
- **Supports.** A few annotated volumes (paper: 5 per dataset). Per volume and class only the middle slice of the class's
  extent (`zs[len(zs) // 2]`) and one seeded random click inside it are used.
- **CMAS (click -> text).** On that slice, a geometry-token perturbation on top of the click is optimised (Adam, 40 steps,
  lr 0.1, soft Dice of the merged output, best step kept); v = act(text + optimised click) - act(text) at all 60 hookable
  parts (every pair kept). Site: leave-one-VOLUME-out over the 54 sites of `cmas.sites` (the `decoder.i.block` rule),
  proxy = 2D Dice of the held-out middle slices with alpha * V_c added to a text-only pass; best mean gain, steer only if
  \> 0. alpha = mean rms(a) / mean rms(V_c). Test: alpha * V_c added on every detector forward of class c.
- **Reverse steering (text -> click).** Same, with the roles swapped: a text-feature perturbation optimised with text + click,
  v = act(text + optimised text, click) - act(click only); applied to click-only inference.

The general protocol (SAM3) is in [METHOD.md](METHOD.md).

## Install

```bash
pip install -e ".[medical,nifti]"            # in a SEPARATE environment from the 2D part (see below)
git clone https://github.com/AIM-Research-Lab/Medical-SAM3 third_party/Medical-SAM3
git -C third_party/Medical-SAM3 checkout b610242                     # the commit the release was verified with
hf download Chongcong/Medical-SAM3 checkpoint_3D_checkpoint8.pt --local-dir checkpoints   # 10.3 GB, not shipped
export MEDICAL_SAM3_ROOT=$PWD/third_party/Medical-SAM3 CMAS_MEDSAM3_CKPT=$PWD/checkpoints/checkpoint_3D_checkpoint8.pt
```
Medical-SAM3 is not vendored (SAM licence) and not pip-installed: its package is a fork also named `sam3`, so
`cmas.medical` puts the clone first on `sys.path` and refuses to run if the official `sam3` is already imported in the
process. Use one process (ideally one environment) for `cmas.medical` and another for `cmas.Sam3Adapter`. Verified with
torch 2.10 + cu128 on an RTX 5090 (also TITAN RTX), fp32; ~6 GB GPU memory for inference. More in
[INSTALL.md](INSTALL.md#medical-sam3-3d-volumes); data layout in [DATA.md](DATA.md).

## Python API

```python
from cmas.medical import MedicalSam3, MedicalPack, MedicalSteerer, class_names, load_npz, score_volume, summarize

msam3 = MedicalSam3.load()                                   # CMAS_MEDSAM3_CKPT + MEDICAL_SAM3_ROOT (or arguments)
names = class_names("RAOS")                                  # {1: "Liver", ..., 19: "Seminal vesicles"} (paper prompts)
imgs, gts, spacing = load_npz("data/raos/cvpr_format/3D_test_npz/setA/<case>.npz",
                              gt_path="data/raos/cvpr_format/3D_test_gt/setA/<case>.npz")
text_only = msam3.segment_volume(imgs, names)                # label volume [D, H, W]
with MedicalSteerer(msam3, MedicalPack.load("assets/packs_medical/raos_cmas_text.pt")) as st:
    steered = msam3.segment_volume(imgs, names, on_class=st.set_class)
print(summarize({"case": score_volume(steered, gts, spacing, names, imgs.shape)}))   # official-style DSC / NSD

# click-only + reverse vector: clicks = {(class, slice): (x, y)}
from cmas.medical import clicks_for
clicks = clicks_for(gts, list(names), seed=0)                # one random GT click per (class, slice) (paper protocol)
with MedicalSteerer(msam3, MedicalPack.load("assets/packs_medical/raos_reverse_click.pt")) as st:
    seg = msam3.segment_volume(imgs, names, clicks=clicks, text=False, on_class=st.set_class)

# build a pack from your own annotated volumes: supports = [(name, imgs, gts)], gts in the prompts' class ids
from cmas.medical import build
pack, db, search = build.build(msam3, supports, names, kind="cmas_text")   # or kind="reverse_click"
pack.save("my_pack.pt", half=True)
```
Per-case test-time adaptation from clicked slices (v_case = act(text + clicks) - act(text), averaged per organ) is
`cmas.medical.build.case_vector` / `mean_case_vector`; the medical demo exposes it in the *Clicked slices* sub-tab
([DEMO.md](DEMO.md#medical-3d-demo-demomedical_apppy)).

## Reverse steering and clicks

Reverse vectors (`*_reverse_click.pt`, or `build.build(..., kind="reverse_click")`) steer **click-only** inference
with the guidance of the text prompt: pass `clicks=...` and `text=False` to `segment_volume`, as in the API example
above. `clicks_for(gts, classes, seed=0)` places one random positive click inside the ground truth on every slice where
the class is present (the paper's protocol); the same clicks are used for click only, click + vector and text + click.

## Volumes, label maps and presets

Volumes are CVPR-2025-BiomedSegFM-style npz (`imgs` uint8 [D, H, W], `gts`, `spacing`). `load_nifti(image, label,
preset=...)` reads NIfTI with the paper's presets: `ct_abdomen` = clip [-160, 240] HU -> uint8, array (x, y, z) -> (z, y, x)
without reorientation (RAOS); `mri` = reorient to LPS, clip to the volume's [0.5, 99.5] percentiles -> uint8 (MRISegmenter).
`scripts/prepare_raos.py` / `scripts/prepare_mriseg.py` convert the raw releases to exactly the paper's npz files
(verified byte-identical). ToothFairy2's 14 label groups: `cmas.medical.TOOTHFAIRY2_GROUPS` (apply with `remap_groups`).

Label maps and prompts: `class_names(dataset)` returns `{class id: prompt}` from `cmas/medical/class_names.json` (the
paper's prompts; ToothFairy2: its 14 label groups). Support `gts` must use these class ids.

## Scoring

**Scoring** (`cmas.medical.metrics`) is the paper's: the CVPR 2025 BiomedSegFM rules (Dice; NSD at 2 mm with their
surface-distance code, vendored in `cmas/medical/surface_distance.py`), per class over ALL prompted classes: GT present ->
Dice / NSD (NSD 0 if nothing predicted); GT absent but predicted -> DSC 0, NSD undefined; absent and not predicted ->
undefined; rounded to 4 decimals; the table value is the mean over all defined (volume, class) values. Spacing is used in the
order stored in the npz (the official convention).

## Paper results of the shipped vectors

The paper's Medical-SAM3 steering vectors are in [`assets/packs_medical/`](../assets/packs_medical/README.md) (fp16,
alpha-scaled, one vector per class, one site and alpha per dataset; see its README). Results in the paper (official
evaluation, class-mean 3D DSC / NSD over the test volumes; RAOS 67, ToothFairy2 48, MRISegmenter 60 volumes; none of
the three is in Medical-SAM3's training data):

**Text-only inference steered with CMAS (`*_cmas_text.pt`)**

| dataset | text-only DSC / NSD | text + CMAS DSC / NSD |
|---|---|---|
| RAOS (CT, 19 organs) | 0.553 / 0.561 | **0.642 / 0.640** |
| ToothFairy2 (CBCT, 14 groups) | 0.016 / 0.059 | **0.132 / 0.242** |
| MRISegmenter (MRI, 33 structures) | 0.463 / 0.459 | **0.513 / 0.513** |

**Click-only inference steered with text (reverse steering, `*_reverse_click.pt`)**: one random positive click inside the
ground truth on every slice where the class is present, the same clicks in all rows.

| dataset | click only DSC / NSD | click + vector DSC / NSD | text + click (reference) DSC / NSD |
|---|---|---|---|
| RAOS | 0.692 / 0.644 | **0.745 / 0.715** | 0.733 / 0.807 |
| ToothFairy2 | 0.375 / 0.552 | **0.484 / 0.723** | 0.331 / 0.686 |
| MRISegmenter | 0.640 / 0.588 | **0.680 / 0.630** | 0.729 / 0.739 |

All gains over the unsteered row are significant (paired Wilcoxon over volumes, p < 0.05). Per-class results, the
leave-one-volume-out site search and the limitations (e.g. no gain on datasets Medical-SAM3 was trained on) are in the
paper and its supplement.

## Example script and demo

- `examples/medical_example.py` applies the shipped vectors or rebuilds them from the 5 support volumes; commands and
  the verified run against the paper's volumes: [EXAMPLES.md](EXAMPLES.md#medical-raos--mrisegmenter).
- `demo/medical_app.py` is the Gradio demo for your own volumes, clicked slices and reverse steering:
  [DEMO.md](DEMO.md#medical-3d-demo-demomedical_apppy).
