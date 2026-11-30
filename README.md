# CMAS: Cross-Modal Activation Steering for promptable segmentation models

**Steering to the Point: Cross-Modal Activation Steering for Few-Shot Adaptation of Promptable Segmentation Models**

[Project page](https://zhnuren.github.io/cmas-project-page/) · [Paper (arXiv)](https://arxiv.org/abs/2611.35179) · [Documentation](#documentation)

**Contents:** [Overview](#overview) · [Key results](#key-results) · [Install](#install) · [Quick start](#quick-start) ·
[Documentation](#documentation) · [Research use](#research-use) · [Citation](#citation) · [Licence](#licence)

![CMAS method overview: (1) prompt optimisation, (2) cross-modal steering, (3) Auto-Steering configuration](assets/figures/method.png)

*Overview of CMAS (paper Figure 2). (1) The click's prompt embedding is optimised on a few annotated examples.
(2) Cross-modal steering vectors are the activation differences with and without the click, averaged per class.
(3) Auto-Steering chooses the steering site and strength. At inference the vectors steer the frozen model, which is
prompted with text only.*

## Overview

Promptable segmentation models can segment an object from its name alone, but under distribution shift (new imaging
protocols, unfamiliar or long-tail classes) text prompts often fail: the model returns nothing or the wrong object,
while the same model given the text together with **one click** is usually correct. CMAS transfers this **cross-modal
guidance** to **text-only inference**: from a handful of **annotated examples** per class it derives a class-specific
**steering vector** (the activation difference that the click induces) and adds it to the model's activations at test
time. **Auto-Steering** configures the steering site and strength from the same examples. No weights are updated, and
inference costs one extra vector addition per forward pass. The same mechanism also runs in the other direction
(text guidance for **click-only inference**) and supports **test-time adaptation** from a few clicks.

CMAS applies to promptable segmentation models in general. This repository implements it for
**SAM3** (natural images and videos, `cmas`) and **Medical-SAM3 V2** (3D CT / MRI / CBCT volumes, `cmas.medical`), with
Python APIs, example scripts, two Gradio demos and the paper's steering vectors.

<details>
<summary>Teaser (paper Figure 1)</summary>

![Text prompt fails, text + one click succeeds, CMAS with text only succeeds (Medical-SAM3, MRI)](assets/figures/teaser.png)

</details>

## Key results

Dice with five annotated images per class (paper, Table "Benefits of cross-modal steering"; medical: Medical-SAM3,
otherwise SAM3; medical datasets use the official CVPR 2025 BiomedSegFM evaluation).

| inference | RAOS | ToothFairy2 | MRISegmenter | MoCA-Mask | LVIS-92i | iSAID-5i |
|---|---|---|---|---|---|---|
| text-only | 0.553 | 0.016 | 0.463 | 0.351 | 0.545 | 0.389 |
| **text + CMAS (click → text)** | **0.642** | **0.132** | **0.513** | **0.622** | **0.657** | **0.523** |
| click-only | 0.692 | 0.375 | 0.640 | **0.659** | 0.679 | 0.562 |
| **click + CMAS (text → click)** | **0.745** | **0.484** | **0.680** | 0.592 | **0.697** | **0.593** |

Comparisons with few-shot baselines (prompt learning, reference-based, LoRA, re-scoring) are in the paper.

## Install

```bash
python -m venv .venv && source .venv/bin/activate        # Python >= 3.10
pip install torch torchvision                              # pick the build for your CUDA (tested: 2.10 + cu128)
pip install "sam3 @ git+https://github.com/facebookresearch/sam3.git@6dbb02bd38288df755dfa1378000a861e65b84f6"
pip install -e ".[demo]"                                   # cmas + gradio 6.31.0
```
SAM3 weights (`sam3.pt`, not included) come from Hugging Face `facebook/sam3`. Medical-SAM3 needs a **separate**
environment. Details, extras and checkpoints: [docs/INSTALL.md](docs/INSTALL.md); Docker images for both:
[docs/DOCKER.md](docs/DOCKER.md).

## Quick start

```python
from cmas import Sam3Adapter, Support, collect_supports, build_cmas, Steerer, predict

sam = Sam3Adapter.load("checkpoints/sam3.pt")                    # fp32 SAM3 image model, one GPU
sups = [Support("rubber band", image, mask, name=f"s{i}") for i, (image, mask) in enumerate(pairs)]
collect_supports(sam, sups)                                      # optimised click + v at all 54 sites
pack, search = build_cmas(sam, {"rubber band": sups})            # Auto-Steering: site search + alpha rule
pred = predict(sam, query_image, "rubber band", Steerer(sam, pack))   # text-only inference + CMAS
```
More (several classes, saving packs, test-time adaptation): [docs/NATURAL.md](docs/NATURAL.md); 3D volumes:
[docs/MEDICAL.md](docs/MEDICAL.md); demo: `python demo/app.py --checkpoint checkpoints/sam3.pt` ([docs/DEMO.md](docs/DEMO.md)).

## Documentation

| page | contents |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | SAM3 and Medical-SAM3 environments, weights, optional extras |
| [docs/METHOD.md](docs/METHOD.md) | the CMAS protocol exactly as in the paper (optimised click, steering vectors, sites, alpha, site choice) |
| [docs/NATURAL.md](docs/NATURAL.md) | Python API for SAM3: supports → pack → apply, test-time adaptation from clicks, notes on precision |
| [docs/MEDICAL.md](docs/MEDICAL.md) | `cmas.medical` for Medical-SAM3: API, label maps, clicks, reverse vectors, scoring, paper results of the shipped vectors |
| [docs/EXAMPLES.md](docs/EXAMPLES.md) | LVIS-92i, iSAID-5i, MoCA-Mask and medical example scripts, what each reproduces, verified runs |
| [docs/DEMO.md](docs/DEMO.md) | the two Gradio demos (natural images / videos and 3D medical), every tab, how to launch |
| [docs/DATA.md](docs/DATA.md) | checkpoints and datasets: what to download, from where, and where to put it |
| [docs/DOCKER.md](docs/DOCKER.md) | Docker images for both environments (prebuilt on ghcr.io or build your own): demos, examples, GPU access |
| [assets/packs/README.md](assets/packs/README.md) | shipped SAM3 steering packs (LVIS, iSAID-5i, MoCA-Mask) and the paper's full LVIS-92i / iSAID-5i fold packs (LVIS-92i: `python scripts/download_packs.py`) |
| [assets/packs_medical/README.md](assets/packs_medical/README.md) | shipped Medical-SAM3 steering vectors (RAOS, MRISegmenter, ToothFairy2) |

## Research use

> **Research use only.** CMAS and the shipped medical vectors are research software. They are not a medical device,
> have not been validated for clinical use, and must not be used for diagnosis, treatment planning or any other
> clinical decision.

## Citation

```bibtex
@article{zhaksylyk2026cmas,
  title   = {Steering to the Point: Cross-Modal Activation Steering for Few-Shot Adaptation of Promptable Segmentation Models},
  author  = {Zhaksylyk, Nuren and Christmann, Philipp and Fritz, Mario},
  journal = {arXiv preprint arXiv:2611.35179},
  year    = {2026}
}
```

## Licence

The code in this repository is released under the MIT License (see [LICENSE](LICENSE)). Third-party code and data:
- SAM3 (code and weights) and Medical-SAM3 (code; a SAM3 fork) are under the SAM licence; neither is included here.
  The Medical-SAM3 checkpoint's licence is on its Hugging Face page.
- `cmas/medical/surface_distance.py` is a verbatim copy of the surface-distance code used by the CVPR 2025 BiomedSegFM
  evaluation (from the Interactive_BiomedParse code base, Apache-2.0; derived from DeepMind's surface-distance, Apache-2.0).
- `assets/packs_medical/` vectors are derived from RAOS, MRISegmenter and ToothFairy2 volumes (no images or labels are
  included); `examples/data/medical_splits.json` holds volume names only. Dataset terms: [docs/DATA.md](docs/DATA.md).
- The example data attribution (LVIS, iSAID-5i, MoCA-Mask) is in [docs/EXAMPLES.md](docs/EXAMPLES.md#data-attribution).
