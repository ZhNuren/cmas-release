# Examples

[← Back to README](../README.md)

The example scripts reproduce the paper's settings on small, fixed subsets: LVIS-92i (long-tail classes), iSAID-5i
(aerial images), MoCA-Mask (camouflaged animals in video) with SAM3, and RAOS / MRISegmenter with Medical-SAM3. The
natural-image scripts take 5 annotated examples per class and apply CMAS to text-only inference on queries where SAM3's
text-only output is empty; the MoCA-Mask and medical scripts score the full protocol of the paper with the shipped
steering vectors and can rebuild them. Each section lists what the script reproduces and a verified run. Data setup:
[DATA.md](DATA.md).

**Contents**
- [LVIS-92i and iSAID-5i: 5 supports per class → queries where SAM3 text-only finds nothing](#lvis-92i-and-isaid-5i-5-supports-per-class--queries-where-sam3-text-only-finds-nothing)
  - [LVIS-92i](#lvis-92i)
  - [iSAID-5i](#isaid-5i)
  - [The paper's full fold packs](#the-papers-full-fold-packs)
- [MoCA-Mask (video)](#moca-mask-video)
- [Medical: RAOS / MRISegmenter](#medical-raos--mrisegmenter)
- [Your own images](#your-own-images)
- [Data attribution](#data-attribution)

| script | data | reproduces | time (RTX 5090) |
|---|---|---|---|
| [`examples/lvis_fewshot.py`](../examples/lvis_fewshot.py) | 41 COCO images, fetched automatically | 5 LVIS-92i classes, 16 empty text-only queries | ~10 min |
| [`examples/isaid_fewshot.py`](../examples/isaid_fewshot.py) | SDM-Net iSAID-5i patches (download yourself) | 3 iSAID-5i classes (folds 0, 2), 12 empty queries | |
| [`examples/moca_example.py`](../examples/moca_example.py) | MoCA-Mask (download yourself) | the paper's MoCA-Mask table (16 test videos) | ~3 min (`apply`) |
| [`examples/medical_example.py`](../examples/medical_example.py) | RAOS / MRISegmenter (download + convert) | the paper's medical runs on the first test volumes | ~10 min per volume and arm |
| [`examples/build_and_apply.py`](../examples/build_and_apply.py) | your own folders | – | |

## LVIS-92i and iSAID-5i: 5 supports per class → queries where SAM3 text-only finds nothing

Both scripts take 5 annotated support images per class, build CMAS with the release API (optimised click per support,
one site and one alpha for the task, V_c per class), and apply it to query images where SAM3's text-only output
is empty. They write one panel per query, `[query | ground truth | text-only | text + CMAS]`, plus `summary.json`
(IoU per query, site, alpha, LOO gain) and `pack.pt`. `pip install -e ".[examples]"` adds pycocotools.

### LVIS-92i

**LVIS** (`examples/lvis_fewshot.py`). Classes thermometer (common), flashlight (common), pastry (frequent), gravy boat
(rare) and dinghy (rare). These are 5 of the 920 LVIS-92i classes where CMAS took the class IoU from ~0 to > .6 in our
5-shot run. Supports are the 5 fixed LVIS-train images per class; queries are LVIS-92i val episodes that were empty with
text only. The script downloads the 41 COCO images from `images.cocodataset.org` into `--cache`. Masks ship in
[`examples/data/lvis_examples.json`](../examples/data/lvis_examples.json) as RLE, derived from the LVIS v1 annotations.
```bash
python examples/lvis_fewshot.py --checkpoint checkpoints/sam3.pt --out outputs/lvis      # ~10 min on one GPU
```
Verified run (RTX 5090, 2026-11-08, default `--site loo`): the leave-one-support-out search over the 25 units picked
`encoder.3.self_attn` (LOO gain +0.380), the site all 10 LVIS-92i folds chose in the paper; alpha 2.33.

| class | queries | text-only | text + CMAS (IoU per query) |
|---|---|---|---|
| thermometer | 4 | all empty | .985 .966 .962 .935 |
| flashlight | 4 | all empty | empty, .967 .806 .886 |
| pastry | 4 | all empty | .979 .980 .975 .965 |
| gravy boat | 2 | all empty | .635 .839 |
| dinghy | 2 | all empty | .966 .961 |

In total, 15 of the 16 empty queries become correct (IoU >= 0.5); mean IoU goes from 0 to .863.
The shipped pack of this run is `assets/packs/lvis_5classes.pt` ([packs README](../assets/packs/README.md)).

### iSAID-5i

**iSAID-5i** (`examples/isaid_fewshot.py --isaid_root /path/to/iSAID_patches`). iSAID / DOTA are for academic use only,
so the repository holds only patch names and class ids ([`examples/data/isaid_examples.json`](../examples/data/isaid_examples.json)).
Download the official iSAID-5i release of SDM-Net (github.com/caoql98/SDM) yourself; the expected layout is in the
script's `--help`. As in the paper, each fold is one task: 5 classes x 5 supports. The showcase classes are ship and
basketball court (fold 0) and soccer ball field (fold 2). The default `--site paper` uses the fold's published site
(`encoder.1`, `encoder.3.self_attn`). `--site loo` runs the search. With only 5 classes its top sites are near-tied,
and a fresh, GPU-nondeterministic collection can flip the pick (one of our runs chose `encoder.2.mlp` for fold 2 and
lost soccer ball field).
```bash
python examples/isaid_fewshot.py --checkpoint checkpoints/sam3.pt --isaid_root /path/to/iSAID_patches --out outputs/isaid
```
Verified run (RTX 5090, 2026-11-08, default `--site paper`). Fold 0 used `encoder.1` with alpha 3.83; fold 2 used
`encoder.3.self_attn` with alpha 2.67.

| class | queries | text-only | text + CMAS (IoU per query) |
|---|---|---|---|
| ship | 4 | all empty | .912, empty, .896 .879 |
| basketball court | 4 | all empty | .968 .949 .947 .925 |
| soccer ball field | 4 | all empty | .999 .997 .997 .995 |

In total, 11 of the 12 empty queries become correct (IoU >= 0.5); mean IoU goes from 0 to .87. The query patches are
ones that worked with two earlier, independent collections; this run was the third. Ship query P2794 stayed empty in
this run, so expect one or two queries to vary between runs.

Without a GPU-deterministic click optimisation, exact IoUs vary slightly from run to run (see
[NATURAL.md, Notes](NATURAL.md#notes)).

### The paper's full fold packs

Instead of building a pack from the supports, both scripts can apply the paper's own steering packs (`--pack`; no support
images are needed then): one pack per fold with all of its classes, the fold's site and alpha, and V_c bit-identical to
the paper's test ([packs README](../assets/packs/README.md#the-papers-full-fold-packs-lvis-92i-isaid-5i)). The three iSAID-5i packs ship in
`assets/packs/`; the ten LVIS-92i packs (~244 MB each) are on the GitHub release `v1.0-packs`:
```bash
python scripts/download_packs.py --folds 2,4,6,8      # the folds of the 5 example classes -> assets/packs/lvis92i/
python examples/lvis_fewshot.py --checkpoint checkpoints/sam3.pt --out outputs/lvis_paper \
    --pack "assets/packs/lvis92i/lvis92i_fold{fold}.pt"                 # {fold} = each class's LVIS-92i fold
python examples/isaid_fewshot.py --checkpoint checkpoints/sam3.pt --isaid_root /path/to/iSAID_patches \
    --out outputs/isaid_paper --pack "assets/packs/isaid5i_fold{fold}.pt"
```
Verified run (RTX 5090, 2026-11-30): LVIS, the 4 fold packs of the 5 example classes (site `encoder.3.self_attn`, alpha
3.208 / 3.140 / 3.301 / 3.276 for folds 2 / 4 / 6 / 8): all 16 empty text-only queries become correct (IoU >= 0.5), mean
IoU 0 -> .947, each within .005 of the paper's per-episode IoU. iSAID-5i, `isaid5i_fold0.pt` (encoder.1, alpha 3.615)
and `isaid5i_fold2.pt` (encoder.3.self_attn, 2.636): all 12 empty queries become correct, mean IoU 0 -> .949. Unlike
`--site loo` / `paper`, these results do not depend on a fresh click optimisation.

From Python (any LVIS class of the fold, prompt = LVIS name with `_` -> space):
```python
from cmas import Sam3Adapter, SteeringPack, Steerer, predict
sam = Sam3Adapter.load("checkpoints/sam3.pt")
pack = SteeringPack.load("assets/packs/lvis92i/lvis92i_fold2.pt")
print(pack.site, pack.alpha, len(pack.prompts))                     # encoder.3.self_attn 3.2076... 92
steerer = Steerer(sam, pack)
pred = predict(sam, image, "thermometer", steerer)                  # pred.mask = SAM3's default output with CMAS
```

## MoCA-Mask (video)

**MoCA-Mask** (`examples/moca_example.py`, video camouflaged animals; data: [DATA.md](DATA.md)). This is the paper's
Table-2 setting. SAM3's image model runs on every annotated test frame (16 videos, 745 frames) with the prompt "animal",
frame by frame and without tracking. The steering pack comes from 5 annotated frames: the middle annotated frame of each of
the first 5 training videos in the seed-42 order. `apply` uses the shipped `assets/packs/moca_animal.pt` (the paper's own
K = 5 vector: site `encoder.4`, alpha 3.244). `rebuild` rebuilds the pack from the 5 frames, which takes ~1 min.
```bash
python examples/moca_example.py apply --checkpoint checkpoints/sam3.pt [--moca_root data/moca/MoCA_Video] [--max_videos 2]
python examples/moca_example.py rebuild --checkpoint checkpoints/sam3.pt --apply          # [--site paper] = fixed encoder.4
```
Scoring follows Table 2: Dice@0.5 = Dice of SAM3's binary default output per frame (an empty prediction on an empty GT
counts as 1), averaged per video, then over the 16 videos (SLT-Net protocol). With `pip install -e ".[moca]"`
(py_sod_metrics) the script also reports S_alpha, F_beta^w, E_phi and mDice. Verified run (RTX 5090, 2026-11-16, shipped
fp16 pack, all 16 videos, ~3 min):

| MoCA-Mask test (16 videos) | Dice@0.5 | S_alpha | F_beta^w | E_phi | mDice | empty frames |
|---|---|---|---|---|---|---|
| SAM3 text-only ("animal") | .351 | .664 | .328 | .537 | .341 | 75.6 % |
| SAM3 text + CMAS (`moca_animal.pt`) | **.621** (paper .622\*) | **.784** | **.583** | **.844** | **.608** | 11.9 % |

\* The paper took Dice@0.5 from its saved uint8 maps (> 127, i.e. probability >= 128/255): .62155. The release counts
probability > 0.5: .62150. The script prints both. With the paper's fp32 vector, the release's soft maps are bit-identical
to the paper's on all 745 frames. All other columns equal the paper's Table 2 / supplement values.

`rebuild` is exact given the same steering DB: the release search on the paper's DB picks encoder.4 with the paper's LOO
gain. A fresh collection is not exact, because the click optimisation is GPU-nondeterministic and 5 frames is a small
budget. Over 5 fresh collections the search picked encoder.4 three times, encoder.1 and encoder.3 once each. Tested
rebuilds scored Dice@0.5 .578 (encoder.4), .545 (encoder.3) and .320 (encoder.1, below text-only). `--site paper`
(encoder.4, alpha from the rule: 3.158) scored .603. Use the shipped pack to reproduce the paper.

## Medical: RAOS / MRISegmenter

Shipped vectors and rebuilt vectors with Medical-SAM3 (install: [MEDICAL.md](MEDICAL.md#install)).

```bash
# data layout: docs/DATA.md (or CMAS_RAOS_ROOT / CMAS_MRISEG_ROOT)
python examples/medical_example.py apply --dataset RAOS --max_cases 5 [--reverse]          # shipped paper vectors
python examples/medical_example.py rebuild --dataset MRISEG [--kind reverse_click] [--apply --max_cases 5]
```
`apply` writes `outputs/medical/<dataset>/<arm>/segs/*.npz`, `<arm>/results.json` (same layout as the research scorer)
and `summary.json`. `rebuild` re-collects the 5 support volumes listed in
[`examples/data/medical_splits.json`](../examples/data/medical_splits.json) (names only), runs the leave-one-volume-out
search and writes `rebuild_<kind>/pack.pt` + `search.json`.

Verified run (2026-11-16, RTX 5090, release environment, shipped fp16 packs; `apply --max_cases 5`, then
`apply --max_cases 2 --reverse`; the first volumes of the test lists in `examples/data/medical_splits.json`). Class-mean
DSC / NSD over these volumes, next to the paper's runs of the same volumes:

| dataset | arm | volumes | this release | paper (same volumes) |
|---|---|---|---|---|
| RAOS | text only | 5 | 0.5379 / 0.5585 | 0.5379 / 0.5585 (0 voxels differ) |
| RAOS | text + CMAS | 5 | 0.6299 / 0.6479 | 0.6297 / 0.6478 |
| RAOS | click only | 2 | 0.6512 / 0.5978 | 0.6512 / 0.5978 (0 voxels) |
| RAOS | click + reverse vector | 2 | 0.6927 / 0.6488 | 0.6930 / 0.6492 |
| RAOS | text + click | 2 | 0.6630 / 0.7310 | 0.6630 / 0.7310 (0 voxels) |
| MRISegmenter | text only | 5 | 0.4260 / 0.4213 | 0.4260 / 0.4214 |
| MRISegmenter | text + CMAS | 5 | 0.4826 / 0.4694 | 0.4822 / 0.4693 |
| MRISegmenter | click only | 2 | 0.6429 / 0.6065 | 0.6436 / 0.6087 |
| MRISegmenter | click + reverse vector | 2 | 0.6815 / 0.6445 | 0.6817 / 0.6447 |
| MRISegmenter | text + click | 2 | 0.7074 / 0.7371 | 0.7074 / 0.7389 |

The remaining differences (at most 0.2 % of the voxels of a volume) come from the fp16 storage of the shipped vectors
and from paper volumes that were run on other GPUs (TITAN RTX hosts); with the paper's fp32 vectors on the same GPU the
release reproduces the research code voxel for voxel. Rebuilding the vectors from the
5 support volumes (`rebuild`) picks the paper's site for all four packs (RAOS / MRISegmenter, CMAS / reverse) with alpha
within 1.1 % of the paper's; the vectors themselves vary slightly between runs because the click (or text)
optimisation is not bit-deterministic on GPU (class-vector cosine to the paper's >= .93, median .998).
Run time: ~10 min per volume and arm on an RTX 5090 (one detector pass per slice and class), ~35 min on a TITAN RTX.

The full-test-set paper results of the shipped vectors are in [MEDICAL.md](MEDICAL.md#paper-results-of-the-shipped-vectors).

## Your own images

[`examples/build_and_apply.py`](../examples/build_and_apply.py) builds a pack from folders of `<name>.jpg` +
`<name>_mask.png` and applies it (API: [NATURAL.md](NATURAL.md)). [`examples/slim_pack.py`](../examples/slim_pack.py)
keeps only selected classes of a pack (`python examples/slim_pack.py <full pack> <out> [--prompts ...]`).

## Data attribution

The support and query masks in `examples/data/lvis_examples.json` are derived from the LVIS v1
annotations (Gupta et al., CVPR 2019; https://www.lvisdataset.org), licensed CC BY 4.0. Each mask is the union of the
class's instance masks, stored as COCO RLE. The images are not included: they are fetched from the COCO 2017 servers
and remain under their Flickr licences (the `license_id` field refers to `coco_licenses` in the same file, where known).
The iSAID-5i example uses the iSAID dataset (Waqas Zamir et al., CVPRW 2019) on DOTA images, academic use only,
in the iSAID-5i split of SDM-Net (Yao et al., TGRS 2021). Nothing from it is redistributed here. The MoCA-Mask example uses MoCA-Mask
(Cheng et al., CVPR 2022), derived from MoCA (Lamdouar et al., ACCV 2020). Nothing from it is redistributed here;
`assets/packs/moca_animal.pt` holds only a steering vector computed from 5 of its training frames.
