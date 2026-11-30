# Example steering packs

Small CMAS steering packs (fp16 vectors, loaded back as fp32) so the examples and the demo work without
building anything. Each was built with the release code from **5 annotated images per class** (optimised click per
support; one site and one alpha for the whole task; V_c per class), exactly as in `examples/`.

| file | task | site | alpha | classes | size |
|---|---|---|---|---|---|
| `lvis_5classes.pt` | LVIS, 5 classes, supports = 5 fixed LVIS-train images per class | encoder.3.self_attn | 2.329 | thermometer, flashlight, pastry, gravy boat, dinghy | 13.3 MB |
| `isaid5i_fold0_ship_basketball_court.pt` | iSAID-5i fold 0 (5 classes, 5 iSAID-train patches each) | encoder.1 | 3.827 | ship, basketball court | 5.3 MB |
| `isaid5i_fold2_soccer_ball_field.pt` | iSAID-5i fold 2 (5 classes, 5 iSAID-train patches each) | encoder.3.self_attn | 2.674 | soccer ball field | 2.7 MB |
| `moca_animal.pt` | MoCA-Mask, the paper's K = 5 run (Table 2): middle annotated frame of 5 training videos, prompt "animal" | encoder.4 | 3.244 | animal | 2.7 MB |

`moca_animal.pt` is not a release rebuild: it is the paper's own vector, converted from the research steering DB of the
K = 5 run (V and alpha bit-identical to the research formula, then stored in
fp16). With it, `examples/moca_example.py apply` reproduces the paper's MoCA-Mask predictions.

The iSAID packs keep only the showcase classes: site and alpha belong to the whole fold task, and at test time only the
prompted class's vector is used, so dropping the other classes changes no prediction. They were made with
`python examples/slim_pack.py <full pack> <out> [--prompts ...]`.

Check against the full fp32 packs on all 28 example queries of the demo (16 LVIS, 12 iSAID-5i): 23 / 28 default-output
masks pixel-identical, the other 5 differ by at most 2 pixels (fp16 rounding); mean IoU with the ground truth 0.8668 in
both cases; top-1 scores equal to ~1e-4.

Use: `SteeringPack.load("assets/packs/lvis_5classes.pt")`, or in the demo load the file in *3. Build CMAS* and run
*4. Apply* with one of the pack's class names. The images are not included (COCO images are downloaded by
`examples/lvis_fewshot.py`; iSAID / DOTA are academic-use only, get the SDM-Net iSAID-5i patches yourself; MoCA-Mask: see
[docs/DATA.md](../../docs/DATA.md)). Example scripts and verified runs: [docs/EXAMPLES.md](../../docs/EXAMPLES.md).

## The paper's full fold packs (LVIS-92i, iSAID-5i)

These are the paper's own steering packs, one per fold with **all** classes of the fold, converted from the research
steering DBs like `moca_animal.pt`: V_c (mean over the class's supports of the activation difference at the site) and the
fold's alpha are bit-identical to the vectors and alpha of the paper's test, then stored in fp16. Supports = 5 fixed
training images per class (LVIS: LVIS v1 train, 18 rare classes have 1-4; iSAID: iSAID train patches). One site and one
alpha per fold (r = 1), V_c per class; keys are the text prompts of the paper's protocol (LVIS: the LVIS v1 `name` with
`_` -> space, parentheses kept, e.g. `gravy boat`, `bow (weapon)`; iSAID: the lower-case class name). `pack.info` holds
dataset, fold, site, alpha, `class_ids` (prompt -> LVIS / iSAID class id), `supports` and `valid_supports`.

| file | where | site | alpha | classes | size |
|---|---|---|---|---|---|
| `isaid5i_fold0.pt` | in this folder | encoder.1 | 3.615 | ship, storage tank, baseball diamond, tennis court, basketball court | 13.3 MB |
| `isaid5i_fold1.pt` | in this folder | encoder.3 | 3.685 | ground track field, bridge, large vehicle, small vehicle, helicopter | 13.3 MB |
| `isaid5i_fold2.pt` | in this folder | encoder.3.self_attn | 2.636 | swimming pool, roundabout, soccer ball field, plane, harbor | 13.3 MB |
| `lvis92i_fold0.pt` | release `v1.0-packs` | encoder.3.self_attn | 3.152 | 92 LVIS-92i classes of fold 0 | 244.2 MB |
| `lvis92i_fold1.pt` | release `v1.0-packs` | encoder.3.self_attn | 3.114 | 92 LVIS-92i classes of fold 1 | 244.2 MB |
| `lvis92i_fold2.pt` | release `v1.0-packs` | encoder.3.self_attn | 3.208 | 92 LVIS-92i classes of fold 2 | 244.2 MB |
| `lvis92i_fold3.pt` | release `v1.0-packs` | encoder.3.self_attn | 3.204 | 92 LVIS-92i classes of fold 3 | 244.2 MB |
| `lvis92i_fold4.pt` | release `v1.0-packs` | encoder.3.self_attn | 3.140 | 92 LVIS-92i classes of fold 4 | 244.2 MB |
| `lvis92i_fold5.pt` | release `v1.0-packs` | encoder.3.self_attn | 3.005 | 92 LVIS-92i classes of fold 5 | 244.2 MB |
| `lvis92i_fold6.pt` | release `v1.0-packs` | encoder.3.self_attn | 3.301 | 92 LVIS-92i classes of fold 6 | 244.2 MB |
| `lvis92i_fold7.pt` | release `v1.0-packs` | encoder.3.self_attn | 3.368 | 92 LVIS-92i classes of fold 7 | 244.2 MB |
| `lvis92i_fold8.pt` | release `v1.0-packs` | encoder.3.self_attn | 3.276 | 92 LVIS-92i classes of fold 8 | 244.2 MB |
| `lvis92i_fold9.pt` | release `v1.0-packs` | encoder.3.self_attn | 3.396 | 92 LVIS-92i classes of fold 9 | 244.2 MB |

The LVIS-92i packs are too large for git (~244 MB each, 2.4 GB in total) and are attached to the GitHub release
[`v1.0-packs`](https://github.com/ZhNuren/cmas-release/releases/tag/v1.0-packs). Download them (SHA-256 checked,
resumable, standard library only) with
```bash
python scripts/download_packs.py                 # all 10 folds -> assets/packs/lvis92i/
python scripts/download_packs.py --folds 0,2     # some folds
```
Which fold a class belongs to: `pack.info["class_ids"]` of each fold pack, or `lvis92i_fold` in
[`examples/data/lvis_examples.json`](../../examples/data/lvis_examples.json) for the example classes. Checked against
the paper's stored test records with the release code (`SteeringPack.load` + `Steerer` + `predict`): on 120 iSAID-5i val pairs (40 per
fold) and 95 LVIS-92i episodes (20 for folds 0-2, 5 for folds 3-9), half of them chosen where the paper's CMAS output
differs from text-only, the default-output masks match the paper's records: on the folds whose paper test ran on the same
GPU type (RTX 5090; LVIS folds 0, 1, 3, 4, 5, 7, 8, 9, iSAID folds 1, 2) the fp32 vectors give pixel-identical stats on
all 150 / 150, the fp16 packs on 116 / 150 with |Dice difference| <= 2.1e-4; over all folds, 157 / 215 fp16 results are
pixel-identical, max |Dice difference| 4.8e-4 (folds run on a TITAN RTX in the paper, where text-only itself differs by
up to 4.2e-4), and empty / non-empty agrees on 215 / 215.

Use them like any pack (a class outside the pack, or a prompt written differently, is predicted text-only):
```python
from cmas import Sam3Adapter, SteeringPack, Steerer, predict
sam = Sam3Adapter.load("checkpoints/sam3.pt")
pack = SteeringPack.load("assets/packs/lvis92i/lvis92i_fold2.pt")     # site encoder.3.self_attn, alpha 3.208
pred = predict(sam, image, "thermometer", Steerer(sam, pack))           # pred.mask: SAM3's default output, steered
```
or with the example scripts: `examples/lvis_fewshot.py --pack "assets/packs/lvis92i/lvis92i_fold{fold}.pt"` and
`examples/isaid_fewshot.py --pack "assets/packs/isaid5i_fold{fold}.pt"` ([docs/EXAMPLES.md](../../docs/EXAMPLES.md)).
The small showcase packs above are kept for the demo and are release rebuilds (iSAID: alpha 3.827 / 2.674 instead of the
paper's 3.615 / 2.636).
