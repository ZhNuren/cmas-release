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
