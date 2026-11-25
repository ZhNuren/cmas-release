# Medical-SAM3 steering vectors (paper, Table 2 and reverse steering)

Vectors of the paper's Medical-SAM3 (V2 detector, one-pass) experiments, stored in fp16 (load as fp32; max relative
difference to the fp32 originals 4.5e-4). Each was built from the **middle slice of every class in 5 annotated
validation volumes** of the paper's 5/5 split; one site and one alpha (alpha = mean rms(a) / mean rms(V_c)) per
dataset, one vector per class.

| file | dataset | direction | site | alpha | classes | size |
|---|---|---|---|---|---|---|
| `raos_cmas_text.pt` | RAOS (CT) | click -> text (CMAS) | encoder.0.cross_attn | 1.675 | 19 | 12.6 MB |
| `raos_reverse_click.pt` | RAOS (CT) | text -> click | encoder.2 | 2.484 | 19 | 12.6 MB |
| `mrisegmenter_cmas_text.pt` | MRISegmenter (MRI) | click -> text (CMAS) | encoder.0.cross_attn | 1.844 | 33 | 21.9 MB |
| `mrisegmenter_reverse_click.pt` | MRISegmenter (MRI) | text -> click | encoder.1.cross_attn | 0.745 | 33 | 21.9 MB |
| `toothfairy2_cmas_text.pt` | ToothFairy2 (CBCT) | click -> text (CMAS) | encoder.1 | 2.789 | 13 | 8.6 MB |
| `toothfairy2_reverse_click.pt` | ToothFairy2 (CBCT) | text -> click | encoder.1 | 2.380 | 13 | 8.6 MB |

Format (`torch.load(..., weights_only=False)`): `{"target": site, "r": 1.0, "alpha", "rms_a", "rms_v", "volumes": support
volumes, "vectors": {class_id: tensor [1, 1296, 256]}, "kind", "dataset", "source"}`. The stored vectors are already
ALPHA-SCALED (vectors[c] = alpha * V_c; mean rms(vectors[c]) = alpha * rms_v): add vectors[c] itself, do not multiply by
alpha again. Class ids map to the text prompts in `class_names.json` (ToothFairy2: the paper's 14 label groups). Use them
with Medical-SAM3 at 504 px, adding vectors[c] at the site on every detector forward of a text-only (`cmas_text`) or
click-only (`reverse_click`) pass: `cmas.medical.MedicalPack.load` + `MedicalSteerer` (see [docs/MEDICAL.md](../../docs/MEDICAL.md)).
No images, labels or predictions are included (RAOS, MRISegmenter and ToothFairy2 have their own licences).
