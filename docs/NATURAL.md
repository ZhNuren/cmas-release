# Natural images and videos: the SAM3 Python API

[← Back to README](../README.md)

The `cmas` package runs CMAS on SAM3's image model. SAM3 segments everything that matches a text prompt, but on
unfamiliar classes it often returns **nothing** (the presence score stays low) or the wrong object, even when a single
click on the object would fix it. You give a few annotated support images per class (the annotated
examples); CMAS places an optimised click on each, collects the steering vectors, runs Auto-Steering (site search and
alpha rule) and stores the result as a steering pack. At test time SAM3 is prompted with text only and the pack's
vector is added on every forward. Test-time adaptation (`cmas.tta`) builds the vector from a few clicks instead of
supports. Videos are processed frame by frame with the image model, without tracking, as in the paper.

**Contents**
- [Supports → pack → apply](#supports--pack--apply)
- [Several classes and folders of images](#several-classes-and-folders-of-images)
- [Shipped packs](#shipped-packs)
- [Test-time adaptation from clicks](#test-time-adaptation-from-clicks)
- [Click-only inference](#click-only-inference)
- [Notes](#notes)

## Supports → pack → apply

Installation and weights: [INSTALL.md](INSTALL.md). The protocol behind each call: [METHOD.md](METHOD.md).

```python
from cmas import Sam3Adapter, Support, collect_supports, build_cmas, Steerer, predict

sam = Sam3Adapter.load("checkpoints/sam3.pt")                    # fp32 SAM3 image model, one GPU
sups = [Support("rubber band", image, mask, name=f"s{i}") for i, (image, mask) in enumerate(pairs)]
collect_supports(sam, sups)                                      # optimised click + v at all 54 sites (~20-40 s each)
pack, search = build_cmas(sam, {"rubber band": sups})            # LOO site search (>= 3 supports) + alpha rule
print(pack.site, pack.alpha, search.gain if search else None)
pack.save("rubber_band.pt")

steerer = Steerer(sam, pack)
pred = predict(sam, query_image, "rubber band", steerer)         # pred.mask (default output), pred.top1_mask, pred.scores
text_only = predict(sam, query_image, "rubber band")
```

## Several classes and folders of images

Several classes: pass `{prompt: [supports]}` with all classes; one site and one alpha are chosen for the task,
V_c stays per class. [`examples/build_and_apply.py`](../examples/build_and_apply.py) does the same from folders of
`<name>.jpg` + `<name>_mask.png`.

## Shipped packs

Small fp16 packs built from 5 annotated images per class (LVIS, iSAID-5i, MoCA-Mask) ship in
[`assets/packs/`](../assets/packs/README.md), e.g. `SteeringPack.load("assets/packs/lvis_5classes.pt")`. How they were
built and how they compare with the fp32 originals is in that folder's README. The paper's own fold packs (all classes of
a fold, the paper's site, alpha and vectors) are `assets/packs/isaid5i_fold{0,1,2}.pt` and, for LVIS-92i, ten ~244 MB
files on the GitHub release `v1.0-packs` (`python scripts/download_packs.py [--folds 0,2]` -> `assets/packs/lvis92i/`).

## Test-time adaptation from clicks

**Test-time adaptation from clicks** (`cmas.tta`, no supports, no optimisation; the 2D counterpart of
`cmas.medical.build.case_vector`). The user clicks on the object in a few frames of a video. Per class, on each clicked
frame, the case vector is v = act(text + clicks) - act(text) at the steering site, with all clicks of the frame in one
point prompt. These are averaged over the clicked frames. The class's alpha * V is then added to text-only SAM3 on the
other frames, like a CMAS class vector:
```python
from cmas import mean_case_vector, tta_pack, Steerer, predict
cv = mean_case_vector(sam, {"f12": (frame12, [[x, y]], [1])}, "gravy boat", site="encoder.3.self_attn")
pack = tta_pack([cv])                      # alpha = rms(a) / rms(v) per class; or tta_pack([cv], alpha=pack.alpha)
pred = predict(sam, other_frame, "gravy boat", Steerer(sam, pack))
```
Measured results on MoCA-Mask, LVIS and DAVIS clips (through the demo's test-time adaptation tab) are in
[DEMO.md](DEMO.md#test-time-adaptation-clicks-on-frames).

## Click-only inference

The SAM3 package steers text-only inference (click → text). Reverse steering (text → click, for click-only
inference) is implemented for Medical-SAM3 in `cmas.medical` ([MEDICAL.md](MEDICAL.md#reverse-steering-and-clicks));
the paper's SAM3 click-only numbers are in the [README](../README.md#key-results).

## Notes

- **Precision.** CMAS runs SAM3 in fp32. At the pinned commit SAM3's ViT MLP uses a fused bf16 kernel that only works
  under a global bf16 autocast; `Sam3Adapter.load` swaps in the plain fp32 MLP forward (same weights), which is the
  setup all results were produced with.
- **Reproducibility.** The click optimisation's backward pass is not bit-deterministic on GPU, so re-collecting the
  same support can give a slightly different best step and v (the search and test given the same v are exact).
