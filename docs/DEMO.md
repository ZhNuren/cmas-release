# Gradio demos

[← Back to README](../README.md)

Two local Gradio demos show CMAS interactively: `demo/app.py` runs it on SAM3 for natural images and videos (build a
steering pack from annotated examples, apply it to text-only inference, test-time adaptation from clicks on video
frames), and `demo/medical_app.py` runs it on Medical-SAM3 for 3D CT / MRI / CBCT volumes (CMAS packs, clicked-slice
test-time adaptation, reverse steering for click-only annotation). Both bind to localhost only. All model work goes
through the same code as the Python API, so a pack built in a demo is a regular steering pack.

**Contents**
- [Natural images and video (demo/app.py)](#natural-images-and-video-demoapppy)
  - [Launch](#launch)
  - [Examples tab](#examples-tab)
  - [Tabs 2–4: Supports, Build CMAS, Apply](#tabs-24-supports-build-cmas-apply)
  - [Video (frame by frame)](#video-frame-by-frame)
  - [Build a pack from support videos](#build-a-pack-from-support-videos)
  - [With a steering pack](#with-a-steering-pack)
  - [Test-time adaptation (clicks on frames)](#test-time-adaptation-clicks-on-frames)
- [Medical 3D demo (demo/medical_app.py)](#medical-3d-demo-demomedical_apppy)

## Natural images and video (demo/app.py)

### Launch

```bash
python demo/app.py --checkpoint checkpoints/sam3.pt --port 7860      # http://127.0.0.1:7860 (localhost only)
```
`--checkpoint` defaults to `CMAS_SAM3_CKPT`; `--examples` (or `CMAS_EXAMPLES`) points to an optional local manifest
for the Examples tab; `--host` / `--device` as usual. One GPU with ~10 GB free is enough for COCO-sized images.
Install: `pip install -e ".[demo]"` ([INSTALL.md](INSTALL.md)).

### Examples tab

Shown only with `--examples`: ready-made queries (LVIS / iSAID-5i / MoCA-Mask) where SAM3 text-only finds nothing,
with ground truth, text-only and text + CMAS side by side, using a saved steering pack (no building needed). The
manifest only points to local files, so no dataset images are shipped; create it with
`python demo/make_examples_manifest.py ...`. `demo/make_examples_manifest.py --moca_root ...` adds a MoCA-Mask frame
to the Examples tab and the same test video to the Video tab. Only local paths go into the manifest; no images are
copied.

### Tabs 2–4: Supports, Build CMAS, Apply

1. Enter the class name. 2. Upload support photos one by one; click the object (positive / negative clicks; SAM3 text +
clicks shows the mask) and *Accept*. 3. *Build CMAS*: optimised clicks, collection, leave-one-support-out site search
with >= 3 supports (otherwise the default site `encoder.3.self_attn`), alpha by the rule; shows the site, alpha and the
supports' LOO gain, and offers the steering pack (.pt) for download. 4. Upload query photos: text-only vs text + CMAS
side by side (default output, instance count, best score, empty-output flag; optional top-1 view). 5. Load a saved
pack to reuse it. Supports are downscaled to a longer side of 1024 px for the click optimisation (GPU memory). Click markers
are small dots with a thin outline. A *Click size* slider next to the click type (in every click canvas: Supports, and the
Video tab's pack building and test-time adaptation) resizes them and redraws without re-running SAM3.
One GPU with ~10 GB free is enough for COCO-sized images.

The shipped packs ([assets/packs](../assets/packs/README.md)) can be loaded in *3. Build CMAS* and run in *4. Apply*
with one of the pack's class names.

### Video (frame by frame)

**Video (frame by frame)** tab: upload a video (mp4 / avi / mov / mkv / webm / gif), a zip of frames, or the frame images of a
folder. Enter the prompt and pick a pack: a shipped one (e.g. `moca_animal.pt`), the pack built in tabs 2-3, or an uploaded
`.pt`. SAM3's image model then runs text-only and text + CMAS on every n-th frame (slider; frame cap; frames downscaled to a
1280 px longer side). Each frame is an independent image: there is no tracking, as in the paper. Outputs:
- one video with the two arms side by side (tinted masks);
- per-frame plots of predicted area, best instance score and (with GT) Dice;
- a per-frame table and a zip of both arms' binary masks.

Optional GT masks (zip of PNGs) add per-frame and video-mean Dice in every Video sub-tab:
- **Formats:** binary masks (0 / 255 or 0 / 1) are auto-detected; label maps such as DAVIS instance PNGs take an id mapping,
  and only there is 255 treated as void.
- **Matching:** files are matched to frames by file stem (folders inside the zip are ignored), else by frame number. For
  frames decoded from a video, the k-th GT file is matched to video frame k (MoCA-Mask videos hold only the annotated
  frames), and the tab reports e.g. "GT: 155/155 frames matched".
- **Display:** GT is drawn as a yellow outline on the frame viewers and the results (toggle "show GT").

Video I/O needs `imageio[ffmpeg]` (in the `demo` extra).

The Video tab has three sub-tabs, in this order: **Build a pack from support videos** (opened first), **With a steering
pack**, and **Test-time adaptation (clicks on frames)**. The paragraph above describes *With a steering pack*.

### Build a pack from support videos

The build sub-tab builds a CMAS pack from frames of support videos and / or photos.
It uses the same code as the Supports / Build tabs (`collect_supports` -> `build_cmas`: optimised click, 40 Adam steps,
leave-one-support-out search over the 54 sites incl. `decoder.i.block` with >= 3 supports for some class,
alpha = mean rms(a) / mean rms(V_c)).
- *Add support files* adds sources at any time: several videos, frame zips or photos.
- Pick a source and a frame, type the class name, then either click on the object (live text + clicks mask, *Accept clicked
  mask*) or upload its mask: a binary PNG, or label maps / a zip of per-frame label maps with ids such as
  `bicycle=1; person=2`.
- Several classes are allowed.
- After *Build pack*, the top-12 sites can be chosen; alpha is recomputed by the rule at the chosen site. The pack becomes
  the session's pack for the other sub-tabs and is offered as a download. It is pre-selected (with its class as the prompt)
  in "With a steering pack", and *Use this pack on a video →* switches there.

Example (RTX 5090): supports were the middle frames of the DAVIS clips bike-packing and bmx-trees (instance masks,
bicycle + person) and 3 LVIS bicycle photos (7 supports, built in ~1 min). The search picked `decoder.1.block`
(LOO +.011, alpha 2.57). On bmx-bumps, video Dice was bicycle .642 -> .642 and person .648 -> .651. SAM3 text already finds
bicycles and people there (support text-only Dice .62-.97), so CMAS has little to fix.

### With a steering pack

See [Video (frame by frame)](#video-frame-by-frame): pick a pack and a prompt, run text-only vs text + CMAS on every
n-th frame, with optional GT.

### Test-time adaptation (clicks on frames)

The Video tab's **Test-time adaptation (clicks on frames)** sub-tab is the natural-image counterpart of the medical
demo's clicked slices (API: [NATURAL.md](NATURAL.md#test-time-adaptation-from-clicks)):
- Upload a video, frame zip or frame images; frames load automatically.
- Pick a frame: slider, typed frame number, the ◀◀ -5 / ◀ / ▶ / +5 ▶▶ steppers, or first / middle / last.
- Type a class name and click on the object: the first click starts the class with its own colour, and typing an existing
  name selects it. Each click runs SAM3 text + clicks live, with a top-1 fallback when nothing passes 0.5. A click with no
  frames or no class name shows a warning instead of doing nothing.
- *Run* builds each class's case vector and segments every loaded frame text-only and with text + alpha * V_c.
  Annotated frames keep their text + clicks output.
- Site and alpha come from a CMAS pack (shipped, built in this session, or uploaded), or from "none": `encoder.3.self_attn`
  with alpha = rms(a)/rms(v) per class.
- Overlaps between classes are shown in both tints, or resolved by score (each pixel goes to the class whose covering
  instance scores highest).
- Outputs: a side-by-side video with a class legend, a result-frame viewer with its own slider and steppers, per-class area plots, per-class mask zips, and per-class Dice if GT is
  given. GT can be class-folder PNGs, or label maps with an id mapping such as `person=2; bicycle=1` (DAVIS instance masks;
  255 = void, ignored).

Measured on an RTX 5090 (one click per object on one frame, Dice per class, video mean over all frames):
- MoCA-Mask flower_crab_spider_1 ("animal", the research run's 3 clicks on the middle frame):
  - text .000 -> TTA .697 with "none";
  - .180 with the MoCA pack's encoder.4 / alpha 3.24 (equal to the research TTA script);
  - the shipped 5-frame CMAS pack gives .863 on this video.
- A 16-frame pan over an LVIS query ("gravy boat" + "person"): gravy boat .000 -> .907 (shipped 5-shot LVIS CMAS pack:
  .782), person .950 -> .947.
- DAVIS 2017 clips:
  - scooter-board "scooter": .209 -> .327 ("none") / .641 (LVIS pack's site and alpha);
  - bmx-bumps "bicycle": .641 -> .596 / .637;
  - dogs-scale and the "person" classes: unchanged (within .005).

TTA helps where text-only fails and can hurt slightly where text already works. Processing takes ~0.35 s per frame and
class.

## Medical 3D demo (demo/medical_app.py)

> **Research use only — not for clinical diagnosis or treatment.**

```bash
pip install -e ".[medical,medical-demo]"                 # same environment as cmas.medical (see Install (medical))
python demo/medical_app.py --checkpoint checkpoints/checkpoint_3D_checkpoint8.pt --root third_party/Medical-SAM3 \
    --port 7861                                           # http://127.0.0.1:7861 (localhost only)
```
Install (medical): [MEDICAL.md](MEDICAL.md#install). `--checkpoint` / `--root` default to `CMAS_MEDSAM3_CKPT` /
`MEDICAL_SAM3_ROOT`. Further flags: `--manifest` (or `CMAS_MEDICAL_MANIFEST`) for the precomputed tab, `--no-live`
(only the precomputed examples, no GPU / model), `--cache-dir` (cached surface meshes). All model work goes through
`cmas.medical` (one GPU with ~8 GB free; the model loads on first use and is unloaded after 20 idle minutes). Tabs:
- **Your own target (3D)**: upload a target volume (NIfTI, reoriented to LPS by default, or CVPR-style npz; intensity
  presets incl. *auto* and CT windows) and segment it text-only vs text + CMAS with a pack that is (a) built from 1-5
  annotated support volumes (label maps; leave-one-support-out site search with >= 3 supports, else
  `encoder.0.cross_attn`), (b) built from slices you click (Medical-SAM3 text + clicks gives each support mask), (c) the
  paper's RAOS / MRISegmenter / ToothFairy2 pack or a saved `.pt`; or (d) **clicked slices** of the target itself
  (per-case test-time adaptation: v_case = act(text + clicks) - act(text) on each clicked slice, averaged per organ,
  added at the pack's site and alpha; clicked slices keep their text + clicks output). Optional GT
  (with a label mapping) gives 3D Dice; label maps are exported in the input's original geometry (NIfTI + npz).
  In the UI, (a)–(c) are the sub-tabs *Build from label maps*, *Build from clicks (no masks)* and *Load a pack* under
  *With a CMAS pack*, and (d) is *Clicked slices (test-time adaptation)*; results are shown in a 3D view and per slice.
- **Annotate with clicks (reverse steering)**: click-only vs click + reverse (text -> click) vector per slice; accepted
  slices form a label map. Sub-tabs: *Paper vector*, *Build from your supports*, *Load a pack*, *Annotate a volume*.
- **Paper examples (precomputed)**: only with `--manifest` (built by `demo/make_medical_manifest.py` from the paper's
  stored test predictions, which are not shipped).

Uploads and exports go to `CMAS_LIVE_DIR` (default: a `cmas_medical_live` folder in the system temp dir).
**Research use only — not for clinical diagnosis or treatment.**
