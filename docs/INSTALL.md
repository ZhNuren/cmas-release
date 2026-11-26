# Installation

[← Back to README](../README.md)

CMAS is implemented for two models that must live in **separate environments**: SAM3 (natural images and videos,
`cmas`) and Medical-SAM3 V2 (3D volumes, `cmas.medical`). Medical-SAM3's package is a fork that is also named `sam3`,
so the two cannot be imported in the same process. This page covers both setups, the model weights and the optional
extras. Dataset downloads are in [DATA.md](DATA.md). Both environments are also available as Docker images
([DOCKER.md](DOCKER.md)).

**Contents**
- [SAM3 (natural images and videos)](#sam3-natural-images-and-videos)
- [SAM3 weights](#sam3-weights)
- [Medical-SAM3 (3D volumes)](#medical-sam3-3d-volumes)
- [Optional extras](#optional-extras)
- [Precision](#precision)

## SAM3 (natural images and videos)

```bash
python -m venv .venv && source .venv/bin/activate        # Python >= 3.10
pip install torch torchvision                              # pick the build for your CUDA (tested: 2.10 + cu128)
# official SAM3 at the commit the release was verified on
pip install "sam3 @ git+https://github.com/facebookresearch/sam3.git@6dbb02bd38288df755dfa1378000a861e65b84f6"
pip install -e ".[demo]"                                   # cmas + gradio 6.31.0
```
SAM3's own requirements (timm, ftfy, regex, iopath, ...) come with its package; see the SAM3 repository if
something is missing.

## SAM3 weights

The weights are **not** included. Request access to `facebook/sam3` on Hugging Face (the official SAM3 release) and
download `sam3.pt`, e.g. `hf download facebook/sam3 sam3.pt --local-dir checkpoints`. Use of the weights is governed
by SAM3's licence. Point CMAS to the file with `--checkpoint` or `CMAS_SAM3_CKPT=/path/to/sam3.pt`.

## Medical-SAM3 (3D volumes)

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
torch 2.10 + cu128 on an RTX 5090 (also TITAN RTX), fp32; ~6 GB GPU memory for inference.

Checkpoint checksums and the full recommended layout (`checkpoints/`, `third_party/`, `data/`) are in
[DATA.md](DATA.md#checkpoints).

## Optional extras

| extra | adds | needed for |
|---|---|---|
| `demo` | `gradio==6.31.0`, `imageio[ffmpeg]` | [natural-image demo](DEMO.md#natural-images-and-video-demoapppy), incl. video I/O of the Video tab |
| `examples` | `pycocotools` | [LVIS / iSAID-5i examples](EXAMPLES.md) |
| `moca` | `pysodmetrics` | optional S_alpha / F_beta^w / E_phi / mDice in the [MoCA-Mask example](EXAMPLES.md#moca-mask-video) |
| `medical` | scipy, timm, ftfy, regex, iopath, huggingface_hub | `cmas.medical` |
| `nifti` | nibabel | NIfTI input (`load_nifti`) |
| `medical-demo` | gradio, nibabel, plotly, scikit-image, pandas | [medical demo](DEMO.md#medical-3d-demo-demomedical_apppy) (with `medical`) |

```bash
pip install -e ".[examples]"                 # LVIS / iSAID-5i examples (pycocotools)
pip install -e ".[moca]"                     # MoCA-Mask extra metrics (py_sod_metrics)
pip install -e ".[medical,medical-demo]"     # medical demo, same environment as cmas.medical
```

## Precision

CMAS runs SAM3 in fp32. At the pinned commit SAM3's ViT MLP uses a fused bf16 kernel that only works under a global
bf16 autocast; `Sam3Adapter.load` swaps in the plain fp32 MLP forward (same weights), which is the setup all results
were produced with.
