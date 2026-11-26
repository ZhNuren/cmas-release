# Docker

[← Back to README](../README.md)

Two Docker images package the two CMAS environments of [INSTALL.md](INSTALL.md): `cmas:natural` (SAM3 for natural
images and videos: `demo/app.py`, the LVIS-92i / iSAID-5i / MoCA-Mask examples) and `cmas:medical` (Medical-SAM3 V2
for 3D volumes: `demo/medical_app.py`, the medical example, the data conversion scripts). They are two targets of one
Dockerfile because SAM3 and Medical-SAM3 both provide a package named `sam3` and cannot share an environment. Both
use Python 3.12, torch 2.10 + CUDA 12.8 (the verified setup), the pinned SAM3 / Medical-SAM3 commits and the shipped
steering packs. **No model weights or datasets are included** (licences): they are mounted into the container at
runtime.

Verified (RTX 5090, 2026-11-26, images built from a clean checkout): `moca_example.py apply` on the test video
copperhead_snake gives Dice@0.5 .044 -> .727 (text-only -> text + CMAS), and `medical_example.py apply --dataset RAOS
--max_cases 1` gives DSC .4054 -> .4936 with label maps identical voxel for voxel to the native environment of
[INSTALL.md](INSTALL.md); both demos start and serve their page.

**Contents**
- [Prerequisites](#prerequisites)
- [Pull the prebuilt images](#pull-the-prebuilt-images)
- [Build](#build)
- [Mounts and environment](#mounts-and-environment)
- [GPU access](#gpu-access)
- [Demos](#demos)
- [Examples](#examples)
- [Docker Compose](#docker-compose)
- [GPU memory and image size](#gpu-memory-and-image-size)
- [Troubleshooting](#troubleshooting)

## Prerequisites

- Linux with an NVIDIA GPU and a driver that supports CUDA 12.8 (driver >= 570).
- Docker Engine with BuildKit (Docker >= 23) and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- The weights, downloaded as in [INSTALL.md](INSTALL.md#sam3-weights) (`sam3.pt`, Hugging Face `facebook/sam3`, access
  on request) and [INSTALL.md](INSTALL.md#medical-sam3-3d-volumes) (`checkpoint_3D_checkpoint8.pt`, 10.3 GB). The
  Medical-SAM3 code itself is cloned inside the medical image; no local clone is needed.
- Datasets as needed, in the layout of [DATA.md](DATA.md#recommended-layout).

## Pull the prebuilt images

Both images are published on the GitHub Container Registry, so you can skip the build:
```bash
docker pull ghcr.io/zhnuren/cmas:natural       # or the fixed version :natural-v1.0
docker pull ghcr.io/zhnuren/cmas:medical       # or :medical-v1.0
docker tag ghcr.io/zhnuren/cmas:natural cmas:natural   # optional: use the short names of the commands below
docker tag ghcr.io/zhnuren/cmas:medical cmas:medical
```
Each is about 5 GB to download (about 14 GB on disk; the two share their base layers). They contain the code and its
dependencies only (no weights, no data) and were built with the container user's UID / GID 1000: if your user ID is
different, add `--user $(id -u):$(id -g)` to `docker run`, or build the images yourself (next section).

## Build

From the repository root:
```bash
docker build -f docker/Dockerfile --target natural -t cmas:natural \
    --build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g) .
docker build -f docker/Dockerfile --target medical -t cmas:medical \
    --build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g) .
```
Always pass `--target`. The build downloads torch from the PyTorch cu128 index, SAM3 from
`github.com/facebookresearch/sam3` (natural) or clones `github.com/AIM-Research-Lab/Medical-SAM3` (medical), each at
the commit the release was verified with. Version pins for the other packages are in `docker/constraints.txt`. Each
build ends with a CPU-only smoke test (imports and every script's `--help`), so no GPU is needed to build.
`USER_UID` / `USER_GID` (default 1000) set the container's non-root user, so files written to `/outputs` belong to you.

## Mounts and environment

| container path | contents | environment default |
|---|---|---|
| `/checkpoints` | `sam3.pt` and / or `checkpoint_3D_checkpoint8.pt` | `CMAS_SAM3_CKPT=/checkpoints/sam3.pt`, `CMAS_MEDSAM3_CKPT=/checkpoints/checkpoint_3D_checkpoint8.pt` |
| `/data` | datasets in the [DATA.md](DATA.md#recommended-layout) layout | `CMAS_DATA_ROOT=/data`, `CMAS_MOCA_ROOT=/data/moca/MoCA_Video`, `CMAS_ISAID_ROOT=/data/isaid5i/iSAID_patches` |
| `/outputs` | everything the examples and demos write | `CMAS_LIVE_DIR=/outputs/medical_live` (medical demo) |
| `/opt/Medical-SAM3` | Medical-SAM3 clone (medical image only, built in) | `MEDICAL_SAM3_ROOT=/opt/Medical-SAM3` |

The working directory is the repository copy `/opt/cmas`; its `checkpoints/`, `data/` and `outputs/` (and, in the
medical image, `third_party/Medical-SAM3`) are links to the mounts, so all commands in the other docs pages work
unchanged inside the container. Create `outputs/` on the host before the first run (`mkdir -p outputs`); otherwise
Docker creates it owned by root and the container user cannot write to it. The commands below assume `checkpoints/`,
`data/` and `outputs/` in the current directory:
```bash
MOUNTS="-v $PWD/checkpoints:/checkpoints:ro -v $PWD/data:/data:ro -v $PWD/outputs:/outputs"
```
Any other host folder works the same way (`-v /path/to/MoCA_Video:/data/moca/MoCA_Video:ro`, or a single file:
`-v /path/to/sam3.pt:/checkpoints/sam3.pt:ro`). A file or folder cannot be mounted *inside* another read-only mount
(e.g. `/checkpoints/sam3.pt` while `/checkpoints` is mounted `:ro`): Docker then fails with
`make mountpoint ... read-only file system`; mount either the folder or the single files.

## GPU access

Two equivalent ways to give a container the GPUs, depending on how the NVIDIA Container Toolkit is set up:
- **CDI** (Container Device Interface; toolkit >= 1.14 generates the spec): `--device nvidia.com/gpu=all`
  (or `nvidia.com/gpu=0` for one GPU). This is the form used below and in the Compose file.
- **NVIDIA runtime hook**: `--gpus all` (or `--gpus device=0`). Needs `sudo nvidia-ctk runtime configure --runtime=docker`
  followed by a restart of the Docker daemon.

Check with `docker run --rm --device nvidia.com/gpu=all cmas:natural python -c "import torch; print(torch.cuda.is_available())"`.

## Demos

Natural images and videos ([DEMO.md](DEMO.md#natural-images-and-video-demoapppy)), at http://127.0.0.1:7860:
```bash
docker run --rm --device nvidia.com/gpu=all $MOUNTS -p 127.0.0.1:7860:7860 cmas:natural
```
Medical 3D ([DEMO.md](DEMO.md#medical-3d-demo-demomedical_apppy)), at http://127.0.0.1:7861:
```bash
docker run --rm --device nvidia.com/gpu=all $MOUNTS -p 127.0.0.1:7861:7861 cmas:medical
```
The default commands are `python demo/app.py --host 0.0.0.0 --port 7860` and
`python demo/medical_app.py --host 0.0.0.0 --port 7861`: the demos listen on all interfaces *inside* the container,
and `-p 127.0.0.1:...` keeps them reachable from the host only. Use `-p 7860:7860` to expose a demo on the network
(the demos have no authentication). Further flags go after the image name, with the full command, e.g.
```bash
docker run --rm --device nvidia.com/gpu=all $MOUNTS -p 127.0.0.1:7860:7860 cmas:natural \
    python demo/app.py --host 0.0.0.0 --port 7860 --examples outputs/examples_manifest.json
```
A manifest for `--examples` / `--manifest` holds file paths, so build it inside the container (paths under `/data`,
`/outputs`), e.g. `python demo/make_examples_manifest.py --out outputs/examples_manifest.json --moca_root data/moca/MoCA_Video`.

## Examples

Each command runs one script of [EXAMPLES.md](EXAMPLES.md) with the paths of the [DATA.md](DATA.md) layout; flags are
as documented there.

```bash
# LVIS-92i (fetches 41 COCO images; the named volume keeps them between runs)
docker run --rm --device nvidia.com/gpu=all $MOUNTS -v cmas-cache:/home/cmas/.cache cmas:natural \
    python examples/lvis_fewshot.py --out outputs/lvis
# iSAID-5i (data/isaid5i/iSAID_patches)
docker run --rm --device nvidia.com/gpu=all $MOUNTS cmas:natural \
    python examples/isaid_fewshot.py --out outputs/isaid
# MoCA-Mask with the shipped pack (data/moca/MoCA_Video); rebuild: python examples/moca_example.py rebuild --apply
docker run --rm --device nvidia.com/gpu=all $MOUNTS cmas:natural \
    python examples/moca_example.py apply --out outputs/moca --max_videos 2
# your own images: folders of <name>.jpg + <name>_mask.png
docker run --rm --device nvidia.com/gpu=all $MOUNTS cmas:natural \
    python examples/build_and_apply.py --prompt "rubber band" --supports data/my_supports --queries data/my_queries \
    --out outputs/own
# Medical-SAM3: RAOS / MRISegmenter (data/raos/cvpr_format, data/mrisegmenter/cvpr_format)
docker run --rm --device nvidia.com/gpu=all $MOUNTS cmas:medical \
    python examples/medical_example.py apply --dataset RAOS --max_cases 5 --out outputs/medical
docker run --rm --device nvidia.com/gpu=all $MOUNTS cmas:medical \
    python examples/medical_example.py rebuild --dataset MRISEG --apply --max_cases 5 --out outputs/medical
```
The conversion scripts of [DATA.md](DATA.md#datasets) run in the medical image and write into `data/`, so mount it
writable for them (CPU only):
```bash
docker run --rm -v $PWD/data:/data cmas:medical \
    python scripts/prepare_raos.py --src data/raos/raw --out data/raos/cvpr_format
```

## Docker Compose

`docker/docker-compose.yml` defines the services `natural-demo` and `medical-demo` (build target, GPUs via CDI, the
three mounts, ports bound to 127.0.0.1). Host paths are relative to `docker/`, i.e. the repository's `checkpoints/`,
`data/` and `outputs/`; override them with absolute paths in `CMAS_CHECKPOINTS`, `CMAS_DATA`, `CMAS_OUTPUTS`, the bind
address with `CMAS_BIND` and the build user with `CMAS_UID` / `CMAS_GID`.
```bash
mkdir -p outputs
CMAS_UID=$(id -u) CMAS_GID=$(id -g) docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml up natural-demo          # http://127.0.0.1:7860
docker compose -f docker/docker-compose.yml up medical-demo          # http://127.0.0.1:7861
# one-off example runs with the same image and mounts (no ports published)
docker compose -f docker/docker-compose.yml run --rm natural-demo python examples/moca_example.py apply --out outputs/moca
docker compose -f docker/docker-compose.yml run --rm medical-demo \
    python examples/medical_example.py apply --dataset RAOS --max_cases 5
```
The GPU reservation uses the CDI driver (`driver: cdi`, `device_ids: [nvidia.com/gpu=all]`); with the NVIDIA runtime
hook instead, replace it by `driver: nvidia`, `count: all`, `capabilities: [gpu]`.

## GPU memory and image size

- Natural demo and SAM3 examples: one GPU with ~10 GB free for COCO-sized images (fp32 SAM3).
- Medical demo: ~8 GB free; Medical-SAM3 inference ~6 GB. Loading the 10.3 GB Medical-SAM3 checkpoint also needs
  that much free host RAM.
- One run per GPU at a time is the tested setup; select a GPU with `--device nvidia.com/gpu=0` (or `--gpus device=0`).
- Image size: ~14 GB on disk each (~4.9 GB compressed), almost all of it torch and its CUDA libraries; the two
  images share their base layers. A first build downloads ~5 GB and takes a few minutes on a fast connection.

## Troubleshooting

- **`permission denied ... /var/run/docker.sock`**: your user is not in the `docker` group. `sudo usermod -aG docker $USER`,
  then log out and in (or run `newgrp docker`).
- **`could not select device driver "" with capabilities: [[gpu]]`** or a CDI error with `--gpus all`: the NVIDIA
  runtime is not configured for Docker. Use the CDI form `--device nvidia.com/gpu=all`, or run
  `sudo nvidia-ctk runtime configure --runtime=docker` and restart the Docker daemon.
- **`--gpus all` fails with a CDI error such as `AMD CDI spec not found`** although
  `--device nvidia.com/gpu=all` works: the Docker daemon was not restarted after `nvidia-ctk runtime configure`.
  Restart it, or keep using the CDI form.
- **`unresolvable CDI devices nvidia.com/gpu=all`**: no CDI spec yet; generate it with
  `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml` (toolkit >= 1.14), or use `--gpus all`.
- **`torch.cuda.is_available()` is False / `CUDA driver version is insufficient`**: the host driver is older than
  CUDA 12.8 requires (driver >= 570); update the driver. The CUDA toolkit on the host does not matter, only the driver.
- **`PermissionError` under `/outputs`**: the host folder is owned by another user (e.g. created by Docker as root).
  `mkdir -p outputs` before the first run, or rebuild with `--build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g)`.
- **Demo not reachable**: publish the port (`-p 127.0.0.1:7860:7860`); a custom command must keep `--host 0.0.0.0`.
- **`'sam3' is already imported from ...`**: the medical code ran in the natural image; use `cmas:medical` for
  `cmas.medical`, `demo/medical_app.py` and `examples/medical_example.py`.
