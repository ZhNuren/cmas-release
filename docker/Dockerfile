# syntax=docker/dockerfile:1
#
# CMAS images. Two targets, because SAM3 and Medical-SAM3 both provide a Python package named `sam3` and cannot be
# installed in the same environment (docs/INSTALL.md):
#   natural  SAM3 (official, pinned commit) + cmas: demo/app.py, LVIS / iSAID-5i / MoCA-Mask examples
#   medical  Medical-SAM3 clone (pinned commit) + cmas.medical: demo/medical_app.py, medical example, data scripts
#
#   docker build -f docker/Dockerfile --target natural -t cmas:natural .
#   docker build -f docker/Dockerfile --target medical -t cmas:medical .
#
# No checkpoints or datasets are included (licences). Mount them at runtime:
#   /checkpoints  sam3.pt and / or checkpoint_3D_checkpoint8.pt
#   /data         datasets in the docs/DATA.md layout
#   /outputs      everything the examples and demos write
# See docs/DOCKER.md.

# CUDA base image: only the CUDA user-space setup is needed (the torch wheel ships its own CUDA 12.8 runtime and cuDNN),
# so the small `base` flavour is enough. Ubuntu 24.04 provides Python 3.12 from its own archive.
ARG CUDA_IMAGE=nvidia/cuda:12.8.1-base-ubuntu24.04

# ---------------------------------------------------------------------------------------------------------------------
FROM ${CUDA_IMAGE} AS base

# UID / GID of the non-root user: set them to your own (--build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g))
# so files written to /outputs belong to you.
ARG USER_UID=1000
ARG USER_GID=1000

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH} \
    GRADIO_ANALYTICS_ENABLED=False

# git: pip install of SAM3 from GitHub, Medical-SAM3 clone (cmas.medical also reads its commit with git).
# libgl1 / libglib2.0: OpenCV (pysodmetrics) and scikit-image runtime libraries. Video I/O uses the ffmpeg binary
# bundled with imageio-ffmpeg (the `demo` extra), so no system ffmpeg is installed.
# gcc / libc6-dev / python3.12-dev: Triton (used by SAM3's perflib kernels, e.g. connected components in Medical-SAM3
# inference) compiles a small CUDA driver stub with the system C compiler on first use.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev gcc libc6-dev ca-certificates git libgl1 libglib2.0-0t64 \
 && rm -rf /var/lib/apt/lists/*

# Non-root user. Ubuntu 24.04 images ship a user `ubuntu` with UID 1000; remove it so the default UID is free.
RUN (userdel -r ubuntu 2>/dev/null || true) \
 && groupadd -o -g "${USER_GID}" cmas \
 && useradd -o -m -u "${USER_UID}" -g "${USER_GID}" -s /bin/bash cmas

COPY docker/constraints.txt /opt/constraints.txt
RUN python3.12 -m venv /opt/venv \
 && pip install --upgrade pip \
 && pip install -c /opt/constraints.txt setuptools wheel \
 && pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0

# Mount points. The repository's default relative paths (checkpoints/, data/, outputs/) are symlinks to them, so every
# command of the docs works unchanged from the repository root inside the container.
RUN mkdir -p /checkpoints /data /outputs /home/cmas/.cache && chown cmas:cmas /outputs /home/cmas/.cache

# ---------------------------------------------------------------------------------------------------------------------
FROM base AS natural

# Official SAM3 at the commit the release was verified on. einops, psutil and pycocotools are imported by SAM3's
# model builder but not declared in its package metadata.
RUN pip install -c /opt/constraints.txt \
        "sam3 @ git+https://github.com/facebookresearch/sam3.git@6dbb02bd38288df755dfa1378000a861e65b84f6" \
        einops psutil pycocotools

WORKDIR /opt/cmas
COPY --chown=cmas:cmas . /opt/cmas
RUN pip install -c /opt/constraints.txt -e ".[demo,examples,moca]" \
 && ln -sfn /checkpoints checkpoints && ln -sfn /data data && ln -sfn /outputs outputs \
 && chown cmas:cmas /opt/cmas && chown -h cmas:cmas checkpoints data outputs

# Build-time smoke test (CPU only): imports and every script's argument parser.
RUN python -c "import pkg_resources, cmas, gradio, imageio_ffmpeg, pycocotools, py_sod_metrics; \
from sam3.model_builder import build_sam3_image_model; import sam3; print('sam3 from', sam3.__file__)" \
 && python demo/app.py --help >/dev/null \
 && for s in lvis_fewshot isaid_fewshot moca_example build_and_apply slim_pack; do \
        python examples/$s.py --help >/dev/null || exit 1; done

ENV CMAS_SAM3_CKPT=/checkpoints/sam3.pt \
    CMAS_DATA_ROOT=/data \
    CMAS_MOCA_ROOT=/data/moca/MoCA_Video \
    CMAS_ISAID_ROOT=/data/isaid5i/iSAID_patches

USER cmas
EXPOSE 7860
CMD ["python", "demo/app.py", "--host", "0.0.0.0", "--port", "7860"]
LABEL org.opencontainers.image.source="https://github.com/ZhNuren/cmas-release" \
      org.opencontainers.image.description="CMAS: Cross-Modal Activation Steering for promptable segmentation models (SAM3, natural images). No model weights or datasets included." \
      org.opencontainers.image.licenses="MIT AND LicenseRef-SAM-License"

# ---------------------------------------------------------------------------------------------------------------------
FROM base AS medical

# Medical-SAM3 (a SAM3 fork whose package is also named `sam3`) is NOT pip-installed: cmas.medical puts the clone first
# on sys.path (MEDICAL_SAM3_ROOT). Shallow fetch of the pinned commit; the .git folder is kept for the commit check.
ARG MEDICAL_SAM3_COMMIT=b610242cf814016191403986f2f58483b4d707fc
RUN git init -q /opt/Medical-SAM3 \
 && git -C /opt/Medical-SAM3 remote add origin https://github.com/AIM-Research-Lab/Medical-SAM3 \
 && git -C /opt/Medical-SAM3 fetch -q --depth 1 origin "${MEDICAL_SAM3_COMMIT}" \
 && git -C /opt/Medical-SAM3 checkout -q FETCH_HEAD \
 && git config --system --add safe.directory /opt/Medical-SAM3 \
 && test "$(git -C /opt/Medical-SAM3 rev-parse --short=7 HEAD)" = "$(echo ${MEDICAL_SAM3_COMMIT} | cut -c1-7)"

# Medical-SAM3's inference dependencies (its requirements.txt also lists training-only packages such as hydra, decord
# and fairscale, which the 3D inference path does not import): timm, ftfy, regex, iopath, huggingface_hub come with the
# `medical` extra; einops, psutil, pycocotools and tqdm are imported by its model code.
WORKDIR /opt/cmas
COPY --chown=cmas:cmas . /opt/cmas
RUN pip install -c /opt/constraints.txt einops psutil pycocotools tqdm \
 && pip install -c /opt/constraints.txt -e ".[medical,nifti,medical-demo]" \
 && ln -sfn /checkpoints checkpoints && ln -sfn /data data && ln -sfn /outputs outputs \
 && mkdir -p third_party && ln -sfn /opt/Medical-SAM3 third_party/Medical-SAM3 \
 && chown cmas:cmas /opt/cmas third_party && chown -h cmas:cmas checkpoints data outputs third_party/Medical-SAM3

# Build-time smoke test (CPU only): no official sam3 in this environment, Medical-SAM3's sam3 is the one imported.
RUN python -c "import importlib.util, sys; sys.exit('official sam3 must not be installed here' if importlib.util.find_spec('sam3') else 0)" \
 && python -c "from cmas.medical.backend import import_medical_sam3; import_medical_sam3('/opt/Medical-SAM3'); \
import sam3; assert sam3.__file__.startswith('/opt/Medical-SAM3/'), sam3.__file__; \
import gradio, nibabel, plotly, skimage, pandas, scipy; print('sam3 from', sam3.__file__)" \
 && python demo/medical_app.py --help >/dev/null \
 && python examples/medical_example.py --help >/dev/null \
 && python scripts/prepare_raos.py --help >/dev/null && python scripts/prepare_mriseg.py --help >/dev/null

ENV MEDICAL_SAM3_ROOT=/opt/Medical-SAM3 \
    CMAS_MEDSAM3_CKPT=/checkpoints/checkpoint_3D_checkpoint8.pt \
    CMAS_DATA_ROOT=/data \
    CMAS_LIVE_DIR=/outputs/medical_live

USER cmas
EXPOSE 7861
CMD ["python", "demo/medical_app.py", "--host", "0.0.0.0", "--port", "7861"]
LABEL org.opencontainers.image.source="https://github.com/ZhNuren/cmas-release" \
      org.opencontainers.image.description="CMAS: Cross-Modal Activation Steering for promptable segmentation models (Medical-SAM3, 3D medical volumes). No model weights or datasets included." \
      org.opencontainers.image.licenses="MIT AND LicenseRef-SAM-License"
