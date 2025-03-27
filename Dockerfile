#  Copyright (c) 2024. by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

FROM --platform=$BUILDPLATFORM continuumio/miniconda3:latest AS miniconda

# sudo docker buildx build --platform linux/amd64,linux/arm64 --tag akihikokayaba/osx-py3.12-torch2.5-cu12.1 --push . 2>&1 | tee /win/scallop/user/koku/temp/build.log

FROM --platform=$BUILDPLATFORM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04 as build-base
LABEL authors="gu"
CMD ["bin/bash"]
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        gpg \
        ccache \
        curl \
        git \
        wget \
        libjpeg-dev \
        libpng-dev \
        openssl \
        unzip \
        ninja-build && \
    rm -rf /var/lib/apt/lists/*
RUN /usr/sbin/update-ccache-symlinks
RUN mkdir /opt/ccache && ccache --set-config=cache_dir=/opt/ccache

RUN test -f /usr/share/doc/kitware-archive-keyring/copyright || \
    wget -O - https://apt.kitware.com/keys/kitware-archive-latest.asc \
        2>/dev/null \
        | gpg --dearmor - \
        | tee /usr/share/keyrings/kitware-archive-keyring.gpg >/dev/null
RUN echo 'deb [signed-by=/usr/share/keyrings/kitware-archive-keyring.gpg] https://apt.kitware.com/ubuntu/ jammy main' \
        | tee /etc/apt/sources.list.d/kitware.list >/dev/null
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        cmake gcc -y && \
    rm -rf /var/lib/apt/lists/*

# install Rust used to compile pylibjpeg-rle
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path
ENV PATH="/root/.cargo/bin:${PATH}"

ENV PATH /opt/conda/bin:$PATH
COPY --from=miniconda /opt/conda /opt/conda
RUN ln -s /opt/conda/etc/profile.d/conda.sh /etc/profile.d/conda.sh && \
    echo ". /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc && \
    echo "conda activate base" >> ~/.bashrc && \
    conda install -y python=3.12


RUN python3 -m pip install -U pip && \
    python3 -m pip install \
        numpy>=2.1.0\
        numba>=0.61.0 \
        cupy-cuda12x \
        mypy \
        ninja \
        psutil \
        setuptools \
        toml \
        pyarrow \
        jupyter \
        importlib_metadata \
        regex \
        python-dotenv \
        omegaconf \
        yacs \
        ftfy \
        pytest \
        tensorboard \
        tensorboardX


FROM --platform=$BUILDPLATFORM build-base AS build-bcpd

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libomp-dev liblapack-dev && \
    rm -rf /var/lib/apt/lists/*
RUN mkdir /opt/bcpd && \
    cd /opt/bcpd && \
    wget https://github.com/ohirose/bcpd/archive/refs/heads/master.zip && \
    unzip master.zip && \
    rm master.zip && \
    cd bcpd-master && \
    make -j$(nproc) OPT=-DUSE_OPENMP ENV=LINUX

FROM --platform=$BUILDPLATFORM build-base AS build-torch

ARG FORCE_CUDA=1
ARG TORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a"
ENV CUDA_HOME="/usr/local/cuda"
ARG DEBIAN_FRONTEND=noninteractive
RUN python3 -m pip install \
        torch==2.5.1 \
        torchvision \
        torchaudio \
        triton \
        lightning['extra'] \
        transformers \
        torchmetrics \
        kornia \
        vision-aided-loss \
        lpips clean-fid \
        peft \
        --extra-index-url https://download.pytorch.org/whl/cu121


RUN python3 -c \
        "import torch; import numpy; import torchvision; \
        print('torch', torch.__version__); \
        print('numpy', numpy.__version__)"

RUN python3 -mpip install -U pybind11 && \
    python3 -m pip install numpy>=2.1.3 eigen einops timm wandb && \
    python3 -m pip install flash-attn --no-build-isolation && \
    python3 -m pip install -v -U git+https://github.com/facebookresearch/xformers.git@main#egg=xformers && \
    python3 -m xformers.info && \
    python3 -m pip install accelerate transformers && \
    python3 -m pip install "git+https://github.com/huggingface/diffusers@v0.31.0" && \
    python3 -m pip install git+https://github.com/openai/CLIP.git && \
    python3 -m pip install open_clip_torch  && \
    python3 -m pip install ml-collections

RUN python3 -m pip install \
        scikit-learn scikit-learn-intelex scikit-image \
        shap xgboost \
        pandas polars-lts-cpu matplotlib seaborn \
        SciencePlots plotly \
        openpyxl xlsx2csv python-calamine fastexcel python-pptx \
        opencv-python opencv-contrib-python imageio[pyav] && \
    python3 -m pip install vtk SimpleITK pydicom metaimageio \
        pylibjpeg pylibjpeg[all] pyjpegls \
        cairosvg \
        pygifsicle && \
    python3 -m pip install -U numpy && \
    python3 -mpip install -U pybind11


FROM --platform=$BUILDPLATFORM build-torch AS build-dcnv4

ARG FORCE_CUDA=1
ARG TORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a"
RUN mkdir /opt/dcnv4  && cd /opt/dcnv4 && \
    git clone https://github.com/Kayaba-Akihiko/DCNv4.git ./ && \
    cd DCNv4_op && \
    python3 setup.py bdist_wheel --dist-dir /opt/dcnv4/wheel


FROM --platform=$BUILDPLATFORM build-torch AS build-torch3d
ARG FORCE_CUDA=1
ARG TORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a"

RUN python3 -m pip install fvcore iopath==0.1.9 && \
    python3 -m pip wheel "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.7" -w /opt/pytorch3d/wheel

FROM --platform=$BUILDPLATFORM build-torch AS build-mamba

ARG FORCE_CUDA=1
ARG TORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a"
RUN python3 -m pip install -U setuptools && \
    python3 -mpip install \
        packaging triton chardet pytest termcolor submitit && \
    python3 -m pip wheel \
        'git+https://github.com/state-spaces/mamba.git@v2.2.2' \
        'git+https://github.com/Dao-AILab/causal-conv1d.git@v1.4.0' \
        -w /opt/mamba/wheel --no-deps && \
    python3 -m pip install /opt/mamba/wheel/*.whl

RUN mkdir /opt/vmamba && cd /opt/vmamba && \
    git clone -b "#20240525" \
        https://github.com/MzeroMiko/VMamba.git ./ && \
    cd kernels/selective_scan && \
    python3 -m pip install wheel && \
    python3 setup.py bdist_wheel --dist-dir /opt/mamba/wheel

FROM --platform=$BUILDPLATFORM build-torch AS build-openmm

ARG FORCE_CUDA=1
ARG TORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a"

RUN python3 -m pip wheel \
        "git+https://github.com/open-mmlab/mmengine.git@v0.10.5" \
        "git+https://github.com/open-mmlab/mmcv.git@v2.1.0" \
        mmsegmentation==1.2.2 \
        mmpretrain["multimodal"]==1.2.0 \
        --no-deps \
        -w /opt/openmm/wheel


FROM --platform=$BUILDPLATFORM build-torch AS build-pycma
ARG FORCE_CUDA=1
ARG TORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a"

RUN python3 -m pip wheel \
        "git+https://github.com/CMA-ES/pycma.git@r4.0.0" \
        -w /opt/pycma/wheel

FROM --platform=$BUILDPLATFORM build-torch AS build-pcu
ARG FORCE_CUDA=1
ARG TORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a"
RUN python3 -m pip wheel \
        "git+https://github.com/fwilliams/point-cloud-utils.git@v0.35.0" \
        -w /opt/pcu/wheel

FROM --platform=$BUILDPLATFORM build-torch AS build-open3d

ARG FORCE_CUDA=1
ARG TORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a"
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    xorg-dev libxcb-shm0 \
    clang libc++-dev libc++abi-dev libc++abi-dev libsdl2-dev libxi-dev \
    libtbb-dev \
    libosmesa6-dev \
    libudev-dev autoconf libtool \
    libglu1-mesa-dev libglfw3-dev libgl1-mesa-dev && \
    rm -rf /var/lib/apt/lists/*
RUN mkdir /opt/open3d && cd /opt/open3d && \
    git clone -b v0.18.0 --single-branch https://github.com/isl-org/Open3D ./ && cd /opt/open3d && \
    mkdir build && cd build && \
    cmake \
#        -DBUILD_EXAMPLES=OFF \
#        -DBUILD_PYTHON_MODULE=ON \
#        -DBUILD_CUDA_MODULE=ON \
#        -DBUILD_WITH_CUDA_STATIC=ON \
#        -DBUILD_COMMON_CUDA_ARCHS=ON \
        ..

RUN cd /opt/open3d/build && \
    make -j$(nproc) && \
    make pip-package

FROM --platform=$BUILDPLATFORM build-torch AS build-install-python
ARG FORCE_CUDA=1
ARG TORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a"
ARG DEBIAN_FRONTEND=noninteractive
RUN python3 -mpip install \
        torch_geometric \
        pyg_lib \
        torch_scatter \
        torch_sparse \
        torch_cluster \
        torch_spline_conv \
        -f https://data.pyg.org/whl/torch-2.5.1+cu121.html

# Copy first to ensure all build steps are finished
COPY --from=build-openmm /opt/openmm/wheel /opt/openmm/wheel
COPY --from=build-dcnv4 /opt/dcnv4/wheel /opt/dcnv4/wheel
COPY --from=build-torch3d /opt/pytorch3d/wheel /opt/pytorch3d/wheel
COPY --from=build-mamba /opt/mamba/wheel /opt/mamba/wheel
COPY --from=build-pycma /opt/pycma/wheel /opt/pycma/wheel
COPY --from=build-pcu /opt/pcu/wheel  /opt/pcu/wheel
COPY --from=build-open3d /opt/open3d/build/lib /opt/open3d/lib

RUN python3 -m pip install \
        pygifsicle optuna trimesh mesh2sdf probreg meshio[all] && \
    python3 -m pip install \
        git+https://github.com/MIC-DKFZ/nnUNet.git@v2.5.1 && \
    python3 -m pip install torchio && \
    python3 -m pip install /opt/pcu/wheel/*.whl && \
    python3 -m pip install fvcore \
        /opt/pytorch3d/wheel/*.whl && \
    python3 -m pip install /opt/openmm/wheel/*.whl && \
    python3 -m pip install /opt/dcnv4/wheel/*.whl && \
    python3 -m pip install \
        packaging triton chardet pytest termcolor submitit \
        /opt/mamba/wheel/*.whl && \
    python3 -m pip install /opt/pycma/wheel/*.whl && \
    python3 -m pip install \
        /opt/open3d/lib/python_package/pip_package/*.whl && \
    rm -r /opt/openmm && \
    rm -r /opt/dcnv4 && \
    rm -r /opt/pytorch3d && \
    rm -r /opt/mamba && \
    rm -r /opt/pycma && \
    rm -r /opt/pcu && \
    rm -r /opt/open3d

RUN python3 -m pip install numba>=0.61.0

FROM --platform=$BUILDPLATFORM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS release
LABEL authors="gu"
CMD ["bin/bash"]
ARG FORCE_CUDA=1
ARG TORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a"
ARG DEBIAN_FRONTEND=noninteractive
RUN ln -sf /usr/share/zoneinfo/Asia/Tokyo /etc/localtime

# GCC is required by triton
# Should not use --no-install-recommentds for GCC installation because it provides headfile needed by triton
# basic, OpenCV runtime, Open3D runtime, VTK runtime, pygifsicle, latex
RUN apt-get update && \
    apt-get install -y --no-install-recommends openssl && \
    apt-get install -y gcc && \
    apt-get install -y --no-install-recommends \
        libglib2.0-0 ffmpeg libsm6 libxext6 && \
    apt-get install -y --no-install-recommends \
        libegl1 libgl1 libgomp1 libunwind-15 mesa-utils libgl1-mesa-glx \
        xvfb x11-utils && \
    apt-get install -y --no-install-recommends \
        libxrender1 && \
    apt-get install -y --no-install-recommends \
        gifsicle && \
    apt-get install -y --no-install-recommends \
        dvipng texlive-latex-extra texlive-fonts-recommended cm-super && \
    rm -rf /var/lib/apt/lists/*

ENV PATH /opt/conda/bin:$PATH
COPY --from=build-install-python /opt/conda /opt/conda
RUN echo "/usr/lib/x86_64-linux-gnu/" >> /etc/ld.so.conf.d/gcc.conf && \
    ldconfig -p && \
    ln -s /opt/conda/etc/profile.d/conda.sh /etc/profile.d/conda.sh && \
    echo ". /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc && \
    echo "conda activate base" >> ~/.bashrc && \
    python3 --version && \
    python3 -c "import numba; print('numba', numba.__version__);" && \
    python3 -c "import open3d; print('open3d', open3d.__version__);" && \
    python3 -c "import torch; print('torch', torch.__version__);" && \
    python3 -c "import torchvision; print('torchvision', torchvision.__version__);" && \
    python3 -c "import torch_geometric; print('torch_geometric', torch_geometric.__version__);" && \
    python3 -c "import numpy; print('numpy', numpy.__version__);" && \
    python3 -c "import torchio; print('torchio', torchio.__version__);" && \
    python3 -c "import lightning; print('lightning', lightning.__version__);" && \
    python3 -c "import accelerate; print('accelerate', accelerate.__version__);" && \
    python3 -c "import transformers; print('transformers', transformers.__version__);" && \
    python3 -c "import diffusers; print('diffusers', diffusers.__version__);" && \
    python3 -c "import xformers; print('xformers', xformers.__version__);" && \
    python3 -c "import cv2; print('cv2', cv2.__version__);"

COPY --from=build-bcpd /opt/bcpd /opt/bcpd
ENV PATH="/opt/bcpd/bcpd-master:${PATH}"


ENV CUDA_HOME="/usr/local/cuda"