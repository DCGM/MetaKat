# syntax=docker/dockerfile:1
# The stages, from the bottom: what changes least is lowest, so a release that
# changes only MetaKat rebuilds only its code and version layers.
#   base       system packages and MetaKat's locked wheels
#   vllm-env   vLLM in an environment of its own (built apart, copied in)
#   base-vllm  base plus /opt/vllm
#   runtime    MetaKat and the release version on APP_BASE: base or base-vllm
#   test       runtime plus the tests;  worker  the image (the default target)
# The production image:  --target worker
# The vLLM image:        --target worker --build-arg APP_BASE=base-vllm

# By digest: a republished tag (Debian and Python patch updates) would rebuild
# every layer and change the OS of the next release unseen. Bump it on purpose.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ARG APP_BASE=base

FROM ${PYTHON_IMAGE} AS base
LABEL org.opencontainers.image.title="MetaKat worker"

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    BASE_DIR=/data HF_HOME=/data/huggingface HOME=/data

# OpenCV's shared libraries; Python wheels supply the locked CUDA runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY metakat/worker/docapi/docker/requirements.lock /tmp/requirements.lock
RUN python -m pip install -r /tmp/requirements.lock

# ModernBERT's TorchInductor/Triton GPU path compiles kernels at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# vLLM, for engines with a local VLM, in an environment of its own: each vLLM
# release pins its own torch and CUDA wheels, which differ from MetaKat's. MetaKat
# never imports it; it starts VLLM_EXECUTABLE as a separate server process
# (metakat/common/vlm/local_server.py). Nothing of MetaKat is in this stage, so a
# MetaKat change never rebuilds it. The same base image as base, so the
# environment's Python is where it was built.
FROM ${PYTHON_IMAGE} AS vllm-env
ENV PIP_NO_CACHE_DIR=1
COPY metakat/worker/docapi/docker/requirements-vllm.lock /tmp/requirements-vllm.lock
RUN python -m venv /opt/vllm \
    && /opt/vllm/bin/python -m pip install -r /tmp/requirements-vllm.lock \
    && /opt/vllm/bin/python -m pip check \
    && rm /tmp/requirements-vllm.lock

# base with vLLM: below MetaKat's code, so a release that changes only MetaKat
# reuses this layer instead of copying the environment again. --link makes the
# layer independent of base: when base changes (MetaKat's lock), the same layer
# is put on the new base, not copied and compressed again, and a registry or
# machine that has it does not upload or download it again.
FROM base AS base-vllm
LABEL org.opencontainers.image.title="MetaKat worker with vLLM"
COPY --link --from=vllm-env /opt/vllm /opt/vllm
ENV VLLM_EXECUTABLE=/opt/vllm/bin/vllm
# flashinfer's top-k/top-p sampler compiles a CUDA kernel on first use, with nvcc
# from a CUDA toolkit this image does not have; vLLM then fails while starting.
# vLLM's PyTorch sampler needs no compiler.
ENV VLLM_USE_FLASHINFER_SAMPLER=0

# MetaKat and the release on base or base-vllm (APP_BASE).
FROM ${APP_BASE} AS runtime

# The release version, MAJOR.MINOR.PATCH of the release tag (check_version.py);
# any other build is `local`. MetaKat records it in its outputs (metakat/version.py).
ARG VERSION=local
ARG COMMIT_SHA=unknown
ARG DOCAPI_COMMIT=unknown
ARG BUILD_DATE
# MetaKat is MIT; Ultralytics and PyMuPDF in the image are AGPL-3.0 (README.md, License).
LABEL org.opencontainers.image.source="https://github.com/DCGM/MetaKat" \
      org.opencontainers.image.licenses="MIT AND AGPL-3.0-or-later" \
      org.opencontainers.image.version=$VERSION \
      org.opencontainers.image.revision=$COMMIT_SHA \
      org.opencontainers.image.created=$BUILD_DATE
ENV APP_VERSION=$VERSION APP_GIT_COMMIT=$COMMIT_SHA DOCAPI_GIT_COMMIT=$DOCAPI_COMMIT \
    YOLO_AUTOINSTALL=false
# The worker may run as any UID (WORKER_UID), which then has no account in the
# image. getpass.getuser() reads USER before it looks the account up, so code that
# asks for the user name does not fail: TorchInductor names its cache by it, and
# vLLM, which compiles the model with it, exited while starting without it.
ENV USER=worker
WORKDIR /src
COPY pyproject.toml LICENSE ./
COPY metakat ./metakat
COPY libs/DocAPI ./libs/DocAPI
COPY libs/text-geometry-aligner ./libs/text-geometry-aligner
RUN python -m pip install --no-deps --no-build-isolation ./libs/DocAPI ./libs/text-geometry-aligner . \
    && python -m pip check \
    && python -m pip install --dry-run --no-index 'metakat[worker]' \
    && rm -rf /src
COPY metakat/worker/docapi/docker/entrypoint.py /usr/local/bin/metakat-worker-entrypoint.py
RUN useradd --uid 10001 --create-home --home-dir /data worker
USER 10001:10001
WORKDIR /data
# DocAPI's worker handles KeyboardInterrupt, including cleanup of monitors.
STOPSIGNAL SIGINT
ENTRYPOINT ["python", "/usr/local/bin/metakat-worker-entrypoint.py"]
CMD ["python", "-m", "metakat.worker.docapi.metakat_worker"]

FROM runtime AS test
USER root
RUN python -m pip install pytest==9.0.2 pytest-cov==7.0.0 lxml==4.9.4
COPY metakat /tests/metakat
# The engine registry's tests check the registry itself.
COPY engines /tests/engines
COPY conftest.py pyproject.toml /tests/
RUN chown -R 10001:10001 /tests
USER 10001:10001
WORKDIR /tests
CMD ["python", "-I", "-m", "pytest", "-q", "metakat"]

# The default build target is always the production image.
FROM runtime AS worker
