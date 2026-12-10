# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm AS runtime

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

# The release version, MAJOR.MINOR.PATCH of the release tag (check_version.py);
# any other build is `local`. MetaKat records it in its outputs (metakat/version.py).
ARG VERSION=local
ARG COMMIT_SHA=unknown
ARG DOCAPI_COMMIT=unknown
ARG BUILD_DATE
LABEL org.opencontainers.image.title="MetaKat worker" \
      org.opencontainers.image.source="https://github.com/DCGM/MetaKat" \
      org.opencontainers.image.version=$VERSION \
      org.opencontainers.image.revision=$COMMIT_SHA \
      org.opencontainers.image.created=$BUILD_DATE
ENV APP_VERSION=$VERSION APP_GIT_COMMIT=$COMMIT_SHA DOCAPI_GIT_COMMIT=$DOCAPI_COMMIT \
    YOLO_AUTOINSTALL=false
WORKDIR /src
COPY pyproject.toml ./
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

# vLLM, for engines with a local VLM, in an environment of its own: each vLLM
# release pins its own torch and CUDA wheels, which differ from MetaKat's. MetaKat
# never imports it; it starts VLLM_EXECUTABLE as a separate server process
# (metakat/common/vlm/local_server.py). Nothing of MetaKat is in this stage, so a
# MetaKat change never rebuilds it. The same base image as runtime, so the
# environment's Python is where it was built.
FROM python:3.12-slim-bookworm AS vllm-env
ENV PIP_NO_CACHE_DIR=1
COPY metakat/worker/docapi/docker/requirements-vllm.lock /tmp/requirements-vllm.lock
RUN python -m venv /opt/vllm \
    && /opt/vllm/bin/python -m pip install -r /tmp/requirements-vllm.lock \
    && /opt/vllm/bin/python -m pip check \
    && rm /tmp/requirements-vllm.lock

# The worker with vLLM: the production image plus /opt/vllm, so its layers below
# this one are the production image's.
FROM runtime AS worker-vllm
COPY --from=vllm-env /opt/vllm /opt/vllm
ENV VLLM_EXECUTABLE=/opt/vllm/bin/vllm
# flashinfer's top-k/top-p sampler compiles a CUDA kernel on first use, with nvcc
# from a CUDA toolkit this image does not have; vLLM then fails while starting.
# vLLM's PyTorch sampler needs no compiler.
ENV VLLM_USE_FLASHINFER_SAMPLER=0
LABEL org.opencontainers.image.title="MetaKat worker with vLLM"

# The default build target is always the production image.
FROM runtime AS worker
