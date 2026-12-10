# MetaKat worker image

This directory packages the DocAPI queue worker. Build from the repository root
(the build context includes the package and submodules), after initializing submodules:

```bash
git submodule update --init --recursive
docker build --target worker -f metakat/worker/docapi/docker/Dockerfile -t metakat-worker:local \
  --build-arg COMMIT_SHA="$(git rev-parse HEAD)" \
  --build-arg DOCAPI_COMMIT="$(git rev-parse HEAD:libs/DocAPI)" .
docker run --rm metakat-worker:local --version
```

A local build reports the version `local`: only the release workflow passes
`--build-arg VERSION` (see the version policy below).

`worker` is the production target; `test` adds the suite and test tools. CI runs
the latter without external networking and publishes only the former on release
tags. Both install the same locked runtime and the checked-out submodules.

The stages are ordered so that what changes least is lowest: `base` (system
packages and the locked wheels, about 9 GB), then MetaKat and the release
version. A release that changes only MetaKat rebuilds only those top layers: the
release workflow keeps every stage's layers in a build cache in GHCR
(`metakat-worker:buildcache` and `:buildcache-vllm`) and reuses them while their
inputs are unchanged. The base image is pinned by digest (`PYTHON_IMAGE`), so a
republished `python:3.12-slim-bookworm` changes nothing until the pin is bumped,
which rebuilds every layer once.

```bash
docker build --target test -f metakat/worker/docapi/docker/Dockerfile -t metakat-worker:test .
docker run --rm --network none metakat-worker:test
```

Copy `compose.worker.yml` and `.env.example` to a deployment directory,
rename the environment file to `.env` and fill the uncommented required
settings: image, API URL, host data directory and worker key path. Optional settings
are documented with their defaults; uncomment and edit whichever you need.
Compose loads this file into the worker, including polling, cleanup, processing,
logging, mail, status reports and custom error messages. No YAML edits are needed.
Keep it beside the Compose file: Compose reads `.env` there by itself, so no
`--env-file` is needed. To use another name, also set `WORKER_ENV_FILE` to its
path, because `--env-file` alone changes only Compose's substitution input.
Store credentials in separate mode-600 files readable by `WORKER_UID`; use
absolute host paths for `WORKER_DATA_DIR` and `WORKER_KEY_PATH`. For OpenRouter,
put its key in `WORKER_DATA_DIR/secrets/openrouter.key` and uncomment
`OPENROUTER_API_KEY_FILE=/data/secrets/openrouter.key`. It is optional; engines
without OpenRouter need no inference key. Other worker paths are container paths;
keep persistent files under `/data`. Inline provider keys and SMTP passwords can
also be set in `.env`; protect that file with mode 600 and use single quotes
for literal values containing `$` or `#`. The selected UID/GID must own the data directory. The default
image account is `10001:10001`. Do not share writable caches between workers.

Engines that name their models on Hugging Face (`hf://` references, the engine
registry's default) download them into the image's Hugging Face cache,
`HF_HOME=/data/huggingface`, so they stay in `WORKER_DATA_DIR` across restarts
and upgrades.

- **Download once:** a model is downloaded on the first job that needs it,
  once per worker, and engines that use the same model share it.
- **Private repos:** they need `HF_TOKEN` in `.env`. The engine
  registry's models are public.

```bash
docker compose -f compose.worker.yml config --quiet
docker compose -f compose.worker.yml up -d
```

Deployment, GPU setup and updates:
[Deploying the worker](https://github.com/DCGM/MetaKat/wiki/Deploying-the-worker).
Version policy, lock updates and publishing: [Releasing](#releasing) below.

Dependency requirements in `pyproject.toml` and the submodules describe allowed
versions; they do not certify a working environment. `requirements.in` supplies
the roots for resolution. The committed `requirements.lock` is the manually
reviewed, tested selection of the newest working releases for Python 3.12 on
Linux x86-64, including transitive dependencies. Builds and CI install this exact
selection and never refresh it automatically.

The 2026-12-04 lock uses PyTorch 2.13.0+cu129 / CUDA 12.9, Transformers 5.0.0,
NumPy 2.5.5, OpenCV 5.1.0.95 and PyMuPDF 2.2. Transformers is bounded to
`>=4.49.0,<5.1`: 4.49.0 adds `Dinov2WithRegistersConfig`, 5.1 removes the ModernBERT attention-mask method used by our
padding fix, and 5.18 also changes DINO attention checkpoint keys. The worker
deliberately stays on the official CUDA 12.9 wheel channel; 2.13.0 is its newest
available PyTorch release for this target. The two `--find-links`
entries in the lock let pip fetch those exact CUDA wheels while other packages
come from PyPI. The aligner submodule still requires OR-Tools 9.14. Supporting versions outside these bounds
requires code changes and model validation, rather than only regenerating the lock.

Validation of this selection: 1,323 tests passed in the clean installed image
without networking, worker startup/shutdown and CUDA/BF16 checks passed, and
non-VLM monograph (36 pages) and periodical (4 pages) jobs completed through
local DocAPI in the Compose container on an RTX 3090. Their JSON, MODS and PDF
outputs were checked, using the installed package without mounting repository
source. The image includes the compiler toolchain used by ModernBERT's runtime
TorchInductor/Triton compilation; CI exercises an offline compiled operation. The job checks used encoder batches of one and a limited GPU memory budget.

For an intentional refresh, resolve to a temporary candidate file with `uv pip
compile --upgrade --torch-backend cu129 --emit-find-links`, review its diff, then
test that exact selection in a clean image and representative jobs. Adopt it only after validation; retain or bound
older versions when newer ones fail, and release it as described in
[Releasing](#releasing). The candidate is resolved from the
repository root with:

```bash
uv pip compile metakat/worker/docapi/docker/requirements.in --upgrade --python-version 3.12 \
  --python-platform x86_64-manylinux_2_28 --torch-backend cu129 --emit-find-links \
  --no-emit-package metakat --no-emit-package doc-api --no-emit-package text-geometry-aligner \
  --output-file /tmp/metakat-worker-candidate.lock --no-header --no-annotate
```

To check edited package requirements while keeping the tested versions, omit
`--upgrade` and pass the existing lock as `--constraint`.

The release tag is the version. Release tags are `vMAJOR.MINOR.PATCH`
(`check_version.py`); the release workflow builds the image with `VERSION`
`MAJOR.MINOR.PATCH`, which the image carries as `APP_VERSION`. MetaKat records it
in its outputs, the MetaKat JSON's `application` and the MODS provenance of the
values the run produced, and prints it with `--version` and in the job summary
(`metakat/version.py`). Anything else, a local build or a run from a checkout,
reports `local`. Outputs carry the version only, never a commit: a release
version is exactly one tagged commit. The workflow checks the outputs of the
image it built (`check_outputs.py`) before publishing it. Only a release tag builds the image in CI. `pyproject.toml`'s
version is a placeholder pip needs; nothing reads it. A published full tag is
never reused; patches include dependency/image rebuilds. During 0.x, breaking changes require a minor bump and migration notes;
from 1.0 they require a major bump. Worker, engine and DocAPI versions are
independent. GHCR gets full versions and floating major/minor/latest aliases;
production should pin a release digest. A release must be on main and pass CI.

## License

MetaKat's code is under the MIT License; both images also contain Ultralytics and
PyMuPDF, which are under AGPL-3.0, so the images as a whole are distributed under
AGPL-3.0 (label `org.opencontainers.image.licenses`). See [License](../../../../README.md#license).

## Releasing

A release is a tag on main; the workflow then builds, checks and publishes both
images. Everything it checks is checked locally first, so a release build only
repeats what already passed:

1. **Test image.** Build the test target and run the whole suite in it, without
   networking, exactly as the workflow does. Tests run on the host cannot replace
   this: only the image shows what the build context and `.dockerignore` leave out.

   ```bash
   docker build --target test -f metakat/worker/docapi/docker/Dockerfile -t metakat-worker:test .
   docker run --rm --network none metakat-worker:test
   ```

2. **Every engine on a GPU.** Build the vLLM image (`--target worker --build-arg
   APP_BASE=base-vllm`, see [Two images](#two-images)) and run a small job through
   every engine on a local DocAPI, with the worker in Compose as a UID that has no
   account in the image (such as the host user's). Check in the worker's log that
   each local VLM started and answered; a batch whose pages never reach a VLM does
   not test it. A page can be sent to one by marking its type `titlePage` in the
   batch's `metakat.json` (annotated values, see the wiki's Preparing input).
3. **Version.** Choose `vMAJOR.MINOR.PATCH` by the policy above. A change that
   existing deployments must follow, such as in `compose.worker.yml` or
   `.env.example`, needs at least a minor bump and a migration note.
4. **Tag.** Push the commits to main, then an annotated tag on that commit, and
   follow the workflow run to the end.
5. **A failed build.** If the workflow fails before publishing, nothing is
   released under the tag: fix the cause on main and move the tag to the fixed
   commit. Once its images are published, a tag never moves; fix it in the next
   version.
6. **Check the images** on GHCR, both tags and the floating aliases:
   `docker buildx imagetools inspect ghcr.io/dcgm/metakat-worker:vX.Y.Z-vllm`.
7. **Release notes.** Write the GitHub release by hand: what changed for users and
   deployments, migration steps, how the release was validated, and the image tags.
   Update the wiki where deployment or usage changed.

## Two images

Every release publishes two images from one workflow:

- `ghcr.io/dcgm/metakat-worker:vX.Y.Z`, the worker. It runs every engine whose
  VLM is behind an API (OpenRouter, OpenAI) and every engine without a VLM.
- `ghcr.io/dcgm/metakat-worker:vX.Y.Z-vllm`, the same image plus vLLM, which
  also runs engines with a local VLM (`article.vlm`, `chapter.vlm`). Its tags
  follow the worker's: `vX.Y-vllm`, `vX-vllm`, `latest-vllm`.

The vLLM image is the worker image with one more layer, right above `base`:
vLLM in an environment of its own, `/opt/vllm`, and
`VLLM_EXECUTABLE=/opt/vllm/bin/vllm`. MetaKat never
imports vLLM; it starts `VLLM_EXECUTABLE serve` as a separate process on
127.0.0.1 while a local-VLM stage runs (`metakat/common/vlm/local_server.py`).
The environments are separate because each vLLM release pins its own PyTorch
and CUDA wheels, which differ from MetaKat's: `requirements-vllm.lock` holds
vLLM 0.24.0 with PyTorch 2.11.0 / CUDA 13.0, beside MetaKat's PyTorch 2.13.0 /
CUDA 12.9. Its stage, `vllm-env`, contains nothing of MetaKat, so a MetaKat
change never rebuilds it. The two images share `base`, in GHCR and on a machine
that pulls both; the vLLM layer adds about 9 GB (4 GB to download), and lies below MetaKat's code,
so a new release reuses it unless vLLM's lock changed. The
host driver must support CUDA 13.0 for it. CI has no GPU: vLLM's command line needs
one even for `--version`, so CI checks that vLLM is installed with a CUDA 13.0
PyTorch, while serving a model is validated on a GPU before a release. Optional FlashAttention is in neither image.

Build it locally on `base-vllm` instead of `base`:

```bash
docker build --target worker --build-arg APP_BASE=base-vllm \
  -f metakat/worker/docapi/docker/Dockerfile -t metakat-worker:local-vllm .
```

The `VLLM_*` settings in `.env.example` tune it.

The image sets `VLLM_USE_FLASHINFER_SAMPLER=0`: flashinfer's top-k/top-p sampler
compiles a CUDA kernel when vLLM starts, with `nvcc` from a CUDA toolkit the
image does not have. vLLM's PyTorch sampler needs none; for MetaKat's requests,
one at a time at temperature 0, it makes no measurable difference.

vLLM's output goes to the worker's log and to the job's `worker.log`, as its
own logger `metakat.common.vlm.local_server.vllm`. vLLM listens on
`VLLM_PORT` (18100) of 127.0.0.1; with the host network, two workers on one
machine need two ports. Before starting vLLM, the worker waits up to
`VLLM_GPU_WAIT_TIMEOUT` (600 s) until the GPU has vLLM's share free. While
starting, vLLM sizes its cache from how much GPU memory became used as it
loaded the model, so another process that takes or releases memory meanwhile
spoils the start; the worker then starts it again after a pause, up to three
times in all. On a GPU shared with a desktop or other work, keep
`VLLM_GPU_MEMORY_UTILIZATION` low: the share is of the whole GPU and is held for
as long as a VLM stage runs. MetaKat's 2B models need about 6 GB, so 0.3 of a
24 GB GPU is enough.
