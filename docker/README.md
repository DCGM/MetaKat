# MetaKat worker image

Build from the repository root after initializing submodules:

```bash
git submodule update --init --recursive
VERSION=$(python3 docker/check_version.py)
docker build --target worker -f docker/Dockerfile -t metakat-worker:local \
  --build-arg VERSION="$VERSION" --build-arg COMMIT_SHA="$(git rev-parse HEAD)" \
  --build-arg DOCAPI_COMMIT="$(git rev-parse HEAD:libs/DocAPI)" .
docker run --rm metakat-worker:local --version
```

`worker` is the production target; `test` adds the suite and test tools. CI runs
the latter without external networking and publishes only the former on release
tags. Both install the same locked runtime and the checked-out submodules.

```bash
docker build --target test -f docker/Dockerfile -t metakat-worker:test .
docker run --rm --network none metakat-worker:test
```

Copy `compose.worker.yml` and `worker.env.example` to a deployment directory,
rename the environment file to `worker.env` and edit the nonsecret settings.
Store credentials in separate mode-600 files readable by `WORKER_UID`; use
absolute paths. The selected UID/GID must own the data directory. The default
image account is `10001:10001`. Do not share writable caches between workers.

```bash
docker compose --env-file worker.env -f compose.worker.yml config --quiet
docker compose --env-file worker.env -f compose.worker.yml up -d
```

Full deployment instructions, GPU setup, migration and rollback:
[Deploying the worker](https://github.com/DCGM/MetaKat/wiki/Deploying-the-worker).
Version policy, lock updates and publishing:
[Worker releases](https://github.com/DCGM/MetaKat/wiki/Worker-releases).

`pyproject.toml` is the version authority. Release tags are `vMAJOR.MINOR.PATCH`
and must match it. Full tags are never reused; patches include dependency/image
rebuilds. During 0.x, breaking changes require a minor bump and migration notes;
from 1.0 they require a major bump. Worker, engine and DocAPI versions are
independent. GHCR gets full versions and floating major/minor/latest aliases;
production should pin a release digest. A release must be on main and pass CI.

The first planned image is `ghcr.io/dcgm/metakat-worker:v0.1.0`; it exists only
after the release tag workflow succeeds. This setup does not migrate a running
worker. The image supports API-backed VLM engines; local vLLM and optional
FlashAttention are not included.
