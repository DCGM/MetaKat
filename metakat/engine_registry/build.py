"""Build an engine bundle from the registry.

The bundle of `<name> <version>` is the directory `<name>.<version>/` with
the definition (`engine_config.json` and `engine_config.yaml` for a pipeline
engine, `config.json` for the shared OCR). Its model files come in one of two
ways:

- From Hugging Face (the default): the definition names each model file by an
  `hf://<repo>@<commit>/<path>` reference (see metakat.hf_reference), pinned
  to the commit the model's tag points at, and the bundle holds no models.
  Workers download the files into their Hugging Face cache, and DocAPI stores
  only the definition: such an engine is published without files. Each file
  is checked against its sha256 on the Hub; only small files that are not in
  Git LFS are downloaded for that.
- In the bundle (`bundle_models`): the bundle also holds `models/<repo>/...`,
  each model's files downloaded and checked, at the paths the definition names.
  DocAPI stores the bundle as the engine's ZIP. Workers that cannot resolve
  `hf://` references (MetaKat 1.2.0 and older) need such an engine.

Beside it go `<name>.<version>.engine.json` (the descriptor DocAPI registers),
`<name>.<version>.build.json` (where every file came from) and, with
`make_zip`, `<name>.<version>.zip` (the bundle's contents, as workers download
them).

Only a locked version is built, and only when it still resolves to its lock:
what is built is what was released. The lock records the definition with
bundle paths; the Hugging Face definition is made from it at build time.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import replace
from typing import Any, Dict, Optional

import yaml

from metakat.engine_registry.registry import REGISTRY_DIR, Model, Registry, Resolved
from metakat.hf_reference import HF_PREFIX

logger = logging.getLogger(__name__)


class BuildError(RuntimeError):
    pass


def lock(registry: Registry, name: str, version: str) -> Path:
    """Write the lock of `name version`: what it resolves to now. A version locked
    once keeps its lock; resolving it differently later is an error, not a relock."""
    resolved = registry.resolve(name, version)
    path = registry.lock_path(name, version)
    existing = registry.read_lock(name, version)
    if existing is not None:
        if existing != resolved.lock():
            raise BuildError(f"{name} {version} no longer resolves to its lock {path}: a released version "
                             "must not change; register a new version instead")
        return path
    path.write_text(json.dumps(resolved.lock(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def checked(registry: Registry, name: str, version: str) -> Resolved:
    """`name version` resolved, when it is locked and still resolves to its lock."""
    resolved = registry.resolve(name, version)
    existing = registry.read_lock(name, version)
    if existing is None:
        raise BuildError(f"{name} {version} is not locked; lock it first")
    if existing != resolved.lock():
        raise BuildError(f"{name} {version} no longer resolves to its lock {registry.lock_path(name, version)}")
    return resolved


def build(name: str, version: str, output_dir: Path, *, registry: Optional[Registry] = None,
          cache_dir: Optional[Path] = None, make_zip: bool = False, link: bool = False,
          bundle_models: bool = False) -> Path:
    """Build the bundle of `name version` in `output_dir`; return its directory.

    Without `bundle_models` the definition names its model files on Hugging Face
    and the bundle holds no models; `link` then has nothing to do.
    """
    from huggingface_hub import HfApi, hf_hub_download

    registry = registry or Registry()
    resolved = checked(registry, name, version)
    output_dir = Path(output_dir)
    bundle = output_dir / f"{name}.{version}"
    if bundle.exists():
        raise BuildError(f"{bundle} already exists")
    staging = output_dir / f".{name}.{version}.partial"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    api = HfApi()
    provenance: Dict[str, dict] = {}
    commits: Dict[str, str] = {}
    for model in resolved.models:
        commit = api.model_info(model.repo, revision=model.revision).sha
        commits[model.id] = commit
        files = {}
        on_hub = {} if bundle_models else _lfs_sha256(api, model, commit)
        for model_file in model.files:
            if model_file.source in on_hub:
                digest = on_hub[model_file.source]
            else:
                source = Path(hf_hub_download(model.repo, model_file.source, revision=commit, cache_dir=cache_dir))
                digest = _sha256(source)
            if digest != model_file.sha256:
                raise BuildError(f"{model.id} {model_file.source}: sha256 {digest}, registry says {model_file.sha256}")
            if bundle_models:
                target = staging / model.directory / model_file.path
                target.parent.mkdir(parents=True, exist_ok=True)
                _place(source, target, link)
            files[f"{model.directory}/{model_file.path}"] = {"from": model_file.source, "sha256": digest}
        provenance[model.id] = {"repo": model.repo, "revision": model.revision, "commit": commit, "files": files}
        logger.info("%s: %d file(s) %s %s@%s (%s)", name, len(files),
                    "from" if bundle_models else "checked on", model.repo, model.revision, commit[:8])
    if not bundle_models:
        resolved = hf_resolved(resolved, commits)

    for config_file in resolved.config_files:
        if config_file.endswith(".yaml"):
            text = yaml.safe_dump(resolved.definition, sort_keys=False, allow_unicode=True)
        else:
            text = json.dumps(resolved.definition, indent=2, ensure_ascii=False) + "\n"
        (staging / config_file).write_text(text, encoding="utf-8")
    staging.rename(bundle)

    (output_dir / f"{name}.{version}.engine.json").write_text(
        json.dumps(resolved.descriptor(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lock_text = registry.lock_path(name, version).read_bytes()
    (output_dir / f"{name}.{version}.build.json").write_text(json.dumps({
        "name": name,
        "version": version,
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "metakat_commit": _metakat_commit(),
        "lock_sha256": hashlib.sha256(lock_text).hexdigest(),
        "models_in_bundle": bundle_models,
        "models": provenance,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if make_zip:
        zip_bundle(bundle, output_dir / f"{name}.{version}.zip")
    return bundle


def hf_resolved(resolved: Resolved, commits: Optional[Dict[str, str]] = None) -> Resolved:
    """`resolved` with each model path of its definition an `hf://` reference at the
    model's commit (looked up on the Hub unless `commits` gives it, by model id)."""
    if commits is None:
        from huggingface_hub import HfApi

        api = HfApi()
        commits = {model.id: api.model_info(model.repo, revision=model.revision).sha for model in resolved.models}
    return replace(resolved, definition=_hf_paths(resolved.definition, resolved.models, commits))


def _hf_paths(value: Any, models: tuple, commits: Dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {key: _hf_paths(item, models, commits) for key, item in value.items()}
    if isinstance(value, list):
        return [_hf_paths(item, models, commits) for item in value]
    if isinstance(value, str):
        for model in models:
            if value == model.directory or value.startswith(f"{model.directory}/"):
                return _hf_reference(model, commits[model.id], value[len(model.directory):].strip("/"))
    return value


def _hf_reference(model: Model, commit: str, path: str) -> str:
    """The `hf://` reference of `path` (a file or folder in the model's bundle directory, "" for all of it)."""
    reference = f"{HF_PREFIX}{model.repo}@{commit}"
    exact = [f for f in model.files if f.path == path]
    if exact:
        return f"{reference}/{exact[0].source}"
    inside = [f for f in model.files if not path or f.path.startswith(f"{path}/")]
    renamed = [f.path for f in inside if f.source != f.path]
    if renamed:
        raise BuildError(f"{model.id}: {path or 'the model'} holds files renamed in the bundle "
                         f"({', '.join(renamed)}), which a Hugging Face reference cannot give; "
                         "build it with the models in the bundle")
    return f"{reference}/{path}" if path else reference


def _lfs_sha256(api: Any, model: Model, commit: str) -> Dict[str, str]:
    """The sha256 of each of the model's files that Git LFS holds, by its path in the repo,
    as the Hub reports it: those are the large files, checked without downloading them."""
    infos = api.get_paths_info(model.repo, [f.source for f in model.files], revision=commit)
    return {info.path: info.lfs.sha256 for info in infos if getattr(info, "lfs", None) is not None}


def _place(source: Path, target: Path, link: bool) -> None:
    # hf_hub_download returns a symlink into the cache's blobs: copy the file
    # it points at, or hard-link it when asked and on the same file system.
    source = source.resolve()
    if link:
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copyfile(source, target)


def zip_bundle(bundle: Path, archive: Path) -> None:
    # Stored, not compressed: the models are compressed already, and workers
    # unpack it once per engine version.
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as target:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                target.write(path, path.relative_to(bundle).as_posix())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _metakat_commit() -> Optional[str]:
    """The commit the registry was read at, `-dirty` when the checkout has changes."""
    root = REGISTRY_DIR.parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, check=True,
                               capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{commit}-dirty" if dirty else commit
