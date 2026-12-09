"""Build an engine bundle from the registry: download its models, check them, lay them out.

The bundle of `<name> <version>` is the directory `<name>.<version>/` with
the resolved definition (`engine_config.json` and `engine_config.yaml` for a
pipeline engine, `config.json` for the shared OCR) and `models/<repo>/...`,
each model's files at the paths the definition names.
Beside it go `<name>.<version>.engine.json` (the descriptor DocAPI registers),
`<name>.<version>.build.json` (where every file came from) and, with
`make_zip`, `<name>.<version>.zip` (the bundle's contents, as workers download
them).

Only a locked version is built, and only when it still resolves to its lock:
what is built is what was released. Every file is checked against its sha256.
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
from typing import Dict, Optional

import yaml

from metakat.engine_registry.registry import REGISTRY_DIR, Registry, Resolved

logger = logging.getLogger(__name__)


class BuildError(RuntimeError):
    pass


# What a version's files are: a released version keeps them, whatever else changes.
FILE_FIELDS = ("name", "version", "kind", "models")


def lock(registry: Registry, name: str, version: str, *, update_config: bool = False) -> Path:
    """Write the lock of `name version`: what it resolves to now. A version locked
    once keeps its files: resolving it to other files is an error, never a relock.
    Its config (description and definition) is relocked only with `update_config`,
    which `update` does: the config is what DocAPI holds and can be changed there
    without new files."""
    resolved = registry.resolve(name, version)
    path = registry.lock_path(name, version)
    existing = registry.read_lock(name, version)
    if existing is not None:
        new = resolved.lock()
        if existing == new:
            return path
        if any(existing.get(field) != new.get(field) for field in FILE_FIELDS):
            raise BuildError(f"{name} {version} no longer resolves to the files of its lock {path}: a released "
                             "version must not change its files; register a new version instead")
        if not update_config:
            raise BuildError(f"{name} {version} must not change: its config differs from its lock {path}; "
                             "`update` relocks a config change and applies it in DocAPI")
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
          cache_dir: Optional[Path] = None, make_zip: bool = False, link: bool = False) -> Path:
    """Build the bundle of `name version` in `output_dir`; return its directory."""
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
    for model in resolved.models:
        commit = api.model_info(model.repo, revision=model.revision).sha
        files = {}
        for model_file in model.files:
            source = hf_hub_download(model.repo, model_file.source, revision=commit, cache_dir=cache_dir)
            digest = _sha256(Path(source))
            if digest != model_file.sha256:
                raise BuildError(f"{model.id} {model_file.source}: sha256 {digest}, registry says {model_file.sha256}")
            target = staging / model.directory / model_file.path
            target.parent.mkdir(parents=True, exist_ok=True)
            _place(Path(source), target, link)
            files[f"{model.directory}/{model_file.path}"] = {"from": model_file.source, "sha256": digest}
        provenance[model.id] = {"repo": model.repo, "revision": model.revision, "commit": commit, "files": files}
        logger.info("%s: %d file(s) from %s@%s (%s)", name, len(files), model.repo, model.revision, commit[:8])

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
        "models": provenance,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if make_zip:
        zip_bundle(bundle, output_dir / f"{name}.{version}.zip")
    return bundle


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
