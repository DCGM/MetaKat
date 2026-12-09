"""The engine registry: which models, stage configs and engine versions exist.

The registry lives in `engines/` at the repository root:

- `models.yaml` - every model a bundle can contain, as a Hugging Face repo at
  a tag, with the files it brings and the sha256 of each.
- `stages/<stage>/<name>.yaml` - the config of one pipeline stage (its `core`
  and `bind`), as `engine_config.yaml` holds it, written once and shared by the
  engines that use it. A file the stage needs is a reference to a model,
  `model:<repo>@<tag>/<file or directory in it>` (or `model:<repo>@<tag>` for
  the whole model), never a path.
- `<engine>/<version>.yaml` - one engine version: its name, version,
  description, and either the stage file each stage uses, optionally with an
  `override` merged into that stage's config (a pipeline engine), or `ocr`,
  the shared OCR's config. A shared OCR is registered under the name and tag
  of its model; DocAPI serves it to the workers as the engine `ocr`, with
  `<model name>@<tag>` as its version.
- `<engine>/<version>.lock.json` - what the version resolves to, written once
  when the version is locked. A released version never changes: resolving it
  must give its lock, which the tests check for every version.

Resolving an engine version replaces every model reference with the path the
build places that file at, `models/<repo>/<path>`, and lists every file the
bundle holds. Nothing here touches the network; build.py downloads.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

from metakat.engine_config import merge_configs

REGISTRY_DIR = Path(__file__).resolve().parents[2] / "engines"
MODELS_DIR = "models"
REFERENCE_PREFIX = "model:"

PIPELINE = "pipeline"
OCR = "ocr"
# The DocAPI engine the workers take the shared OCR from.
OCR_ENGINE_NAME = "ocr"
# The config files a bundle holds at its root, by kind: the pipeline's as
# process_batch reads it, the shared OCR's as the worker looks for it.
CONFIG_FILES = {PIPELINE: ("engine_config.json", "engine_config.yaml"), OCR: ("config.json",)}


@dataclass(frozen=True)
class ModelFile:
    """One file a model brings into a bundle: `path` in the bundle's model
    directory, `source` in the Hugging Face repo (the same unless renamed)."""
    path: str
    source: str
    sha256: str


@dataclass(frozen=True)
class Model:
    id: str            # <repo name>@<tag>
    repo: str          # e.g. BUT-FIT/metakat-page-type
    revision: str      # a tag
    files: tuple       # ModelFile, ...

    @property
    def name(self) -> str:
        return self.repo.split("/")[-1]

    @property
    def directory(self) -> str:
        """Where the model sits in a bundle."""
        return f"{MODELS_DIR}/{self.name}"


@dataclass(frozen=True)
class Resolved:
    """An engine version as the build produces it."""
    name: str
    version: str
    description: str
    definition: Dict[str, Any]
    models: tuple      # Model, ...
    kind: str = PIPELINE

    @property
    def config_files(self) -> tuple:
        return CONFIG_FILES[self.kind]

    def descriptor(self) -> Dict[str, Any]:
        """The `<name>.<version>.engine.json` descriptor: the engine as DocAPI registers it."""
        if self.kind == OCR:
            name, version = OCR_ENGINE_NAME, f"{self.name}@{self.version}"
        else:
            name, version = self.name, self.version
        return {"name": name, "version": version, "description": self.description, "definition": self.definition}

    def lock(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "definition": self.definition,
            # Only a kind other than a pipeline is written, so the locks of the
            # pipeline engines stay as they were locked.
            **({} if self.kind == PIPELINE else {"kind": self.kind}),
            "models": {
                model.id: {
                    "repo": model.repo,
                    "revision": model.revision,
                    "files": {f"{model.directory}/{f.path}": f.sha256 for f in model.files},
                }
                for model in self.models
            },
        }


class Registry:
    def __init__(self, root: Path = REGISTRY_DIR):
        self.root = Path(root)
        self.models = _load_models(self.root / "models.yaml")

    # ------------------------------------------------------------ listing
    def versions(self) -> List[tuple]:
        """Every registered (engine, version), by name, then oldest version first."""
        return sorted(((path.parent.name, path.stem) for path in self.root.glob("*/*.yaml")
                       if path.parent.name != "stages"),
                      key=lambda entry: (entry[0], version_key(entry[1])))

    def latest(self, name: str) -> str:
        """The newest registered version of engine `name`."""
        versions = [version for engine, version in self.versions() if engine == name]
        if not versions:
            raise ValueError(f"No engine {name!r} is registered")
        return versions[-1]

    def lock_path(self, name: str, version: str) -> Path:
        return self.root / name / f"{version}.lock.json"

    def read_lock(self, name: str, version: str) -> Optional[Dict[str, Any]]:
        path = self.lock_path(name, version)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    # ---------------------------------------------------------- resolving
    def resolve(self, name: str, version: str) -> Resolved:
        path = self.root / name / f"{version}.yaml"
        entry = _load_yaml(path)
        if entry.get("name") != name or entry.get("version") != version:
            raise ValueError(f"{path}: name and version must be {name!r} and {version!r}, as its path says")
        description = entry.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"{path}: description is required")
        used: Dict[str, Model] = {}
        if ("stages" in entry) == (OCR in entry):
            raise ValueError(f"{path}: an engine has either stages (a pipeline) or ocr (the shared OCR)")
        if OCR in entry:
            config = entry[OCR]
            if not isinstance(config, Mapping) or not config:
                raise ValueError(f"{path}: ocr must be the shared OCR's config")
            definition = self._resolve_references(config, used, f"{path}: ocr")
            return Resolved(name, version, description, definition,
                            tuple(used[model_id] for model_id in sorted(used)), kind=OCR)
        stages = entry.get("stages")
        if not isinstance(stages, Mapping) or not stages:
            raise ValueError(f"{path}: stages must map each stage to its stage file")

        definition: Dict[str, Any] = {}
        for stage, use in stages.items():
            if isinstance(use, str):
                use = {"stage": use}
            if not isinstance(use, Mapping) or set(use) - {"stage", "override"} or "stage" not in use:
                raise ValueError(f"{path}: stage {stage!r} must name a stage file, optionally with an override")
            config = _load_yaml(self.root / "stages" / f"{use['stage']}.yaml")
            if use.get("override"):
                config = merge_configs(config, use["override"])
            definition[stage] = self._resolve_references(config, used, f"{path}: {stage}")
        # The order a bundle lists its models in: by name, for stable output.
        models = tuple(used[model_id] for model_id in sorted(used))
        return Resolved(name, version, description, definition, models)

    def _resolve_references(self, value: Any, used: Dict[str, Model], location: str) -> Any:
        if isinstance(value, Mapping):
            return {key: self._resolve_references(item, used, f"{location}.{key}") for key, item in value.items()}
        if isinstance(value, list):
            return [self._resolve_references(item, used, f"{location}[{index}]") for index, item in enumerate(value)]
        if isinstance(value, str) and value.startswith(REFERENCE_PREFIX):
            return self._reference(value[len(REFERENCE_PREFIX):], used, location)
        return copy.deepcopy(value)

    def _reference(self, reference: str, used: Dict[str, Model], location: str) -> str:
        # <repo>@<tag>[/<path>]: the tag holds no slash, so the first one after @ ends it.
        name, _, rest = reference.partition("@")
        revision, _, path = rest.partition("/")
        model = self.models.get(f"{name}@{revision}")
        if model is None:
            raise ValueError(f"{location}: unknown model {name}@{revision}; add it to models.yaml")
        path = path.strip("/")
        if path and not any(f.path == path or f.path.startswith(f"{path}/") for f in model.files):
            raise ValueError(f"{location}: {model.id} has no file or directory {path!r}")
        used[model.id] = model
        return f"{model.directory}/{path}" if path else model.directory


def version_key(version: str) -> tuple:
    """`v1.10.0` sorts after `v1.9.0`: the numbers of a version compared as numbers."""
    parts = version.lstrip("v").split(".")
    if not all(part.isdigit() for part in parts):
        raise ValueError(f"Version {version!r} is not v<major>.<minor>.<patch>")
    return tuple(int(part) for part in parts)


# ------------------------------------------------------------------ loading

def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Registry file not found: {path}")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: the root must be a mapping")
    return value


def _load_models(path: Path) -> Dict[str, Model]:
    models = {}
    for model_id, entry in _load_yaml(path).items():
        repo, revision = entry.get("repo"), entry.get("revision")
        if not repo or not revision or model_id != f"{repo.split('/')[-1]}@{revision}":
            raise ValueError(f"{path}: {model_id!r} must be <repo name>@<revision> of its repo and revision")
        if revision == "main":
            raise ValueError(f"{path}: {model_id} must name a tag, not main")
        files = []
        for bundle_path, spec in (entry.get("files") or {}).items():
            spec = {"sha256": spec} if isinstance(spec, str) else spec
            if not isinstance(spec, Mapping) or len(str(spec.get("sha256", ""))) != 64:
                raise ValueError(f"{path}: {model_id} {bundle_path} needs a sha256")
            files.append(ModelFile(bundle_path, spec.get("from", bundle_path), spec["sha256"]))
        if not files:
            raise ValueError(f"{path}: {model_id} lists no files")
        if len({f.path for f in files}) != len(files):
            raise ValueError(f"{path}: {model_id} places two files at one path")
        models[model_id] = Model(model_id, repo, revision, tuple(files))
    return models
