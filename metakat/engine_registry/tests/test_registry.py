"""The registry: what is registered resolves to what was locked, and mistakes are caught."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from metakat.engine_registry.build import BuildError, lock
from metakat.common.engines.ocr import OCR_BACKENDS, OCR_CONFIG_KEYS
from metakat.engine_config import require_known_keys
from metakat.engine_registry.registry import OCR, Registry
from metakat.process_batch import _preflight_engine_requirements, _stages


# --- the registered engines -----------------------------------------------------

REGISTRY = Registry()


@pytest.mark.parametrize("name, version", REGISTRY.versions(), ids=lambda value: str(value))
def test_a_registered_version_resolves_to_its_lock(name, version):
    # A released version never changes: editing a stage file or a model entry
    # it uses fails here. Register a new version instead.
    assert REGISTRY.read_lock(name, version) == REGISTRY.resolve(name, version).lock()


@pytest.mark.parametrize("name, version", REGISTRY.versions(), ids=lambda value: str(value))
def test_a_registered_version_is_a_config_the_runtime_accepts(name, version):
    resolved = REGISTRY.resolve(name, version)
    definition = resolved.definition
    if resolved.kind == OCR:
        # The worker validates the shared OCR's config.json the same way when it installs it.
        require_known_keys(definition, OCR_CONFIG_KEYS, f"{name} {version}")
        assert definition["backend"] in OCR_BACKENDS
        assert "device" not in definition, "the device is the worker's to choose"
        return
    # process_batch skips a stage it does not know without a word, so an
    # engine with a misnamed stage would run without it.
    assert set(definition) <= {category for category, _, _ in _stages()}
    _preflight_engine_requirements(definition)


def test_every_model_file_a_definition_names_is_in_the_bundle():
    for name, version in REGISTRY.versions():
        resolved = REGISTRY.resolve(name, version)
        files = {f"{model.directory}/{f.path}" for model in resolved.models for f in model.files}
        for path in _paths(resolved.definition):
            assert path in files or any(file.startswith(f"{path}/") for file in files), (name, path)


def _paths(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _paths(item)
    elif isinstance(value, list):
        for item in value:
            yield from _paths(item)
    elif isinstance(value, str) and value.startswith("models/"):
        yield value


# --- resolving ------------------------------------------------------------------

SHA = "0" * 64


def _registry(tmp_path, stage=None, engine=None, models=None):
    root = tmp_path / "engines"
    models = models if models is not None else {
        "demo-yolo@v1.0.0": {"repo": "BUT-FIT/demo-yolo", "revision": "v1.0.0",
                             "files": {"model.pt": {"from": "best.pt", "sha256": SHA}, "LICENSE": SHA}},
    }
    stage = stage if stage is not None else {"core": {"name": "page_number_core_engine_yolo",
                                                      "model_path": "model:demo-yolo@v1.0.0/model.pt"},
                                             "bind": {"name": "page_number_bind_engine_base"}}
    engine = engine if engine is not None else {"name": "demo", "version": "v1.0.0", "description": "Demo.",
                                                "stages": {"page_number": "page_number/demo-yolo-v1.0.0"}}
    _write(root / "models.yaml", models)
    _write(root / "stages" / "page_number" / "demo-yolo-v1.0.0.yaml", stage)
    _write(root / "demo" / "v1.0.0.yaml", engine)
    return Registry(root)


def _write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_a_reference_becomes_the_path_the_build_places_the_file_at(tmp_path):
    resolved = _registry(tmp_path).resolve("demo", "v1.0.0")

    assert resolved.definition["page_number"]["core"]["model_path"] == "models/demo-yolo/model.pt"
    [model] = resolved.models
    assert [(f.path, f.source) for f in model.files] == [("model.pt", "best.pt"), ("LICENSE", "LICENSE")]
    assert resolved.lock()["models"] == {"demo-yolo@v1.0.0": {
        "repo": "BUT-FIT/demo-yolo", "revision": "v1.0.0",
        "files": {"models/demo-yolo/model.pt": SHA, "models/demo-yolo/LICENSE": SHA}}}


def test_an_override_is_merged_into_the_stage(tmp_path):
    engine = {"name": "demo", "version": "v1.0.0", "description": "Demo.", "stages": {"page_number": {
        "stage": "page_number/demo-yolo-v1.0.0", "override": {"core": {"yolo_image_size": 640}}}}}

    core = _registry(tmp_path, engine=engine).resolve("demo", "v1.0.0").definition["page_number"]["core"]

    assert core["yolo_image_size"] == 640 and core["model_path"] == "models/demo-yolo/model.pt"


def test_a_whole_model_is_referenced_without_a_path(tmp_path):
    stage = {"core": {"name": "x", "model_dir": "model:demo-yolo@v1.0.0"}, "bind": {"name": "y"}}

    core = _registry(tmp_path, stage=stage).resolve("demo", "v1.0.0").definition["page_number"]["core"]

    assert core["model_dir"] == "models/demo-yolo"


@pytest.mark.parametrize("reference, message", [
    ("model:other-yolo@v1.0.0/model.pt", "unknown model"),
    ("model:demo-yolo@v2.0.0/model.pt", "unknown model"),
    ("model:demo-yolo@v1.0.0/best.pt", "no file or directory"),
], ids=["unknown repo", "unregistered tag", "the repo's name, not the bundle's"])
def test_a_bad_reference_is_an_error(tmp_path, reference, message):
    stage = {"core": {"name": "x", "model_path": reference}, "bind": {"name": "y"}}

    with pytest.raises(ValueError, match=message):
        _registry(tmp_path, stage=stage).resolve("demo", "v1.0.0")


@pytest.mark.parametrize("models, message", [
    ({"demo-yolo@main": {"repo": "BUT-FIT/demo-yolo", "revision": "main", "files": {"a": SHA}}}, "tag, not main"),
    ({"yolo@v1.0.0": {"repo": "BUT-FIT/demo-yolo", "revision": "v1.0.0", "files": {"a": SHA}}}, "repo name"),
    ({"demo-yolo@v1.0.0": {"repo": "BUT-FIT/demo-yolo", "revision": "v1.0.0", "files": {"a": "abc"}}}, "sha256"),
], ids=["main", "id not repo@tag", "short checksum"])
def test_a_bad_model_entry_is_an_error(tmp_path, models, message):
    with pytest.raises(ValueError, match=message):
        _registry(tmp_path, models=models)


def test_the_ocr_engine_resolves_to_its_config(tmp_path):
    engine = {"name": "demo", "version": "v1.0.0", "description": "Demo.",
              "ocr": {"backend": "ctc", "model_config_path": "model:demo-yolo@v1.0.0/model.pt", "batch_size": 8}}

    resolved = _registry(tmp_path, engine=engine).resolve("demo", "v1.0.0")

    assert resolved.kind == OCR and resolved.config_files == ("config.json",)
    assert resolved.definition == {"backend": "ctc", "model_config_path": "models/demo-yolo/model.pt",
                                   "batch_size": 8}
    assert resolved.lock()["kind"] == OCR
    # Registered under its model's name and tag; DocAPI serves it to the workers as `ocr`.
    assert (resolved.lock()["name"], resolved.lock()["version"]) == ("demo", "v1.0.0")
    assert (resolved.descriptor()["name"], resolved.descriptor()["version"]) == ("ocr", "demo@v1.0.0")


def test_a_pipeline_lock_names_no_kind(tmp_path):
    # The pipeline engines were locked before there were kinds: their locks stay as they are.
    assert "kind" not in _registry(tmp_path).resolve("demo", "v1.0.0").lock()


@pytest.mark.parametrize("body", [
    {},
    {"stages": {"page_number": "page_number/demo-yolo-v1.0.0"}, "ocr": {"backend": "ctc"}},
], ids=["neither", "both"])
def test_an_engine_has_either_stages_or_ocr(tmp_path, body):
    engine = {"name": "demo", "version": "v1.0.0", "description": "Demo.", **body}

    with pytest.raises(ValueError, match="either stages"):
        _registry(tmp_path, engine=engine).resolve("demo", "v1.0.0")


def test_an_engine_file_must_say_the_name_and_version_its_path_says(tmp_path):
    engine = {"name": "demo", "version": "v9.9.9", "description": "Demo.",
              "stages": {"page_number": "page_number/demo-yolo-v1.0.0"}}

    with pytest.raises(ValueError, match="as its path says"):
        _registry(tmp_path, engine=engine).resolve("demo", "v1.0.0")


# --- locking --------------------------------------------------------------------

def test_a_locked_version_cannot_change(tmp_path):
    registry = _registry(tmp_path)
    path = lock(registry, "demo", "v1.0.0")
    assert json.loads(path.read_text())["definition"]["page_number"]["core"]["model_path"] == \
        "models/demo-yolo/model.pt"
    assert lock(registry, "demo", "v1.0.0") == path      # locking again is a no-op

    stage = registry.root / "stages" / "page_number" / "demo-yolo-v1.0.0.yaml"
    stage.write_text(stage.read_text().replace("page_number_bind_engine_base", "other"))

    with pytest.raises(BuildError, match="must not change"):
        lock(Registry(registry.root), "demo", "v1.0.0")


# --- choosing what to build ---------------------------------------------------------

def _versions(tmp_path, *versions):
    registry = _registry(tmp_path)
    for version in versions:
        _write(registry.root / "demo" / f"{version}.yaml", {"name": "demo", "version": version})
    return Registry(registry.root)


def test_the_latest_version_compares_numbers_not_text(tmp_path):
    registry = _versions(tmp_path, "v1.9.0", "v1.10.0", "v1.2.3")

    assert [v for _, v in registry.versions()] == ["v1.0.0", "v1.2.3", "v1.9.0", "v1.10.0"]
    assert registry.latest("demo") == "v1.10.0"


def test_a_build_target_is_the_latest_version_unless_it_names_one(tmp_path):
    from metakat.engine_registry.__main__ import build_targets
    registry = _versions(tmp_path, "v1.10.0")

    assert build_targets(registry, ["demo"], False) == [("demo", "v1.10.0")]
    assert build_targets(registry, ["demo@v1.0.0", "demo"], False) == [("demo", "v1.0.0"), ("demo", "v1.10.0")]
    assert build_targets(registry, [], True) == [("demo", "v1.10.0")]
    with pytest.raises(ValueError, match="not registered"):
        build_targets(registry, ["demo@v2.0.0"], False)
    with pytest.raises(ValueError, match="No engine"):
        build_targets(registry, ["other"], False)
