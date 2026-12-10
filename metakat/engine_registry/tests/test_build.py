"""The build: files from Hugging Face, checked, and named on the Hub or laid out in the bundle."""
import hashlib
import json
import sys
import types
import zipfile
from pathlib import Path

import pytest
import yaml

from metakat.engine_registry import build as build_module
from metakat.engine_registry.build import BuildError, build, lock
from metakat.engine_registry.registry import Registry

WEIGHTS, LICENSE = b"weights", b"license text"
COMMIT = "c0ffee" + "0" * 34


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake huggingface_hub serving BUT-FIT/demo-yolo at v1.0.0 from local files."""
    repo = tmp_path / "hub"
    repo.mkdir()
    (repo / "best.pt").write_bytes(WEIGHTS)
    (repo / "LICENSE").write_bytes(LICENSE)
    downloads = []

    def hf_hub_download(repo_id, filename, revision=None, cache_dir=None):
        downloads.append((repo_id, filename, revision))
        return str(repo / filename)

    class HfApi:
        def model_info(self, repo_id, revision=None):
            return types.SimpleNamespace(sha=COMMIT)

        def get_paths_info(self, repo_id, paths, revision=None):
            # best.pt is in Git LFS, which reports its sha256; LICENSE is not.
            assert revision == COMMIT
            return [types.SimpleNamespace(path=path, lfs=types.SimpleNamespace(sha256=lfs_sha256["best.pt"])
                                          if path == "best.pt" else None) for path in paths]

    lfs_sha256 = {"best.pt": _sha(WEIGHTS)}

    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(hf_hub_download=hf_hub_download, HfApi=HfApi))
    monkeypatch.setattr(build_module, "_metakat_commit", lambda: "abc123")
    return types.SimpleNamespace(repo=repo, downloads=downloads, lfs_sha256=lfs_sha256)


def _registry(tmp_path, weights_sha=None):
    root = tmp_path / "engines"
    files = {"model.pt": {"from": "best.pt", "sha256": weights_sha or _sha(WEIGHTS)}, "LICENSE": _sha(LICENSE)}
    for path, data in {
        root / "models.yaml": {"demo-yolo@v1.0.0": {"repo": "BUT-FIT/demo-yolo", "revision": "v1.0.0", "files": files}},
        root / "stages" / "page_number" / "demo-yolo-v1.0.0.yaml": {
            "core": {"name": "page_number_core_engine_yolo", "model_path": "model:demo-yolo@v1.0.0/model.pt"},
            "bind": {"name": "page_number_bind_engine_base"}},
        root / "demo" / "v1.0.0.yaml": {"name": "demo", "version": "v1.0.0", "description": "Demo engine.",
                                        "stages": {"page_number": "page_number/demo-yolo-v1.0.0"}},
    }.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return Registry(root)


def test_a_bundle_holds_the_config_and_each_file_where_it_names_it(tmp_path, hub):
    registry = _registry(tmp_path)
    lock(registry, "demo", "v1.0.0")
    out = tmp_path / "out"

    bundle = build("demo", "v1.0.0", out, registry=registry, make_zip=True, bundle_models=True)

    assert bundle == out / "demo.v1.0.0"
    assert (bundle / "models" / "demo-yolo" / "model.pt").read_bytes() == WEIGHTS
    assert (bundle / "models" / "demo-yolo" / "LICENSE").read_bytes() == LICENSE
    config = json.loads((bundle / "engine_config.json").read_text())
    assert config["page_number"]["core"]["model_path"] == "models/demo-yolo/model.pt"
    assert yaml.safe_load((bundle / "engine_config.yaml").read_text()) == config
    # Downloaded at the commit the tag names, so the files are the ones recorded.
    assert {revision for _, _, revision in hub.downloads} == {COMMIT}

    descriptor = json.loads((out / "demo.v1.0.0.engine.json").read_text())
    assert descriptor == {"name": "demo", "version": "v1.0.0", "description": "Demo engine.", "definition": config}
    record = json.loads((out / "demo.v1.0.0.build.json").read_text())
    assert record["metakat_commit"] == "abc123"
    assert record["models"]["demo-yolo@v1.0.0"]["files"]["models/demo-yolo/model.pt"] == {
        "from": "best.pt", "sha256": _sha(WEIGHTS)}
    with zipfile.ZipFile(out / "demo.v1.0.0.zip") as archive:
        assert sorted(archive.namelist()) == ["engine_config.json", "engine_config.yaml",
                                              "models/demo-yolo/LICENSE", "models/demo-yolo/model.pt"]


def test_a_file_that_does_not_match_its_checksum_stops_the_build(tmp_path, hub):
    registry = _registry(tmp_path, weights_sha="1" * 64)
    lock(registry, "demo", "v1.0.0")

    with pytest.raises(BuildError, match="sha256"):
        build("demo", "v1.0.0", tmp_path / "out", registry=registry, bundle_models=True)

    assert not (tmp_path / "out" / "demo.v1.0.0").exists()


def test_only_a_locked_version_is_built(tmp_path, hub):
    with pytest.raises(BuildError, match="not locked"):
        build("demo", "v1.0.0", tmp_path / "out", registry=_registry(tmp_path))


def test_an_existing_bundle_is_not_overwritten(tmp_path, hub):
    registry = _registry(tmp_path)
    lock(registry, "demo", "v1.0.0")
    build("demo", "v1.0.0", tmp_path / "out", registry=registry)

    with pytest.raises(BuildError, match="already exists"):
        build("demo", "v1.0.0", tmp_path / "out", registry=registry)


def test_the_ocr_bundle_holds_config_json_where_the_worker_looks_for_it(tmp_path, hub):
    registry = _registry(tmp_path)
    (registry.root / "demo-ocr").mkdir()
    (registry.root / "demo-ocr" / "v1.0.0.yaml").write_text(yaml.safe_dump({
        "name": "demo-ocr", "version": "v1.0.0", "description": "Shared OCR.",
        "ocr": {"backend": "ctc", "model_config_path": "model:demo-yolo@v1.0.0/model.pt"}}), encoding="utf-8")
    registry = Registry(registry.root)
    lock(registry, "demo-ocr", "v1.0.0")
    out = tmp_path / "out"

    bundle = build("demo-ocr", "v1.0.0", out, registry=registry, bundle_models=True)

    assert sorted(path.name for path in bundle.iterdir()) == ["config.json", "models"]
    assert json.loads((bundle / "config.json").read_text()) == {
        "backend": "ctc", "model_config_path": "models/demo-yolo/model.pt"}
    assert (bundle / "models" / "demo-yolo" / "model.pt").read_bytes() == WEIGHTS
    descriptor = json.loads((out / "demo-ocr.v1.0.0.engine.json").read_text())
    assert (descriptor["name"], descriptor["version"]) == ("ocr", "demo-ocr@v1.0.0")


def test_by_default_the_definition_names_each_file_on_the_hub_at_its_commit(tmp_path, hub):
    registry = _registry(tmp_path)
    lock(registry, "demo", "v1.0.0")
    out = tmp_path / "out"

    bundle = build("demo", "v1.0.0", out, registry=registry, make_zip=True)

    assert sorted(path.name for path in bundle.iterdir()) == ["engine_config.json", "engine_config.yaml"]
    config = json.loads((bundle / "engine_config.json").read_text())
    # The file by its name in the repo: the bundle's rename does not apply.
    assert config["page_number"]["core"]["model_path"] == f"hf://BUT-FIT/demo-yolo@{COMMIT}/best.pt"
    # The LFS file is checked by the sha256 the Hub reports; only the small one is downloaded.
    assert hub.downloads == [("BUT-FIT/demo-yolo", "LICENSE", COMMIT)]
    descriptor = json.loads((out / "demo.v1.0.0.engine.json").read_text())
    assert descriptor["definition"] == config
    record = json.loads((out / "demo.v1.0.0.build.json").read_text())
    assert record["models_in_bundle"] is False
    assert record["models"]["demo-yolo@v1.0.0"]["commit"] == COMMIT
    with zipfile.ZipFile(out / "demo.v1.0.0.zip") as archive:
        assert sorted(archive.namelist()) == ["engine_config.json", "engine_config.yaml"]
    # The lock keeps the bundle paths: a released version's lock never changes.
    assert registry.read_lock("demo", "v1.0.0")["definition"]["page_number"]["core"]["model_path"] == \
        "models/demo-yolo/model.pt"


def test_a_file_whose_hub_checksum_differs_stops_the_build(tmp_path, hub):
    registry = _registry(tmp_path)
    lock(registry, "demo", "v1.0.0")
    hub.lfs_sha256["best.pt"] = "1" * 64

    with pytest.raises(BuildError, match="sha256"):
        build("demo", "v1.0.0", tmp_path / "out", registry=registry)

    assert not (tmp_path / "out" / "demo.v1.0.0").exists()


def test_a_folder_with_renamed_files_needs_the_models_in_the_bundle(tmp_path, hub):
    registry = _registry(tmp_path)
    stage = registry.root / "stages" / "page_number" / "demo-yolo-v1.0.0.yaml"
    stage.write_text(yaml.safe_dump({
        "core": {"name": "page_number_core_engine_yolo", "model_dir": "model:demo-yolo@v1.0.0"},
        "bind": {"name": "page_number_bind_engine_base"}}), encoding="utf-8")
    registry = Registry(registry.root)
    lock(registry, "demo", "v1.0.0")

    with pytest.raises(BuildError, match="renamed.*model.pt.*with the models in the bundle"):
        build("demo", "v1.0.0", tmp_path / "out", registry=registry)

    bundle = build("demo", "v1.0.0", tmp_path / "out", registry=registry, bundle_models=True)
    assert (bundle / "models" / "demo-yolo" / "model.pt").read_bytes() == WEIGHTS


def test_the_ocr_definition_names_its_model_on_the_hub(tmp_path, hub):
    registry = _registry(tmp_path)
    (registry.root / "demo-ocr").mkdir()
    (registry.root / "demo-ocr" / "v1.0.0.yaml").write_text(yaml.safe_dump({
        "name": "demo-ocr", "version": "v1.0.0", "description": "Shared OCR.",
        "ocr": {"backend": "ctc", "model_config_path": "model:demo-yolo@v1.0.0/LICENSE"}}), encoding="utf-8")
    registry = Registry(registry.root)
    lock(registry, "demo-ocr", "v1.0.0")

    bundle = build("demo-ocr", "v1.0.0", tmp_path / "out", registry=registry)

    assert sorted(path.name for path in bundle.iterdir()) == ["config.json"]
    assert json.loads((bundle / "config.json").read_text()) == {
        "backend": "ctc", "model_config_path": f"hf://BUT-FIT/demo-yolo@{COMMIT}/LICENSE"}
