"""hf:// references in engine configurations: parsed, downloaded into the Hugging Face cache, resolved."""
import sys
import types

import pytest

from metakat import hf_reference
from metakat.engine_config import hf_reference_locations, resolve_config_paths
from metakat.hf_reference import HFReference, download_hf_reference, parse_hf_reference


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake huggingface_hub whose snapshot of every repo is tmp_path/snapshot."""
    snapshot = tmp_path / "snapshot"
    (snapshot / "model").mkdir(parents=True)
    (snapshot / "model" / "ocr_engine.json").write_text("{}")
    (snapshot / "model" / "weights.pt").write_text("w")
    (snapshot / "best.pt").write_text("yolo")
    calls = []

    def snapshot_download(repo_id, revision=None, allow_patterns=None):
        calls.append((repo_id, revision, allow_patterns))
        return str(snapshot)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    hf_reference._snapshot.cache_clear()
    yield types.SimpleNamespace(snapshot=snapshot, calls=calls)
    hf_reference._snapshot.cache_clear()


@pytest.mark.parametrize("value, expected", [
    ("hf://BUT-FIT/demo@v1.0.0", HFReference("BUT-FIT/demo", "v1.0.0", "")),
    ("hf://BUT-FIT/demo@v1.0.0/model/ocr_engine.json", HFReference("BUT-FIT/demo", "v1.0.0", "model/ocr_engine.json")),
    ("hf://BUT-FIT/demo@0123abcd/mmbert", HFReference("BUT-FIT/demo", "0123abcd", "mmbert")),
])
def test_a_reference_names_a_repo_a_revision_and_a_path(value, expected):
    assert parse_hf_reference(value) == expected
    assert str(expected) == value


@pytest.mark.parametrize("value, error", [
    ("hf://BUT-FIT/demo", "needs a revision"),
    ("hf://demo@v1.0.0/model.pt", "<owner>/<repo>"),
    ("hf://BUT-FIT/demo/extra@v1.0.0", "<owner>/<repo>"),
    ("hf://BUT-FIT/demo@/model.pt", "empty revision"),
    ("hf://BUT-FIT/demo@v1.0.0/../secret", "invalid path"),
    ("hf://BUT-FIT/demo@v1.0.0/model//x", "invalid path"),
    ("models/demo/model.pt", "not an hf:// reference"),
])
def test_a_malformed_reference_is_an_error(value, error):
    with pytest.raises(ValueError, match=error):
        parse_hf_reference(value)


def test_a_file_comes_with_the_folder_that_holds_it(hub):
    path = download_hf_reference("hf://BUT-FIT/ocr@c0ffee/model/ocr_engine.json", directory=False)

    assert path == hub.snapshot / "model" / "ocr_engine.json"
    assert hub.calls == [("BUT-FIT/ocr", "c0ffee", ["model/*"])]


def test_a_file_at_the_root_brings_the_whole_repo(hub):
    assert download_hf_reference("hf://BUT-FIT/yolo@v1.0.3/best.pt", directory=False) == hub.snapshot / "best.pt"
    assert hub.calls == [("BUT-FIT/yolo", "v1.0.3", None)]


def test_a_folder_or_the_whole_repo_is_downloaded_for_a_dir_setting(hub):
    assert download_hf_reference("hf://BUT-FIT/x@v1/model", directory=True) == hub.snapshot / "model"
    assert download_hf_reference("hf://BUT-FIT/x@v1", directory=True) == hub.snapshot
    assert hub.calls == [("BUT-FIT/x", "v1", ["model/*"]), ("BUT-FIT/x", "v1", None)]


def test_the_hub_is_asked_once_per_model_folder_in_a_process(hub):
    for _ in range(3):
        download_hf_reference("hf://BUT-FIT/ocr@c0ffee/model/weights.pt", directory=False)
    download_hf_reference("hf://BUT-FIT/ocr@c0ffee/model/ocr_engine.json", directory=False)

    assert len(hub.calls) == 1


def test_a_missing_file_or_a_whole_repo_for_a_file_is_an_error(hub):
    with pytest.raises(FileNotFoundError, match="no such file"):
        download_hf_reference("hf://BUT-FIT/x@v1/model/missing.pt", directory=False)
    with pytest.raises(FileNotFoundError, match="no such folder"):
        download_hf_reference("hf://BUT-FIT/x@v1/best.pt", directory=True)
    with pytest.raises(ValueError, match="takes a file"):
        download_hf_reference("hf://BUT-FIT/x@v1", directory=False)


def test_path_settings_resolve_hf_references_and_relative_paths_together(tmp_path, hub):
    engine = tmp_path / "engine"
    engine.mkdir()
    config = {
        "core": {
            "model_path": "hf://BUT-FIT/yolo@v1/best.pt",
            "text_model_dir": "hf://BUT-FIT/x@v1/model",
            "prompt_path": "prompts/system.txt",
            "checkpoint_paths": ["hf://BUT-FIT/ocr@c0ffee/model/weights.pt", "local.pt"],
            "name": "hf://not/a@path/setting",
        }
    }

    resolved = resolve_config_paths(config, engine, require_within_base=True)["core"]

    assert resolved["model_path"] == str(hub.snapshot / "best.pt")
    assert resolved["text_model_dir"] == str(hub.snapshot / "model")
    assert resolved["prompt_path"] == str(engine / "prompts" / "system.txt")
    assert resolved["checkpoint_paths"] == [str(hub.snapshot / "model" / "weights.pt"), str(engine / "local.pt")]
    # Only path settings are references; other values are kept as they are.
    assert resolved["name"] == "hf://not/a@path/setting"


def test_without_an_engine_directory_only_hf_references_resolve(hub, tmp_path):
    config = {"core": {"model_path": "hf://BUT-FIT/yolo@v1/best.pt"}}
    assert resolve_config_paths(config, None, require_within_base=True)["core"]["model_path"] == \
        str(hub.snapshot / "best.pt")

    with pytest.raises(ValueError, match="core.model_path is a relative path.*no files"):
        resolve_config_paths({"core": {"model_path": "best.pt"}}, None)
    with pytest.raises(ValueError, match="core.model_path is a local path.*no files"):
        resolve_config_paths({"core": {"model_path": str(tmp_path / "best.pt")}}, None, require_within_base=True)
    # Outside a worker an absolute local path is fine.
    assert resolve_config_paths({"core": {"model_path": str(tmp_path / "best.pt")}}, None)["core"][
        "model_path"] == str(tmp_path / "best.pt")


def test_a_malformed_reference_names_its_setting(hub):
    with pytest.raises(ValueError, match=r"^core.model_path: .*needs a revision"):
        resolve_config_paths({"core": {"model_path": "hf://BUT-FIT/yolo/best.pt"}}, None)


def test_hf_reference_locations_lists_every_path_setting_holding_one():
    config = {
        "toc": {"core": {"model_path": "hf://a/b@v1/m.pt", "model": "hf://a/b@v1",
                         "vlm": [{"model_dir": "hf://a/c@v1"}, {"model_dir": "local"}],
                         "prompt_paths": ["x.txt", "hf://a/d@v1/p.txt"]}},
    }

    assert hf_reference_locations(config) == [
        "toc.core.model_path", "toc.core.vlm[0].model_dir", "toc.core.prompt_paths[1]"]
    assert hf_reference_locations(None) == []
