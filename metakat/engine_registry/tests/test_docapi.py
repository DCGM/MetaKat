"""Publishing to DocAPI: created inactive, uploaded once, never changed but by `update`."""
import json
import types
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path

import pytest
import yaml

from metakat.engine_registry import docapi as docapi_module
from metakat.engine_registry.__main__ import process, update_targets
from metakat.engine_registry.build import BuildError, lock
from metakat.engine_registry.docapi import DocAPI, PublishError, _MultipartFile, publish, update
from metakat.engine_registry.registry import OCR, Registry, Resolved

DEFINITION = {"page_number": {"core": {"name": "x"}, "bind": {"name": "y"}}}


class FakeSession:
    """DocAPI's engine routes over a dict of engines, recording every request."""

    def __init__(self, engines=None):
        self.headers = {}
        self.engines = {(e["name"], e["version"]): e for e in engines or []}
        self.calls = []

    def _response(self, status, data=None):
        return types.SimpleNamespace(status_code=status, json=lambda: {"data": data, "detail": "x"}, text="")

    def get(self, url, params=None, timeout=None):
        self.calls.append(("GET", url, params))
        engine = self.engines.get((params["name"], params["version"]))
        return self._response(200, [engine] if engine else [])

    def post(self, url, json=None, timeout=None):
        self.calls.append(("POST", url, json))
        self.engines[(json["name"], json["version"])] = dict(json, files_updated=None)
        return self._response(201)

    def put(self, url, data=None, headers=None, timeout=None):
        body = data.read()
        self.calls.append(("PUT", url, body))
        name, version = url.split("/engines/")[1].split("/")[:2]
        self.engines[(name, version)]["files_updated"] = "2026-12-10T00:00:00Z"
        return self._response(201)

    def patch(self, url, json=None, timeout=None):
        self.calls.append(("PATCH", url, json))
        name, version = url.split("/engines/")[1].split("/")[:2]
        self.engines[(name, version)].update(json)
        return self._response(200)

    def methods(self):
        return [call[0] for call in self.calls]


def _resolved(kind="pipeline", definition=DEFINITION, description="Demo."):
    return Resolved("demo", "v1.0.0", description, definition, (), kind=kind)


def _engine(files=True, **fields):
    return {"name": "demo", "version": "v1.0.0", "description": "Demo.", "definition": DEFINITION,
            "files_updated": "2026-12-01T00:00:00Z" if files else None, **fields}


def _docapi(session):
    return DocAPI("https://docapi.example/", "secret", session=session)


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "demo.v1.0.0.zip"
    path.write_bytes(b"PK zip bytes")
    return path


# --- publishing -------------------------------------------------------------------

def test_a_new_version_is_created_inactive_and_its_archive_uploaded(archive):
    session = FakeSession()

    assert publish(_docapi(session), _resolved(), archive) == "uploaded"

    assert session.methods() == ["GET", "POST", "PUT"]
    created = session.calls[1][2]
    assert created == {"name": "demo", "version": "v1.0.0", "description": "Demo.", "definition": DEFINITION,
                       "active": False, "default": False, "public": True}
    assert session.calls[2][1] == "https://docapi.example/v1/admin/engines/demo/v1.0.0/files"
    assert session.headers["X-API-Key"] == "secret"


def test_the_shared_ocr_is_created_private(archive):
    session = FakeSession()

    publish(_docapi(session), _resolved(kind=OCR), archive)

    assert session.calls[1][2]["public"] is False
    assert (session.calls[1][2]["name"], session.calls[1][2]["version"]) == ("ocr", "demo@v1.0.0")


def test_a_version_with_its_files_is_not_uploaded_again(archive):
    session = FakeSession([_engine()])

    assert publish(_docapi(session), _resolved(), archive) == "already uploaded"
    assert session.methods() == ["GET"]


def test_a_version_created_without_files_gets_them(archive):
    session = FakeSession([_engine(files=False)])

    publish(_docapi(session), _resolved(), archive)

    assert session.methods() == ["GET", "PUT"]


def test_activating_is_asked_for(archive):
    session = FakeSession()

    assert publish(_docapi(session), _resolved(), archive, activate=True) == "uploaded, activated"
    assert session.calls[-1][0] == "PATCH" and session.calls[-1][2] == {"active": True}


def test_a_version_docapi_has_with_another_definition_is_not_touched(archive):
    session = FakeSession([_engine(definition={"other": {}})])

    with pytest.raises(PublishError, match="another definition"):
        publish(_docapi(session), _resolved(), archive)
    assert session.methods() == ["GET"]


def test_the_archive_is_sent_as_one_multipart_file(tmp_path):
    path = tmp_path / "e.zip"
    path.write_bytes(bytes(range(256)) * 100)
    body = _MultipartFile(path, "file")

    sent = b"".join(iter(lambda: body.read(1000), b""))

    assert len(sent) == len(body)
    message = BytesParser(policy=HTTP).parsebytes(f"Content-Type: {body.content_type}\r\n\r\n".encode() + sent)
    [part] = message.iter_parts()
    assert part.get_param("name", header="content-disposition") == "file"
    assert part.get_filename() == "e.zip" and part.get_payload(decode=True) == path.read_bytes()


def test_uploading_needs_a_url_and_a_key():
    with pytest.raises(PublishError, match="URL"):
        DocAPI("", "secret", session=FakeSession())
    with pytest.raises(PublishError, match="key"):
        DocAPI("https://docapi.example", "", session=FakeSession())


# --- update -----------------------------------------------------------------------

def test_update_patches_only_a_stale_config():
    session = FakeSession([_engine(description="Old.")])

    assert update(_docapi(session), _resolved()) == "updated description"
    assert session.calls[-1] == ("PATCH", "https://docapi.example/v1/admin/engines/demo/v1.0.0",
                                 {"description": "Demo."})
    assert update(_docapi(session), _resolved()) == "up to date"


def test_update_skips_a_version_docapi_does_not_have():
    session = FakeSession()

    assert update(_docapi(session), _resolved()) == "not in DocAPI, skipped"
    assert session.methods() == ["GET"]


def test_the_shared_ocrs_config_is_in_its_archive_so_update_refuses_it():
    session = FakeSession([dict(_engine(), name="ocr", version="demo@v1.0.0")])

    with pytest.raises(PublishError, match="archive"):
        update(_docapi(session), _resolved(kind=OCR, definition={"backend": "ctc"}))


# --- locks and the command line ---------------------------------------------------

SHA = "0" * 64


def _registry(tmp_path):
    root = tmp_path / "engines"
    for path, data in {
        root / "models.yaml": {"demo-yolo@v1.0.0": {"repo": "BUT-FIT/demo-yolo", "revision": "v1.0.0",
                                                    "files": {"model.pt": SHA}}},
        root / "stages" / "page_number" / "demo.yaml": {
            "core": {"name": "page_number_core_engine_yolo", "model_path": "model:demo-yolo@v1.0.0/model.pt"},
            "bind": {"name": "page_number_bind_engine_base"}},
        root / "demo" / "v1.0.0.yaml": {"name": "demo", "version": "v1.0.0", "description": "Demo.",
                                        "stages": {"page_number": "page_number/demo"}},
    }.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
    registry = Registry(root)
    lock(registry, "demo", "v1.0.0")
    return registry


def _edit_stage(registry, old, new):
    stage = registry.root / "stages" / "page_number" / "demo.yaml"
    stage.write_text(stage.read_text().replace(old, new))
    return Registry(registry.root)


def test_a_config_change_is_relocked_only_by_update(tmp_path):
    registry = _edit_stage(_registry(tmp_path), "core:", "core:\n  yolo_image_size: 640")

    with pytest.raises(BuildError, match="`update`"):
        lock(registry, "demo", "v1.0.0")
    lock(registry, "demo", "v1.0.0", update_config=True)
    assert registry.read_lock("demo", "v1.0.0")["definition"]["page_number"]["core"]["yolo_image_size"] == 640


def test_a_released_version_never_gets_other_files_even_by_update(tmp_path):
    registry = _registry(tmp_path)
    models = registry.root / "models.yaml"
    models.write_text(models.read_text().replace(SHA, "1" * 64))

    with pytest.raises(BuildError, match="files"):
        lock(Registry(registry.root), "demo", "v1.0.0", update_config=True)


def test_update_without_engines_checks_every_version_and_a_name_is_its_latest(tmp_path):
    registry = _registry(tmp_path)
    (registry.root / "demo" / "v1.1.0.yaml").write_text(yaml.safe_dump({"name": "demo", "version": "v1.1.0"}))
    registry = Registry(registry.root)

    assert update_targets(registry, []) == [("demo", "v1.0.0"), ("demo", "v1.1.0")]
    assert update_targets(registry, ["demo"]) == [("demo", "v1.1.0")]


def _args(tmp_path, **flags):
    return types.SimpleNamespace(**{"output_dir": tmp_path / "out", "zip": False, "cache_dir": None,
                                    "link": False, "activate": False, "cleanup": False, **flags})


def _fake_build(monkeypatch):
    built = []

    def build(name, version, output_dir, registry=None, cache_dir=None, make_zip=False, link=False):
        built.append((name, version))
        bundle = Path(output_dir) / f"{name}.{version}"
        bundle.mkdir(parents=True)
        (bundle / "engine_config.json").write_text("{}")
        if make_zip:
            (Path(output_dir) / f"{name}.{version}.zip").write_bytes(b"PK")
        return bundle

    monkeypatch.setattr("metakat.engine_registry.__main__.build", build)
    return built


def test_upload_with_cleanup_leaves_nothing_of_the_bundle(tmp_path, monkeypatch):
    built = _fake_build(monkeypatch)
    registry, session = _registry(tmp_path), FakeSession()
    args = _args(tmp_path, cleanup=True)

    done = process(registry, "demo", "v1.0.0", args, _docapi(session))

    assert built == [("demo", "v1.0.0")] and "uploaded" in done and "deleted" in done
    assert session.methods() == ["GET", "GET", "POST", "PUT"]
    assert list(args.output_dir.iterdir()) == []


def test_an_uploaded_version_is_skipped_before_anything_is_built(tmp_path, monkeypatch):
    built = _fake_build(monkeypatch)
    registry = _registry(tmp_path)
    definition = registry.resolve("demo", "v1.0.0").definition
    session = FakeSession([_engine(definition=definition)])

    done = process(registry, "demo", "v1.0.0", _args(tmp_path), _docapi(session))

    assert built == [] and "skipped" in done
