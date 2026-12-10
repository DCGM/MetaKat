"""Publishing to DocAPI: created inactive, uploaded once, never changed."""
import types
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path

import pytest
import requests
import yaml

from metakat.engine_registry.__main__ import build_all, process
from metakat.engine_registry.build import lock
from metakat.engine_registry.docapi import DocAPI, PublishError, _MultipartFile, publish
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


def test_without_an_archive_the_version_is_only_created(archive):
    session = FakeSession()

    done = publish(_docapi(session), _resolved(kind=OCR), None)

    assert done == "created without files (models from Hugging Face)"
    assert session.methods() == ["GET", "POST"]
    assert session.calls[1][2]["public"] is False and session.calls[1][2]["active"] is False
    assert publish(_docapi(session), _resolved(kind=OCR), None) == "already in DocAPI"
    assert session.methods() == ["GET", "POST", "GET"]


def test_activating_is_asked_for_and_done_once(archive):
    session = FakeSession()

    assert publish(_docapi(session), _resolved(), archive, activate=True) == "uploaded, activated"
    assert session.calls[-1][0] == "PATCH" and session.calls[-1][2] == {"active": True}
    assert publish(_docapi(session), _resolved(), archive, activate=True) == "already uploaded, already active"
    assert session.methods().count("PATCH") == 1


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


# --- the command line ---------------------------------------------------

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


def _args(tmp_path, **flags):
    return types.SimpleNamespace(**{"output_dir": tmp_path / "out", "zip": False, "cache_dir": None,
                                    "link": False, "activate": False, "cleanup": False,
                                    "bundle_models": True, **flags})


def _fake_build(monkeypatch):
    built = []

    def build(name, version, output_dir, registry=None, cache_dir=None, make_zip=False, link=False,
              bundle_models=False):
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

    assert built == [] and "not built" in done


def test_activating_an_uploaded_version_does_not_build_it(tmp_path, monkeypatch):
    built = _fake_build(monkeypatch)
    registry = _registry(tmp_path)
    definition = registry.resolve("demo", "v1.0.0").definition
    session = FakeSession([_engine(definition=definition, active=False)])

    done = process(registry, "demo", "v1.0.0", _args(tmp_path, activate=True), _docapi(session))

    assert built == [] and done.endswith("; activated")
    assert session.engines[("demo", "v1.0.0")]["active"] is True


def _fixed_commits(monkeypatch):
    """hf_resolved without the Hub: every model at COMMIT."""
    from metakat.engine_registry import build as build_module

    monkeypatch.setattr("metakat.engine_registry.__main__.hf_resolved", lambda resolved: build_module.hf_resolved(
        resolved, {model.id: COMMIT for model in resolved.models}))


COMMIT = "c0ffee" + "0" * 34


def test_by_default_an_engine_is_created_with_its_hub_definition_and_no_files(tmp_path, monkeypatch):
    built = _fake_build(monkeypatch)
    _fixed_commits(monkeypatch)
    registry, session = _registry(tmp_path), FakeSession()

    done = process(registry, "demo", "v1.0.0", _args(tmp_path, bundle_models=False), _docapi(session))

    assert built == [("demo", "v1.0.0")] and "created without files" in done
    assert session.methods() == ["GET", "GET", "POST"]
    definition = session.calls[2][2]["definition"]
    assert definition["page_number"]["core"]["model_path"] == f"hf://BUT-FIT/demo-yolo@{COMMIT}/model.pt"
    assert not (tmp_path / "out" / "demo.v1.0.0.zip").exists()

    # Run again: DocAPI has it, so it is neither built nor changed.
    done = process(registry, "demo", "v1.0.0", _args(tmp_path, bundle_models=False), _docapi(session))
    assert built == [("demo", "v1.0.0")] and done == "already in DocAPI, not built"


def test_a_version_docapi_has_with_bundle_paths_is_not_given_a_hub_definition(tmp_path, monkeypatch):
    _fake_build(monkeypatch)
    _fixed_commits(monkeypatch)
    registry = _registry(tmp_path)
    definition = registry.resolve("demo", "v1.0.0").definition
    session = FakeSession([_engine(definition=definition)])

    with pytest.raises(PublishError, match="another definition"):
        process(registry, "demo", "v1.0.0", _args(tmp_path, bundle_models=False), _docapi(session))
    assert session.methods() == ["GET"]


# --- failures -----------------------------------------------------------------------


class FlakySession(FakeSession):
    """Uploads that fail first: each item is a status code to answer or an exception to raise."""

    def __init__(self, failures, engines=None):
        super().__init__(engines)
        self.failures = list(failures)

    def put(self, url, data=None, headers=None, timeout=None):
        if self.failures:
            failure = self.failures.pop(0)
            data.read()
            self.calls.append(("PUT", url, None))
            if isinstance(failure, Exception):
                raise failure
            return self._response(failure)
        return super().put(url, data=data, headers=headers, timeout=timeout)


def _flaky(failures, engines=None):
    session, waits = FlakySession(failures, engines), []
    return session, DocAPI("https://docapi.example", "secret", session=session, sleep=waits.append), waits


def test_an_upload_is_retried_after_a_server_error_or_a_lost_connection(archive):
    session, docapi, waits = _flaky([503, requests.ConnectionError("reset")], [_engine(files=False)])

    assert publish(docapi, _resolved(), archive) == "uploaded"
    assert session.methods().count("PUT") == 3 and waits == [10, 30]


def test_an_upload_fails_once_the_retries_are_used_up(archive):
    session, docapi, waits = _flaky([requests.Timeout("slow")] * 3, [_engine(files=False)])

    with pytest.raises(PublishError, match="Timeout|slow"):
        publish(docapi, _resolved(), archive)
    assert session.methods().count("PUT") == 3


def test_a_client_error_is_not_retried(archive):
    session, docapi, waits = _flaky([403], [_engine(files=False)])

    with pytest.raises(PublishError, match="HTTP 403"):
        publish(docapi, _resolved(), archive)
    assert session.methods().count("PUT") == 1 and waits == []


def _two_engines(tmp_path):
    registry = _registry(tmp_path)
    (registry.root / "other").mkdir()
    (registry.root / "other" / "v1.0.0.yaml").write_text(yaml.safe_dump(
        {"name": "other", "version": "v1.0.0", "description": "Other.",
         "stages": {"page_number": "page_number/demo"}}), encoding="utf-8")
    registry = Registry(registry.root)
    lock(registry, "other", "v1.0.0")
    return registry


@pytest.mark.parametrize("keep_going, started", [(False, ["demo"]), (True, ["demo", "other"])])
def test_a_failed_engine_stops_the_run_unless_keep_going(tmp_path, monkeypatch, capsys, keep_going, started):
    built = _fake_build(monkeypatch)
    registry = _two_engines(tmp_path)
    _, docapi, _ = _flaky([403])

    code = build_all(registry, [("demo", "v1.0.0"), ("other", "v1.0.0")],
                     _args(tmp_path, cleanup=True, keep_going=keep_going), docapi)

    assert code == 1 and [name for name, _ in built] == started
    out = capsys.readouterr().out
    assert "failed: demo v1.0.0" in out and "Run the same command again" in out
    assert ("not started: other v1.0.0" in out) != keep_going
    # The failed engine left nothing behind either.
    assert not (tmp_path / "out" / "demo.v1.0.0").exists()
    assert not (tmp_path / "out" / "demo.v1.0.0.zip").exists()


def test_without_cleanup_a_failed_engine_is_kept_for_the_next_run(tmp_path, monkeypatch):
    _fake_build(monkeypatch)
    registry = _registry(tmp_path)
    _, docapi, _ = _flaky([403])

    assert build_all(registry, [("demo", "v1.0.0")], _args(tmp_path, keep_going=False), docapi) == 1
    assert (tmp_path / "out" / "demo.v1.0.0.zip").exists()
