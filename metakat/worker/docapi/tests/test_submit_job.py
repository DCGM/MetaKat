"""submit_job: a batch directory becomes one DocAPI job with the worker's metadata envelope."""
import json
import sys
import types
from pathlib import Path

import pytest

from metakat.worker.docapi import submit_job
from metakat.worker.docapi.metakat_worker import METADATA_KEYS


def touch(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_images_and_alto_side_by_side(tmp_path):
    touch(tmp_path / "p1.jpg"), touch(tmp_path / "p1.xml")
    assert submit_job.batch_dirs(tmp_path) == (tmp_path, tmp_path)


def test_images_and_alto_in_their_own_directories(tmp_path):
    touch(tmp_path / "images" / "p1.jpg"), touch(tmp_path / "alto" / "p1.xml")
    assert submit_job.batch_dirs(tmp_path) == (tmp_path / "images", tmp_path / "alto")


def test_a_batch_without_alto_sends_none(tmp_path):
    touch(tmp_path / "images" / "p1.jpg")
    assert submit_job.batch_dirs(tmp_path) == (tmp_path / "images", None)


def test_the_metadata_is_the_envelope_the_worker_reads(tmp_path):
    touch(tmp_path / "metakat.json", '{"batch_id": "b"}')
    touch(tmp_path / "packageInfo.json", '{"type": "monograph"}')
    override = touch(tmp_path / "override.json", '{"ocr": {"batch_size": 1}}')
    envelope = submit_job.metadata(tmp_path, override)
    assert envelope == {"metakat_json": {"batch_id": "b"}, "proarc_json": {"type": "monograph"},
                        "engine_config_override": {"ocr": {"batch_size": 1}}}
    assert set(envelope) <= set(METADATA_KEYS)


def test_no_metadata_files_send_no_metadata(tmp_path):
    assert submit_job.metadata(tmp_path) is None


def test_a_missing_override_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        submit_job.metadata(tmp_path, tmp_path / "missing.json")


@pytest.fixture
def client(monkeypatch):
    """A fake DocAPI client recording the job it was asked to run."""
    calls = {}

    class Client:
        def __init__(self, api_url, connector, polling_interval):
            calls.update(api_url=api_url, key=connector.key)

        def run_job_pipeline(self, **job):
            calls["job"] = job
            calls["meta"] = json.loads(Path(job["meta_file"]).read_text()) if job["meta_file"] else None
            return types.SimpleNamespace(id="job-1")

    monkeypatch.setitem(sys.modules, "doc_client.dummy_client", types.SimpleNamespace(DummyClient=Client))
    monkeypatch.setitem(sys.modules, "doc_api.connector",
                        types.SimpleNamespace(Connector=lambda api_key: types.SimpleNamespace(key=api_key)))
    monkeypatch.delenv("DOCAPI_URL", raising=False)
    monkeypatch.delenv("DOCAPI_API_KEY", raising=False)
    return calls


def test_submits_the_batch_with_the_key_from_a_file(tmp_path, client, capsys):
    touch(tmp_path / "batch" / "images" / "p1.jpg"), touch(tmp_path / "batch" / "alto" / "p1.xml")
    touch(tmp_path / "batch" / "packageInfo.json", '{"type": "monograph"}')
    key = touch(tmp_path / "key", "metakat.secret\n")
    code = submit_job.main([str(tmp_path / "batch"), "--engine", "monograph", "--api-url", "https://example.org",
                            "--api-key-file", str(key), "--result-dir", str(tmp_path / "out")])
    assert code == 0 and capsys.readouterr().out == "job-1\n"
    assert (client["api_url"], client["key"]) == ("https://example.org", "metakat.secret")
    assert client["job"]["engine_name"] == "monograph"
    assert client["job"]["images_dir"] == str(tmp_path / "batch" / "images")
    assert client["job"]["alto_dir"] == str(tmp_path / "batch" / "alto")
    assert client["job"]["result_dir"] == str(tmp_path / "out")
    assert client["meta"] == {"proarc_json": {"type": "monograph"}}


def test_url_and_key_come_from_the_environment(tmp_path, client, monkeypatch):
    touch(tmp_path / "p1.jpg")
    monkeypatch.setenv("DOCAPI_URL", "https://example.org")
    monkeypatch.setenv("DOCAPI_API_KEY", "metakat.secret")
    assert submit_job.main([str(tmp_path)]) == 0
    assert client["key"] == "metakat.secret"
    assert client["job"]["alto_dir"] is None and client["job"]["result_dir"] is None and client["meta"] is None


def test_without_a_key_nothing_is_submitted(tmp_path, client):
    touch(tmp_path / "p1.jpg")
    assert submit_job.main([str(tmp_path), "--api-url", "https://example.org"]) == 2
    assert "job" not in client
