"""The MetaKat version: the release tag the image was built from, or `local`."""
import pytest

from metakat.schemas.base_objects import MetakatApplication, MetakatIO
from metakat.version import LOCAL, metakat_version


@pytest.mark.parametrize("value, expected", [("1.0.0", "1.0.0"), (" 1.2.3\n", "1.2.3"), ("", LOCAL), ("  ", LOCAL)])
def test_the_version_is_app_version_or_local_when_empty(monkeypatch, value, expected):
    monkeypatch.setenv("APP_VERSION", value)
    assert metakat_version() == expected


def test_the_version_is_local_without_app_version(monkeypatch):
    monkeypatch.delenv("APP_VERSION", raising=False)
    assert metakat_version() == "local"


def test_outputs_take_the_version_of_the_metakat_that_runs(monkeypatch):
    monkeypatch.setenv("APP_VERSION", "1.0.0")
    assert MetakatApplication().version == "1.0.0"
    monkeypatch.delenv("APP_VERSION")
    assert MetakatApplication().version == "local"


def test_a_file_keeps_the_version_it_was_written_with(monkeypatch):
    # Reading a MetaKat JSON does not rewrite who wrote it.
    monkeypatch.setenv("APP_VERSION", "2.0.0")
    written = MetakatIO.model_validate({"batch_id": "00000000-0000-4000-8000-000000000000",
                                        "application": {"name": "MetaKat", "version": "1.0.0"}})
    assert written.application.version == "1.0.0"
