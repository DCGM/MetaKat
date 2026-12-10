"""Container contracts that do not need credentials or a running API."""
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

DOCKER = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_version", DOCKER / "check_version.py")
version_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(version_module)


def test_env_template_documents_all_worker_settings():
    from metakat.worker.docapi.config import Config

    template = (DOCKER / "worker.env.example").read_text()
    names = set(re.findall(r"^(?:# )?([A-Z][A-Z_0-9]*)=", template, re.MULTILINE))
    # Authentication is mounted by Compose, rather than configured twice.
    assert set(Config.setting_names()) - names == {"WORKER_KEY", "WORKER_KEY_FILE"}
    active = set(re.findall(r"^([A-Z][A-Z_0-9]*)=", template, re.MULTILINE))
    assert active == {"WORKER_IMAGE", "API_URL", "WORKER_DATA_DIR", "WORKER_KEY_PATH"}


@pytest.mark.parametrize("tag, version", [("v1.0.0", "1.0.0"), ("v0.1.0", "0.1.0"), ("v12.3.45", "12.3.45")])
def test_a_release_tag_is_the_version(tag, version):
    assert version_module.check_version(tag) == version


@pytest.mark.parametrize("tag", ["1.0.0", "v1.0", "v1.0.0rc1", "v01.0.0", "v1.0.0-local", "release-1.0.0", ""])
def test_anything_else_is_not_a_release_tag(tag):
    with pytest.raises(ValueError):
        version_module.check_version(tag)


@pytest.mark.parametrize("environment, expected", [
    ({"APP_VERSION": "1.0.0"}, "metakat 1.0.0 (abc1234)"),
    ({"APP_VERSION": ""}, "metakat local (abc1234)"),
    ({}, "metakat local (abc1234)"),
])
def test_version_prints_the_release_version_or_local(environment, expected):
    env = {key: value for key, value in os.environ.items() if key != "APP_VERSION"}
    # The metakat of this checkout, not whichever one the environment has installed.
    env["PYTHONPATH"] = str(DOCKER.parents[3])
    result = subprocess.run([sys.executable, str(DOCKER / "entrypoint.py"), "--version"],
                            env=env | {"APP_GIT_COMMIT": "abc1234"} | environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(expected + ", docapi ")


def run_entrypoint(args, **environment):
    env = {k: v for k, v in os.environ.items()
           if k not in {"OPENROUTER_API_KEY", "OPENROUTER_API_KEY_FILE"}}
    return subprocess.run([sys.executable, str(DOCKER / "entrypoint.py"), *args],
                          env=env | environment, capture_output=True, text=True)


def test_secret_file_is_read_only_at_runtime(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text(" dummy-\n key \t")
    result = run_entrypoint([sys.executable, "-c",
                            "import os; assert os.environ['OPENROUTER_API_KEY'] == 'dummy-key'"],
                            OPENROUTER_API_KEY_FILE=str(secret))
    assert result.returncode == 0
    assert not result.stdout and not result.stderr


@pytest.mark.parametrize("mode", ["missing", "empty", "conflict"])
def test_invalid_secret_stops_before_command(tmp_path, mode):
    secret = tmp_path / "secret"
    if mode != "missing":
        secret.write_text("" if mode == "empty" else "dummy-secret")
    env = {"OPENROUTER_API_KEY_FILE": str(secret)}
    if mode == "conflict":
        env["OPENROUTER_API_KEY"] = "dummy-env-secret"
    result = run_entrypoint([sys.executable, "-c", "raise RuntimeError('command ran')"], **env)
    assert result.returncode != 0
    assert "command ran" not in result.stderr
    assert "dummy" not in result.stderr


def test_command_exit_status_is_preserved():
    assert run_entrypoint([sys.executable, "-c", "raise SystemExit(17)"]).returncode == 17
