"""Publish built engine bundles to a DocAPI instance.

An engine version is created in DocAPI from its descriptor (`<name>.<version>.engine.json`),
then its ZIP is uploaded. A new version is created inactive and not default:
activating a version deactivates the other versions of its name, which is the
deployment's decision; `activate` does it on request. Pipeline engines are
created public (users choose them); the shared OCR is not, as the workers look
it up among the private engines.

A version DocAPI already has is never changed: one with a different
description or definition is an error, one whose files are uploaded is left
as it is.

The ZIP is streamed, never read into memory: bundles with a vision-language
model are many gigabytes.

DocAPI's routes (management key, `X-API-Key`):
    GET   /v1/engines?name=&version=&show_definition=true
    POST  /v1/admin/engines
    PUT   /v1/admin/engines/{name}/{version}/files    (multipart, field `file`)
    PATCH /v1/admin/engines/{name}/{version}
"""
from __future__ import annotations

import io
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from metakat.engine_registry.registry import OCR, Resolved

# Seconds to connect, and to wait for a response: DocAPI answers an upload
# only once it has stored and checked the whole archive.
TIMEOUT = (10, 3600)

UPLOADED = "uploaded"     # DocAPI has the version and its files
# What DocAPI holds of an engine's config, and `update` changes.
CONFIG_FIELDS = ("description", "definition")
CREATED = "created"       # DocAPI has the version, without files


class PublishError(RuntimeError):
    pass


class DocAPI:
    def __init__(self, url: str, api_key: str, session: Any = None):
        if not url:
            raise PublishError("The DocAPI URL is required to upload")
        if not api_key:
            raise PublishError("A DocAPI management API key is required to upload")
        if session is None:
            import requests
            session = requests.Session()
        self.url = url.rstrip("/")
        self.session = session
        self.session.headers.update({"X-API-Key": api_key})

    # ------------------------------------------------------------- reading
    def find(self, name: str, version: str) -> Optional[Dict[str, Any]]:
        """The engine `name version` as DocAPI has it, with its definition, or None."""
        response = self.session.get(f"{self.url}/v1/engines", timeout=TIMEOUT,
                                    params={"name": name, "version": version, "show_definition": "true"})
        _require_ok(response, f"Looking up {name} {version}")
        engines = [engine for engine in response.json().get("data") or []
                   if engine.get("name") == name and engine.get("version") == version]
        return engines[0] if engines else None

    def state(self, descriptor: Mapping[str, Any]) -> Optional[str]:
        """UPLOADED, CREATED or None (DocAPI does not have it). An error when DocAPI
        has this name and version with another description or definition."""
        name, version = descriptor["name"], descriptor["version"]
        engine = self.find(name, version)
        if engine is None:
            return None
        for field in CONFIG_FIELDS:
            if engine.get(field) != descriptor[field]:
                raise PublishError(f"DocAPI has {name} {version} with another {field}: `update` applies a "
                                   "changed config; a version with other files must be a new version")
        return UPLOADED if engine.get("files_updated") else CREATED

    # ------------------------------------------------------------- writing
    def create(self, descriptor: Mapping[str, Any], public: bool) -> None:
        body = {**{key: descriptor[key] for key in ("name", "version", "description", "definition")},
                "active": False, "default": False, "public": public}
        response = self.session.post(f"{self.url}/v1/admin/engines", json=body, timeout=TIMEOUT)
        _require_ok(response, f"Creating {descriptor['name']} {descriptor['version']}")

    def upload_files(self, name: str, version: str, archive: Path) -> None:
        body = _MultipartFile(Path(archive), field="file")
        try:
            response = self.session.put(f"{self.url}/v1/admin/engines/{name}/{version}/files", data=body,
                                        headers={"Content-Type": body.content_type}, timeout=TIMEOUT)
        finally:
            body.close()
        _require_ok(response, f"Uploading the files of {name} {version}")

    def update_config(self, name: str, version: str, config: Mapping[str, Any]) -> None:
        response = self.session.patch(f"{self.url}/v1/admin/engines/{name}/{version}", json=dict(config),
                                      timeout=TIMEOUT)
        _require_ok(response, f"Updating the config of {name} {version}")

    def activate(self, name: str, version: str) -> None:
        response = self.session.patch(f"{self.url}/v1/admin/engines/{name}/{version}", json={"active": True},
                                      timeout=TIMEOUT)
        _require_ok(response, f"Activating {name} {version}")


def publish(docapi: DocAPI, resolved: Resolved, archive: Path, *, activate: bool = False) -> str:
    """Create the engine in DocAPI unless it has it, and upload `archive`. Returns what was done."""
    descriptor = resolved.descriptor()
    name, version = descriptor["name"], descriptor["version"]
    state = docapi.state(descriptor)
    if state == UPLOADED:
        done = "already uploaded"
    else:
        if state is None:
            docapi.create(descriptor, public=resolved.kind != OCR)
        docapi.upload_files(name, version, archive)
        done = "uploaded"
    if activate:
        docapi.activate(name, version)
        done += ", activated"
    return done


def update(docapi: DocAPI, resolved: Resolved) -> str:
    """Bring the config DocAPI holds for `resolved` up to date. Returns what was done."""
    descriptor = resolved.descriptor()
    name, version = descriptor["name"], descriptor["version"]
    engine = docapi.find(name, version)
    if engine is None:
        return "not in DocAPI, skipped"
    stale = {field: descriptor[field] for field in CONFIG_FIELDS if engine.get(field) != descriptor[field]}
    if not stale:
        return "up to date"
    if resolved.kind == OCR and "definition" in stale:
        # The workers read the shared OCR's config from its archive, not from DocAPI.
        raise PublishError(f"{name} {version}: the shared OCR's config is in its archive; build it and upload "
                           "the archive again (PUT the files) instead")
    docapi.update_config(name, version, stale)
    return f"updated {', '.join(stale)}"


def read_api_key(path: Optional[Path] = None) -> str:
    """The management key: from the file given, else DOCAPI_API_KEY. Never a command-line value,
    which other users of the machine can read."""
    if path is not None:
        return Path(path).read_text(encoding="utf-8").strip()
    return os.environ.get("DOCAPI_API_KEY", "").strip()


def _require_ok(response: Any, action: str) -> None:
    if not 200 <= response.status_code < 300:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text[:500]
        raise PublishError(f"{action} failed: HTTP {response.status_code}: {detail}")


class _MultipartFile:
    """A multipart/form-data body holding one file, read from disk as it is sent.
    Its length is known, so it is sent with a Content-Length. Not an io class:
    requests measures one by seeking, which this body cannot do."""

    def __init__(self, path: Path, field: str):
        boundary = uuid.uuid4().hex
        self.content_type = f"multipart/form-data; boundary={boundary}"
        head = (f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field}"; filename="{path.name}"\r\n'
                "Content-Type: application/zip\r\n\r\n").encode()
        tail = f"\r\n--{boundary}--\r\n".encode()
        self._file = path.open("rb")
        self._parts = [io.BytesIO(head), self._file, io.BytesIO(tail)]
        self._length = len(head) + path.stat().st_size + len(tail)

    def __len__(self) -> int:
        return self._length

    def read(self, size: int = -1) -> bytes:
        chunks = []
        while self._parts and (size < 0 or size > 0):
            chunk = self._parts[0].read(size)
            if not chunk:
                self._parts.pop(0)
                continue
            chunks.append(chunk)
            if size > 0:
                size -= len(chunk)
        return b"".join(chunks)

    def close(self) -> None:
        self._file.close()
