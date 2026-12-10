"""Publish built engine bundles to a DocAPI instance.

An engine version is created in DocAPI from its descriptor (`<name>.<version>.engine.json`),
then its ZIP is uploaded; an engine whose models come from Hugging Face has no
ZIP and is only created. A new version is created inactive and not default:
activating a version deactivates the other versions of its name, which is the
deployment's decision; `activate` does it on request. Pipeline engines are
created public (users choose them); the shared OCR is not, as the workers look
it up among the private engines.

A version DocAPI already has is never changed: one with a different
description or definition is an error, one whose files are uploaded is left
as it is.

The ZIP is streamed, never read into memory: bundles with a vision-language
model are many gigabytes.

A request that can be repeated (a lookup, an upload, activating) is retried
after a lost connection, a timeout or a server error (5xx), RETRY_DELAYS apart;
a client error (4xx) fails at once. Uploading the files again replaces them.

DocAPI's routes (management key, `X-API-Key`):
    GET   /v1/engines?name=&version=&show_definition=true
    POST  /v1/admin/engines
    PUT   /v1/admin/engines/{name}/{version}/files    (multipart, field `file`)
    PATCH /v1/admin/engines/{name}/{version}
"""
from __future__ import annotations

import io
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from metakat.engine_registry.registry import OCR, Resolved

logger = logging.getLogger(__name__)

# Seconds to wait before each retry of a request that failed for a reason that may pass.
RETRY_DELAYS = (10, 30)

# Seconds to connect, and to wait for a response: DocAPI answers an upload
# only once it has stored and checked the whole archive.
TIMEOUT = (10, 3600)

UPLOADED = "uploaded"     # DocAPI has the version and its files
# What DocAPI holds of an engine's config.
CONFIG_FIELDS = ("description", "definition")
CREATED = "created"       # DocAPI has the version, without files


class PublishError(RuntimeError):
    pass


class DocAPI:
    def __init__(self, url: str, api_key: str, session: Any = None, *, retry_delays=RETRY_DELAYS,
                 sleep=time.sleep):
        if not url:
            raise PublishError("The DocAPI URL is required to upload")
        if not api_key:
            raise PublishError("A DocAPI management API key is required to upload")
        if session is None:
            import requests
            session = requests.Session()
        self.url = url.rstrip("/")
        self.session = session
        self.retry_delays = tuple(retry_delays)
        self.sleep = sleep
        self.session.headers.update({"X-API-Key": api_key})

    # ------------------------------------------------------------- reading
    def find(self, name: str, version: str) -> Optional[Dict[str, Any]]:
        """The engine `name version` as DocAPI has it, with its definition, or None."""
        response = self._repeatable(f"Looking up {name} {version}", lambda: self.session.get(
            f"{self.url}/v1/engines", timeout=TIMEOUT,
            params={"name": name, "version": version, "show_definition": "true"}))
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
                raise PublishError(f"DocAPI has {name} {version} with another {field}: a released version "
                                   "must not change; register a new version instead")
        return UPLOADED if engine.get("files_updated") else CREATED

    # ------------------------------------------------------------- writing
    def create(self, descriptor: Mapping[str, Any], public: bool) -> None:
        body = {**{key: descriptor[key] for key in ("name", "version", "description", "definition")},
                "active": False, "default": False, "public": public}
        response = self.session.post(f"{self.url}/v1/admin/engines", json=body, timeout=TIMEOUT)
        _require_ok(response, f"Creating {descriptor['name']} {descriptor['version']}")

    def upload_files(self, name: str, version: str, archive: Path) -> None:
        def put():
            body = _MultipartFile(Path(archive), field="file")    # a new one for each attempt
            try:
                return self.session.put(f"{self.url}/v1/admin/engines/{name}/{version}/files", data=body,
                                        headers={"Content-Type": body.content_type}, timeout=TIMEOUT)
            finally:
                body.close()

        response = self._repeatable(f"Uploading the files of {name} {version}", put)
        _require_ok(response, f"Uploading the files of {name} {version}")

    def activate(self, name: str, version: str) -> bool:
        """Activate `name version` unless it is active; whether it was activated now."""
        engine = self.find(name, version)
        if engine is not None and engine.get("active"):
            return False
        response = self._repeatable(f"Activating {name} {version}", lambda: self.session.patch(
            f"{self.url}/v1/admin/engines/{name}/{version}", json={"active": True}, timeout=TIMEOUT))
        _require_ok(response, f"Activating {name} {version}")
        return True


    def _repeatable(self, action: str, send):
        """`send()`, again after each of retry_delays when it fails for a reason that may pass.
        Only for requests that do the same when repeated."""
        import requests

        for attempt, delay in enumerate((*self.retry_delays, None), start=1):
            try:
                response = send()
                reason = f"HTTP {response.status_code}" if response.status_code >= 500 else None
            except (requests.ConnectionError, requests.Timeout) as error:
                if delay is None:
                    raise PublishError(f"{action} failed: {error}") from error
                response, reason = None, type(error).__name__
            if reason is None or delay is None:
                return response
            logger.warning("%s failed (%s, attempt %d), retrying in %d s", action, reason, attempt, delay)
            self.sleep(delay)


def publish(docapi: DocAPI, resolved: Resolved, archive: Optional[Path], *, activate: bool = False) -> str:
    """Create the engine in DocAPI unless it has it, and upload `archive`. Returns what was done.

    Without an archive (its models come from Hugging Face) the engine is
    created without files: its definition is all DocAPI holds of it.
    """
    descriptor = resolved.descriptor()
    name, version = descriptor["name"], descriptor["version"]
    state = docapi.state(descriptor)
    if archive is None:
        if state is None:
            docapi.create(descriptor, public=resolved.kind != OCR)
            done = "created without files (models from Hugging Face)"
        else:
            done = "already in DocAPI"
    elif state == UPLOADED:
        done = "already uploaded"
    else:
        if state is None:
            docapi.create(descriptor, public=resolved.kind != OCR)
        docapi.upload_files(name, version, archive)
        done = "uploaded"
    if activate:
        done += ", activated" if docapi.activate(name, version) else ", already active"
    return done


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
