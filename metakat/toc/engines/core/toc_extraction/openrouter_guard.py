"""Persistent OpenRouter failure guard for TOC extraction."""
import fcntl
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from metakat.common.vlm.client import VLMClient, VLMResponseError

_guard_path = ContextVar("toc_guard", default=None)
_TERMINAL_STATUS = {400, 401, 402, 403, 404, 405, 413, 415, 422}


@contextmanager
def paid_toc_run(path):
    """Use one persistent guard for all workers processing the same run."""
    token = _guard_path.set(path)
    try:
        yield
    finally:
        _guard_path.reset(token)


def openrouter_toc_client(config, client, batch_dir):
    path = _guard_path.get()
    if path is None:
        legacy = batch_dir / ".article-luna-openrouter.json"
        path = legacy if legacy.exists() else batch_dir / ".toc-openrouter.json"
    return GuardedOpenRouterClient(config, client, path)


class GuardedOpenRouterClient(VLMClient):
    def __init__(self, config, client, path):
        super().__init__(replace(config, max_attempts=1), client, require_complete=True)
        self.path = path

    def request(self, *args, **kwargs):
        # Hold the lock through the request so another worker cannot submit
        # after a terminal response and before its failure has been recorded.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = json.loads(self.path.read_text()) if self.path.exists() else {}
            failures = state.get(self.config.model, [])
            if len(failures) >= 2 or any(event["terminal"] for event in failures):
                raise RuntimeError("OpenRouter TOC run is blocked after failed requests")
            try:
                return super().request(*args, **kwargs)
            except Exception as error:
                terminal = (getattr(error, "status_code", None) in _TERMINAL_STATUS
                            or getattr(error, "terminal", False)
                            or isinstance(error, ValueError))
                report = getattr(error, "report", None) if isinstance(error, VLMResponseError) else None
                failures.append({"error": type(error).__name__, "terminal": terminal,
                                 "usage": None if report is None else report.describe()})
                state[self.config.model] = failures
                with NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as output:
                    json.dump(state, output)
                Path(output.name).replace(self.path)
                raise
