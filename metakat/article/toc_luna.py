"""Read a journal issue TOC with Luna using a persistent per-batch failure limit."""
import fcntl
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from metakat.article.models import reviewed_work_title
from metakat.chapter.engines.core.chapter_extraction.engine_vlm import (
    ChapterExtractionEngineVLM, _entry_texts, _own_title,
)
from metakat.common.vlm.client import VLMClient, VLMResponseError

_guard_path = ContextVar("article_toc_guard", default=None)
_TERMINAL_STATUS = {400, 401, 402, 403, 404, 405, 413, 415, 422}


@contextmanager
def paid_toc_run(path):
    """Use one persistent guard for all workers processing the same run."""
    token = _guard_path.set(path)
    try:
        yield
    finally:
        _guard_path.reset(token)


class ArticleExtractionEngineLuna(ChapterExtractionEngineVLM):
    resources = Path(__file__).with_name("resources")

    def __init__(self, config, *, client=None):
        super().__init__(config, client=client)
        if self.local is not None or self.vlm_config.api != "completions":
            raise ValueError("The article Luna stage requires a remote Chat Completions endpoint")
        self.vlm_config = replace(self.vlm_config, max_attempts=1)

    @staticmethod
    def _entry_texts(entry):
        texts = _entry_texts(entry)
        title, _ = reviewed_work_title(entry)
        if title and not _own_title(entry):
            texts["reviewedWorkTitle"] = title
        return texts

    @staticmethod
    def _entry_fields(index, entry, evidence):
        title, lang = reviewed_work_title(entry)
        if title and not _own_title(entry):
            return {"alignment_fallback_toc_page": evidence(index, "reviewedWorkTitle", title, lang=lang)}
        return {}

    @contextmanager
    def guard_for_run(self, batch_dir):
        with paid_toc_run(_guard_path.get() or batch_dir / ".article-luna-openrouter.json"):
            yield

    @contextmanager
    def _model(self):
        if urlsplit(self.vlm_config.api_url).hostname != "openrouter.ai":
            yield VLMClient(self.vlm_config, self._client, require_complete=True)
            return
        path = _guard_path.get()
        if path is None:
            raise RuntimeError("The article Luna stage needs a batch directory for its OpenRouter failure guard")
        yield GuardedLunaClient(self.vlm_config, self._client, path)


class GuardedLunaClient(VLMClient):
    def __init__(self, config, client, path):
        super().__init__(config, client, require_complete=True)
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
                raise RuntimeError("OpenRouter article TOC run is blocked after failed requests")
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
