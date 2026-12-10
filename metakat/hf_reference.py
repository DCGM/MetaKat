"""Model files on the Hugging Face Hub, named in an engine configuration.

A path setting of an engine configuration (a key ending in `_path`, `_dir`,
`_paths` or `_dirs`) may name a place in a Hugging Face repository instead of
a local path:

    hf://<owner>/<repo>@<revision>[/<path in the repository>]

The revision is required: a tag or a commit, never a branch, so the files a
reference names do not change. Resolving the configuration downloads the files
into the standard Hugging Face cache (`HF_HOME`) and replaces the reference
with their local path there. Files already in the cache are not downloaded
again, so engines that use one model share one copy of it.

- A `_dir` setting gets the folder the reference names, with its subfolders,
  or the whole repository when the reference names no path.
- A `_path` setting gets the file the reference names. The folder that holds
  it, with its subfolders, comes along: a model's file often names other files
  beside it by relative path, as a PERO OCR configuration names its checkpoint.
"""
from __future__ import annotations

import functools
import posixpath
from dataclasses import dataclass
from pathlib import Path

HF_PREFIX = "hf://"


@dataclass(frozen=True)
class HFReference:
    repo: str          # <owner>/<repo>
    revision: str      # a tag or a commit
    path: str          # in the repository; "" for the whole repository

    def __str__(self) -> str:
        return f"{HF_PREFIX}{self.repo}@{self.revision}" + (f"/{self.path}" if self.path else "")


def is_hf_reference(value: object) -> bool:
    return isinstance(value, str) and value.startswith(HF_PREFIX)


def parse_hf_reference(value: str) -> HFReference:
    """The parts of `hf://<owner>/<repo>@<revision>[/<path>]`; ValueError when malformed."""
    if not is_hf_reference(value):
        raise ValueError(f"{value!r} is not an {HF_PREFIX} reference")
    repo, separator, rest = value[len(HF_PREFIX):].partition("@")
    if not separator:
        raise ValueError(f"{value!r} needs a revision: {HF_PREFIX}<owner>/<repo>@<tag or commit>[/<path>]")
    owner, slash, name = repo.partition("/")
    if not slash or not owner or not name or "/" in name:
        raise ValueError(f"{value!r} must name the repository as <owner>/<repo>")
    # A tag or commit holds no slash, so the first one after @ ends it.
    revision, _, path = rest.partition("/")
    if not revision:
        raise ValueError(f"{value!r} has an empty revision")
    if path and any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError(f"{value!r} has an invalid path in the repository")
    return HFReference(repo, revision, path)


def download_hf_reference(value: str, *, directory: bool) -> Path:
    """Download what the reference `value` names into the Hugging Face cache; its local path.

    `directory` says the setting is a folder (`_dir`) rather than a file (`_path`).
    """
    reference = parse_hf_reference(value)
    if not directory and not reference.path:
        raise ValueError(f"{value!r} names a whole repository, but the setting takes a file")
    folder = reference.path if directory else posixpath.dirname(reference.path)
    root = _snapshot(reference.repo, reference.revision, folder)
    target = root / reference.path if reference.path else root
    if not (target.is_dir() if directory else target.is_file()):
        # The cached snapshot may have lost files since: download once more.
        _snapshot.cache_clear()
        root = _snapshot(reference.repo, reference.revision, folder)
        target = root / reference.path if reference.path else root
    if not (target.is_dir() if directory else target.is_file()):
        kind = "folder" if directory else "file"
        raise FileNotFoundError(f"{value}: no such {kind} in {reference.repo} at {reference.revision}")
    return target


@functools.lru_cache(maxsize=None)
def _snapshot(repo: str, revision: str, folder: str) -> Path:
    """The local snapshot of `repo` at `revision` holding `folder` ("" for all of it).

    Kept for the life of the process, so a long-running worker asks the Hub
    once per model, not once per job.
    """
    from huggingface_hub import snapshot_download

    patterns = [f"{folder}/*"] if folder else None
    return Path(snapshot_download(repo, revision=revision, allow_patterns=patterns))
