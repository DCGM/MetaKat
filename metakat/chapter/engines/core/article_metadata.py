from dataclasses import dataclass, field
from typing import Any

from metakat.common.models import DetectionEvidence


@dataclass(frozen=True)
class ArticleTitleEvidence(DetectionEvidence):
    """A destination alignment title and the metadata read on the same scan."""

    item: dict[str, Any] = field(default_factory=dict, kw_only=True, compare=False)
    # None when the alignment title comes from a reviewed work.
    title_index: int | None = field(default=0, kw_only=True, compare=False)


def objects(value):
    """Object-valued members of a model's optional array."""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def reviewed_work_title(item):
    for work in objects(item.get("reviewedWorks")):
        for info in objects(work.get("titleInfo")):
            title = info.get("title")
            if isinstance(title, str) and title.strip():
                title = title.strip()
                subtitle = info.get("subTitle")
                if isinstance(subtitle, str) and subtitle.strip():
                    title = f"{title}: {subtitle.strip()}"
                return title, info.get("lang")
    return None, None


def strings(value):
    """A printed value returned as a string or an array of strings."""
    if isinstance(value, str):
        return [value]
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []
