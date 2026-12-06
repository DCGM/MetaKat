from dataclasses import dataclass, field
from typing import Any

from metakat.common.models import DetectionEvidence


@dataclass(frozen=True)
class ArticleTitleEvidence(DetectionEvidence):
    """A destination title and the article metadata read on the same scan."""

    item: dict[str, Any] = field(default_factory=dict, kw_only=True, compare=False)
    title_index: int = field(default=0, kw_only=True, compare=False)


def objects(value):
    """Object-valued members of a model's optional array."""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def strings(value):
    """A printed value returned as a string or an array of strings."""
    if isinstance(value, str):
        return [value]
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []
