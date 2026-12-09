"""Reading and writing the MetaKat JSON: MetakatIO as JSON, in one place.

The format is the pydantic model itself (metakat/schemas/base_objects.py);
nothing here adds to it. What lives here is the one way the pipeline, the
exporters and the tools turn it into JSON and back, so that every one of them
reads and writes it the same way.
"""
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Union

from metakat.schemas.base_objects import MetakatIO


def load_metakat_io(data: Mapping[str, Any]) -> MetakatIO:
    """A MetakatIO from a decoded MetaKat JSON object."""
    return MetakatIO.model_validate(data)


def read_metakat_io(path: Union[str, Path]) -> MetakatIO:
    """A MetakatIO from a MetaKat JSON file."""
    return MetakatIO.model_validate_json(Path(path).read_text(encoding="utf-8"))


def dump_metakat_io(metakat_io: MetakatIO) -> dict[str, Any]:
    """The MetaKat JSON object of `metakat_io`, ready for json.dump."""
    return metakat_io.model_dump(mode="json")


def write_metakat_io(metakat_io: MetakatIO, path: Union[str, Path]) -> None:
    """Write `metakat_io` to `path` as MetaKat JSON."""
    with open(path, "w", encoding="utf-8") as target:
        json.dump(dump_metakat_io(metakat_io), target, indent=4, ensure_ascii=False)


def check_round_trip(metakat_io: MetakatIO) -> None:
    """Raise unless `metakat_io` survives being written as JSON and read back.

    The engines mutate the model in place, which pydantic does not validate
    (list.append, for one), so only reading the written JSON back proves that
    what is about to be saved is a valid MetaKat JSON.
    """
    MetakatIO.model_validate_json(json.dumps(dump_metakat_io(metakat_io)))
