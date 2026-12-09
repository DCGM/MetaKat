"""A MODS record of one bibliographic unit, placed in the hierarchy.

What every input of catalogue records hands the MODS reader. An input knows
its own format - a ProArc package, later a directory of MODS files - and
works out from it which unit each record describes and where that unit sits;
the reader knows only MODS. So nothing here is specific to any one input.
"""
from dataclasses import dataclass
from typing import Optional
from uuid import UUID

from metakat.schemas.base_objects import DocumentType, HierarchyType, MetakatSource


@dataclass(frozen=True)
class ModsRecord:
    """One unit as a catalogue describes it.

    `id` becomes the element's id and must come out of MetaKat unchanged: it is
    how the consumer maps the result back to its own records. `type` is the
    element type (title, volume, issue or supplement), `hierarchy` the
    element's hierarchy where its type has one, and `parent_id` the id of the
    record one level up, None at the top. `mods` is the record's MODS XML.
    `source` is who the record comes from, as the input names it: every value
    read from the record names it as its source. None when the input cannot
    tell.
    """

    id: UUID
    type: DocumentType
    hierarchy: Optional[HierarchyType]
    parent_id: Optional[UUID]
    mods: str
    source: Optional[MetakatSource] = None
