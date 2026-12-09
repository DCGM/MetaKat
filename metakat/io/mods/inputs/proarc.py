"""A ProArc package (its packageInfo.json) as MODS records.

The package has a `type`, monograph or periodical, and its `objects` in
order, each with a `pid` ("uuid:<uuid>"), a `model` and its MODS record as an
XML string in `metadata`. The model and the package type say what each object
is:

    type        model    element          hierarchy
    monograph   volume   MetakatVolume    monograph, or multipart under a title
    monograph   title    MetakatTitle     multipart
    periodical  title    MetakatTitle     periodical
    periodical  volume   MetakatVolume    periodical
    periodical  unit     MetakatIssue     -

The package carries no parent links. The objects are taken to be in the
order of the scan, each under the nearest object before it one level up - a
title, then its volumes, each volume followed by its issues. Until that is
confirmed by the ProArc side (#36), so is that a `unit` never occurs in a
monograph package: one that does is left out with a warning.

Reading is best effort and never raises: a package that cannot be read must
not stop the batch, which then runs as if none had been supplied. Every pid
must carry a valid UUID and every model must be known, or the whole package
is discarded - a hierarchy with one of its records missing still looks
complete further down the pipeline, where it would be read as a different
structure than the catalogue describes. A record whose MODS cannot be parsed
is the reader's concern: it keeps its identity and place.
"""
import logging
from collections.abc import Mapping
from typing import Any, List, Optional
from uuid import UUID

from metakat.io.mods.record import ModsRecord
from metakat.schemas.base_objects import DocumentType, HierarchyType

logger = logging.getLogger(__name__)

_PID_PREFIX = "uuid:"

# (package type, model) -> (element type, level in the hierarchy). A volume's
# hierarchy depends on whether the package has a title, so it is set apart.
_MODELS = {
    ("monograph", "title"): (DocumentType.TITLE, 0),
    ("monograph", "volume"): (DocumentType.VOLUME, 1),
    ("periodical", "title"): (DocumentType.TITLE, 0),
    ("periodical", "volume"): (DocumentType.VOLUME, 1),
    ("periodical", "unit"): (DocumentType.ISSUE, 2),
}
# Models that may occur but are not read yet (#36): left out, the rest kept.
_SKIPPED_MODELS = {("monograph", "unit")}


def _pid_to_uuid(pid: Any) -> Optional[UUID]:
    if not isinstance(pid, str) or not pid.startswith(_PID_PREFIX):
        return None
    try:
        return UUID(pid[len(_PID_PREFIX):])
    except ValueError:
        return None


def _hierarchy(package_type: str, element_type: DocumentType, has_title: bool) -> Optional[HierarchyType]:
    if element_type == DocumentType.ISSUE:
        return None
    if package_type == "periodical":
        return HierarchyType.PERIODICAL
    if element_type == DocumentType.TITLE or has_title:
        return HierarchyType.MULTIPART
    return HierarchyType.MONOGRAPH


def read_proarc_package(data: Any) -> Optional[List[ModsRecord]]:
    """The records of a decoded ProArc packageInfo.json, in package order.

    None when nothing usable could be read; never raises, never returns an
    empty list.
    """
    if not isinstance(data, Mapping):
        logger.warning("ProArc JSON is not an object but %s; continuing without it", type(data).__name__)
        return None
    package_type = data.get("type")
    objects = data.get("objects")
    if package_type not in ("monograph", "periodical"):
        logger.warning("ProArc JSON has type %r, not monograph or periodical; continuing without it",
                       package_type)
        return None
    if not isinstance(objects, list) or not all(isinstance(item, Mapping) for item in objects):
        logger.warning("ProArc JSON objects are not a list of objects; continuing without it")
        return None

    read = []
    for item in objects:
        pid, model, metadata = item.get("pid"), item.get("model"), item.get("metadata")
        record_id = _pid_to_uuid(pid)
        if record_id is None:
            logger.warning("ProArc object pid %r carries no valid UUID; discarding the whole package "
                           "rather than passing down a hierarchy with a record missing", pid)
            return None
        if (package_type, model) in _SKIPPED_MODELS:
            logger.warning("ProArc object %s has model %r, which a %s package is not read with yet; "
                           "leaving it out", pid, model, package_type)
            continue
        if (package_type, model) not in _MODELS:
            logger.warning("ProArc object %s has model %r, unknown in a %s package; discarding the "
                           "whole package", pid, model, package_type)
            return None
        if not isinstance(metadata, str):
            logger.warning("ProArc object %s has no MODS string in metadata; discarding the whole "
                           "package", pid)
            return None
        read.append((record_id, *_MODELS[(package_type, model)], metadata))

    ids = [record_id for record_id, *_ in read]
    if len(set(ids)) != len(ids):
        logger.warning("ProArc JSON lists one pid more than once; continuing without it")
        return None
    if not read:
        logger.warning("No usable record could be read from the ProArc JSON; continuing without it")
        return None

    has_title = any(element_type == DocumentType.TITLE for _, element_type, _, _ in read)
    records = []
    # The last record seen on each level: a record's parent is the one on the
    # level above it, or failing that the nearest one higher up.
    last_on_level: dict[int, UUID] = {}
    for record_id, element_type, level, metadata in read:
        parent_id = next((last_on_level[upper] for upper in range(level - 1, -1, -1)
                          if upper in last_on_level), None)
        records.append(ModsRecord(
            id=record_id,
            type=element_type,
            hierarchy=_hierarchy(package_type, element_type, has_title),
            parent_id=parent_id,
            mods=metadata,
        ))
        last_on_level[level] = record_id
        for lower in [lower for lower in last_on_level if lower > level]:
            del last_on_level[lower]
    return records
