"""Export a MetakatIO as MODS 3.8: one record per title, volume, issue,
supplement, chapter, article and page, each in <uuid>.xml.

Only the content of each unit goes to MODS. How units nest stays in the
MetaKat JSON; a record names its unit by <identifier type="uuid"> and nothing
else.

What goes where
    * Values go to plain MODS, with the NDK DMF's element for each field.
    * How each value was obtained goes to <extension type="metakatProvenance">
      in the MetaKat provenance namespace: one assertion per MODS value, one
      event per reading of it. provenance=False writes plain MODS only.

Containers are decided only by groups. The code that creates values groups
what it knows belongs together; a group becomes one container here, and every
ungrouped value its own container. Nothing is paired or merged by this module,
so an ungrouped start of a page run is written without an end.

An internal part's opening-page title is primary; its TOC title is written
in a separate alternative titleInfo, each with its own provenance. Parallel
titles remain translated. Other repeated readings may back a selected value
in provenance.

    python -m metakat.io_exporters.mods_exporter --metakat-json metakat.json \\
        --output-dir mods [--overview metakat.mods.txt] [--no-provenance]
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence
from uuid import UUID

from metakat.schemas.base_objects import (
    DocumentType,
    GroupType,
    HierarchyType,
    MetakatElement,
    MetakatIO,
    MetakatPage,
    Value,
)

logger = logging.getLogger(__name__)

MODS_NS = "http://www.loc.gov/mods/v3"
PROVENANCE_NS = "https://github.com/DCGM/MetaKat/ns/provenance/1.0"
XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"
MODS_SCHEMA_LOCATION = "http://www.loc.gov/mods/v3 http://www.loc.gov/standards/mods/v3/mods-3-8.xsd"
ET.register_namespace("mods", MODS_NS)
ET.register_namespace("mkp", PROVENANCE_NS)
ET.register_namespace("xsi", XSI_NS)

UNIT_TYPES = (
    DocumentType.TITLE.value,
    DocumentType.VOLUME.value,
    DocumentType.ISSUE.value,
    DocumentType.SUPPLEMENT.value,
    DocumentType.CHAPTER.value,
    DocumentType.ARTICLE.value,
)
INTERNAL_PART_TYPES = (DocumentType.CHAPTER.value, DocumentType.ARTICLE.value)

# MARC relator codes, as Czech catalogue records use them. Which MetaKat
# field a name came from stays in provenance.
ROLE_CODES = {
    "author": "aut",
    "illustrator": "ill",
    "photographer": "pht",
    "translator": "trl",
    "editor": "edt",
    "composer": "cmp",
    "reviewer": "rev",
    "issuingBody": "isb",
    "contributor": "ctb",
    "other": "oth",
}
AGENT_FIELDS = (*ROLE_CODES, "termsOfAddress", "nameDate", "nameDescription", "affiliation")
# An internal part's agents read in its TOC entry: the same fields with the
# suffix TocPage.
TOC_AGENT_FIELDS = tuple(f"{field_name}TocPage" for field_name in AGENT_FIELDS)
ROLE_CODES |= {f"{field_name}TocPage": code for field_name, code in ROLE_CODES.items()}
ROLE_CODES["reviewedWorkAuthor"] = "aut"
ROLE_CODES["reviewedWorkAuthorTocPage"] = "aut"
ROLE_CODES["seriesEditor"] = "edt"
_AFFILIATION_FIELDS = ("affiliation", "affiliationTocPage")
_TERMS_FIELDS = ("termsOfAddress", "termsOfAddressTocPage")
_DATE_FIELDS = ("nameDate", "nameDateTocPage")
_DESCRIPTION_FIELDS = ("nameDescription", "nameDescriptionTocPage")
# What a <name> holds besides the names in their roles.
_NAME_DETAIL_FIELDS = (*_TERMS_FIELDS, *_DATE_FIELDS, *_AFFILIATION_FIELDS, *_DESCRIPTION_FIELDS)

def _m(tag: str) -> str:
    return f"{{{MODS_NS}}}{tag}"


def _p(tag: str) -> str:
    return f"{{{PROVENANCE_NS}}}{tag}"


@dataclass
class _Assertion:
    target: Optional[str]
    property: str
    index: int
    values: list  # [(Value, field)], the first is the one written to MODS


@dataclass
class _Classification:
    target: str
    property: str
    field: str
    label: str
    confidence: float
    event_id: str
    page_ref: Optional[UUID]


@dataclass
class _Record:
    """Builds one MODS record and the provenance of its values."""

    element: MetakatElement
    metakat_io: MetakatIO
    root: ET.Element
    counters: dict = field(default_factory=dict)
    assertions: list = field(default_factory=list)
    classifications: list = field(default_factory=list)
    # TOC readings kept only in provenance, by the id of the value they back.
    supplementary: dict = field(default_factory=dict)
    # Notes other sections give the <note> section: (text, value, field).
    notes: list = field(default_factory=list)

    def position(self, field_name: str) -> int:
        """Where a field sits in its model - the order values are written in."""
        return list(type(self.element).model_fields).index(field_name)

    def container(self, parent: ET.Element, tag: str, **attributes: str) -> tuple[ET.Element, str]:
        count = self.counters.get(tag, 0) + 1
        self.counters[tag] = count
        container_id = f"{_id_prefix(tag)}_{count}"
        element = ET.SubElement(parent, _m(tag), {"ID": container_id, **attributes})
        return element, container_id

    def leaf(self, parent: ET.Element, tag: str, text: str, **attributes: str) -> ET.Element:
        element = ET.SubElement(parent, _m(tag), attributes)
        element.text = text
        return element

    def value(self, target: str, container: ET.Element, prop: str, value: Value, field_name: str,
              leaf: Optional[ET.Element] = None) -> None:
        """Record the provenance of a value just written under `container`."""
        index = sum(1 for child in container.iter(_m(prop))) if leaf is None else 1
        readings = [(value, field_name), *self.supplementary.get(value.id, [])]
        self.assertions.append(_Assertion(target, prop, max(index, 1), readings))


def _id_prefix(tag: str) -> str:
    out = []
    for char in tag:
        if char.isupper():
            out.append("_")
        out.append(char.upper())
    return "".join(out)


def _values(element, field_name: str) -> list[Value]:
    return list(getattr(element, field_name, None) or [])


def _common_lang(values: Iterable[Value]) -> dict:
    langs = {value.lang for value in values if value.lang}
    return {"lang": langs.pop()} if len(langs) == 1 else {}


# ---------------------------------------------------------------- containers

def _consume_groups(record: _Record, group_type: Optional[str], fields: Sequence[str],
                    rank: Optional[Callable[[str], int]] = None, nested: bool = False):
    """Yield [(Value, field)] per group of `group_type`, then per ungrouped value.

    Only the producer's groups decide which values share a container. A
    group_type of None means these fields are never grouped. A group's
    members are written in the order `rank` gives their fields (their
    position in the model unless given), fields of one rank in the group's
    own order. A group nested in it (MetakatGroup) is, when `nested`, the
    list of its own members, ranked by its first; otherwise its members
    stand in its place.
    """
    rank = rank or record.position
    demoted = _demoted_ids(record)
    by_id = {}
    model_fields = type(record.element).model_fields
    for field_name in sorted((f for f in fields if f in model_fields), key=record.position):
        for value in _values(record.element, field_name):
            if value.id not in demoted:
                by_id[value.id] = (value, field_name)
    groups = {group.id: group for group in record.element.groups or []}
    inner = {member for group in groups.values() for member in group.members if member in groups}
    used = set()

    def entry_rank(entry) -> int:
        return rank(entry[1]) if isinstance(entry, tuple) else entry_rank(entry[0])

    def members_of(group) -> list:
        entries = []
        for member in group.members:
            if member in groups:
                if inner_entries := members_of(groups[member]):
                    entries.append(inner_entries)
            elif member in by_id and member not in used:
                used.add(member)
                entries.append(by_id[member])
        return sorted(entries, key=entry_rank)

    for group in groups.values():
        if group_type is None or group.type != group_type or group.id in inner:
            continue
        if members := members_of(group):
            yield members if nested else _flat_members(members)
    for value_id, member in by_id.items():
        if value_id not in used:
            yield [member]


def _demoted_ids(record: _Record) -> set:
    return {value.id for readings in record.supplementary.values() for value, _ in readings}


_TITLE_LEAF = {
    "title": "title", "subTitle": "subTitle", "partNumber": "partNumber", "partName": "partName",
    "titleTocPage": "title", "subTitleTocPage": "subTitle", "partNumberTocPage": "partNumber",
}


def _title_infos(record: _Record) -> None:
    # The parts of a title keep the printed order of their group - each
    # number before its name, the highest level first (MetakatGroup).
    def rank(field_name: str) -> int:
        part = _TITLE_LEAF[field_name] in ("partNumber", "partName")
        return record.position("partNumber" if part else field_name)

    containers = list(_consume_groups(record, GroupType.TITLE_INFO.value, tuple(_TITLE_LEAF), rank))
    internal = record.element.type in INTERNAL_PART_TYPES
    if internal:
        # A group may join both sources. Keep its associations within each
        # source, but never put TOC text in the opening-page titleInfo.
        containers = [source for toc in (False, True) for members in containers
                      if (source := [(value, field_name) for value, field_name in members
                                     if field_name.endswith("TocPage") == toc])]
    for members in containers:
        attributes = _common_lang(v for v, _ in members)
        if any(getattr(value, "translated", None) is True for value, _ in members):
            attributes["type"] = "translated"
        elif internal and record.element.title and all(name.endswith("TocPage") for _, name in members):
            attributes["type"] = "alternative"
        container, target = record.container(record.root, "titleInfo", **attributes)
        for value, field_name in members:
            record.leaf(container, _TITLE_LEAF[field_name], value.text)
            record.value(target, container, _TITLE_LEAF[field_name], value, field_name)


def _mark_toc_readings(record: _Record) -> None:
    # Titles have separate primary/alternative titleInfo containers. Other
    # TOC readings can back their opening-page counterpart in provenance.
    if record.element.type not in INTERNAL_PART_TYPES:
        return
    # A synopsis known to be in another language is a separate abstract.
    def backs(own_value: Value, toc_value: Value, toc: str) -> bool:
        if toc == "abstractTocPage":
            return own_value.lang is None or toc_value.lang is None or own_value.lang == toc_value.lang
        return True

    for own, toc in (("abstract", "abstractTocPage"), ("etal", "etalTocPage"),
                     ("reviewedWorkTitle", "reviewedWorkTitleTocPage"),
                     ("reviewedWorkAuthor", "reviewedWorkAuthorTocPage"),
                     *((toc.removesuffix("TocPage"), toc) for toc in TOC_AGENT_FIELDS
                       if toc not in _NAME_DETAIL_FIELDS)):
        own_values = _values(record.element, own)
        toc_values = [value for value in _values(record.element, toc)
                      if own_values and backs(own_values[0], value, toc)]
        if own_values and toc_values:
            record.supplementary.setdefault(own_values[0].id, []).extend(
                (value, toc) for value in toc_values
            )
    # A TOC term of address, life dates, description or affiliation goes with
    # the name it describes.
    for group in record.element.groups or []:
        if group.type != GroupType.AGENT.value:
            continue
        backed = next((own_id for own_id, readings in record.supplementary.items()
                       if any(value.id in group.members for value, _ in readings)), None)
        if backed is not None:
            record.supplementary[backed].extend(
                (value, toc) for toc in _NAME_DETAIL_FIELDS if toc in TOC_AGENT_FIELDS
                for value in _values(record.element, toc) if value.id in group.members
            )


def _names(record: _Record) -> None:
    for members in _consume_groups(record, GroupType.AGENT.value, (*AGENT_FIELDS, *TOC_AGENT_FIELDS)):
        # What the agent is, when its names agree on it.
        types = {getattr(value, "type", None) for value, field_name in members} - {None}
        container, target = record.container(record.root, "name", **({"type": types.pop()} if len(types) == 1 else {}))
        roles = []
        for value, field_name in members:
            if field_name in _NAME_DETAIL_FIELDS:
                continue
            record.leaf(container, "namePart", value.text)
            record.value(target, container, "namePart", value, field_name)
            if ROLE_CODES[field_name] not in roles:
                roles.append(ROLE_CODES[field_name])
        for value, field_name in members:
            if field_name in _TERMS_FIELDS:
                record.leaf(container, "namePart", value.text, type="termsOfAddress")
                record.value(target, container, "namePart", value, field_name)
        for value, field_name in members:
            if field_name in _DATE_FIELDS:
                record.leaf(container, "namePart", value.text, type="date")
                record.value(target, container, "namePart", value, field_name)
        for code in roles:
            role = ET.SubElement(container, _m("role"))
            record.leaf(role, "roleTerm", code, type="code", authority="marcrelator")
        for value, field_name in members:
            if field_name in _AFFILIATION_FIELDS:
                record.leaf(container, "affiliation", value.text)
                record.value(target, container, "affiliation", value, field_name)
        for value, field_name in members:
            if field_name in _DESCRIPTION_FIELDS:
                record.leaf(container, "description", value.text)
                record.value(target, container, "description", value, field_name)
    # There are more agents than named: a <name> holding only <etal> (DMF),
    # read on the part's own page or, failing that, in its TOC entry.
    demoted = _demoted_ids(record)
    for field_name in ("etal", "etalTocPage"):
        for value in _values(record.element, field_name):
            if value.id not in demoted:
                container, target = record.container(record.root, "name")
                etal = record.leaf(container, "etal", value.text)
                record.value(target, container, "etal", value, field_name, leaf=etal)


# The note naming the actual publisher or printer a phrase printed instead of
# its name stands for, as NK ČR's RDA practice adds it for the publisher (MARC
# 500 "Skutečný nakladatel", beside the national field 928); the printer's
# note follows it.
REAL_NAME_NOTES = {"publisher": "Skutečný nakladatel", "manufacturePublisher": "Skutečný tiskař"}


def _origin_info(record: _Record, group_type: Optional[str], event_type: str, role: Optional[str],
                 fields: dict[str, tuple]) -> None:
    # A phrase printed instead of a name ("nákladem vlastním") is the agent,
    # as the Czech RDA practice transcribes it (MARC 264 $b); the publisher or
    # printer it stands for is a note (REAL_NAME_NOTES).
    stands_for = {field_name: path[1] for field_name, path in fields.items() if path[0] == "statement"}
    for members in _consume_groups(record, group_type, tuple(fields)):
        container, target = record.container(record.root, "originInfo", eventType=event_type)
        replaced = {stands_for[field_name] for _, field_name in members if field_name in stands_for}
        for value, field_name in members:
            path = fields[field_name]
            if field_name in replaced:
                if field_name in REAL_NAME_NOTES:
                    record.notes.append((f"{REAL_NAME_NOTES[field_name]}: {value.text}", value, field_name))
                continue
            if path[0] == "place":
                place = ET.SubElement(container, _m("place"))
                record.leaf(place, "placeTerm", value.text, type="text")
                record.value(target, container, "placeTerm", value, field_name)
            elif path[0] in ("agent", "statement"):
                agent = ET.SubElement(container, _m("agent"))
                record.leaf(agent, "namePart", value.text)
                if role is not None:
                    role_element = ET.SubElement(agent, _m("role"))
                    record.leaf(role_element, "roleTerm", role, type="text")
                record.value(target, container, "namePart", value, field_name)
            else:
                tag, attributes = path
                record.leaf(container, tag, value.text, **attributes)
                record.value(target, container, tag, value, field_name)


def _related_items(record: _Record, group_type: str, item_type: str, fields: dict[str, str]) -> None:
    # Each <titleInfo> of the item is a group nested in its group - a name of
    # a series in one language, with its number and part name - flagged
    # translated when it is a parallel name; the title fields in the item's
    # group directly are one more.
    for members in _consume_groups(record, group_type, tuple(fields), nested=True):
        container, target = record.container(record.root, "relatedItem", type=item_type)
        direct = [(v, f) for v, f in (m for m in members if isinstance(m, tuple))
                  if fields[f] in ("title", "partNumber", "partName")]
        for title_members in ([direct] if direct else []) + [m for m in members if isinstance(m, list)]:
            title_members = [(v, f) for v, f in _flat_members(title_members)
                             if fields[f] in ("title", "partNumber", "partName")]
            # A nested group of no title - an editor's - is no <titleInfo>.
            if not title_members:
                continue
            attributes = _common_lang(v for v, _ in title_members)
            if any(getattr(value, "translated", None) is True for value, _ in title_members):
                attributes["type"] = "translated"
            title_info = ET.SubElement(container, _m("titleInfo"), attributes)
            for value, field_name in title_members:
                record.leaf(title_info, fields[field_name], value.text)
                record.value(target, container, fields[field_name], value, field_name)
        for value, field_name in _flat_members(members):
            if fields[field_name] == "identifier":
                identifier = record.leaf(container, "identifier", value.text, type="issn")
                record.value(target, container, "identifier", value, field_name, leaf=identifier)
            elif fields[field_name] == "name":
                name = ET.SubElement(container, _m("name"))
                record.leaf(name, "namePart", value.text)
                role = ET.SubElement(name, _m("role"))
                record.leaf(role, "roleTerm", ROLE_CODES[field_name], type="code", authority="marcrelator")
                record.value(target, container, "namePart", value, field_name)
            elif fields[field_name] == "imprint":
                origin = ET.SubElement(container, _m("originInfo"))
                record.leaf(origin, "publisher", value.text)
                record.value(target, container, "publisher", value, field_name)


def _notes(record: _Record) -> None:
    # The statements of responsibility, then the notes other sections gave.
    _simple(record, "statementOfResponsibility", "note", prop="note", type="statement of responsibility")
    for text, value, field_name in record.notes:
        container, target = record.container(record.root, "note")
        container.text = text
        record.value(target, container, "note", value, field_name, leaf=container)


def _flat_members(members: list) -> list:
    return [leaf for member in members
            for leaf in (_flat_members(member) if isinstance(member, list) else [member])]


def _simple(record: _Record, field_name: str, tag: str, prop: Optional[str] = None,
            child: Optional[tuple] = None, lang: bool = False, **attributes: str) -> None:
    """One container per value; the value is the container's text or `child`'s."""
    demoted = _demoted_ids(record)
    for value in (value for value in _values(record.element, field_name) if value.id not in demoted):
        extra = _common_lang([value]) if lang else {}
        container, target = record.container(record.root, tag, **attributes, **extra)
        if child is None:
            container.text = value.text
            record.value(target, container, prop or tag, value, field_name, leaf=container)
        else:
            child_tag, child_attributes = child
            record.leaf(container, child_tag, value.text, **child_attributes)
            record.value(target, container, child_tag, value, field_name)


def _page_runs(record: _Record, start_field: str, end_field: str, part_type: str) -> None:
    """One <part> per pageRange group; an ungrouped start alone, an ungrouped end never."""
    element = record.element
    is_index = start_field.startswith("pageIndex")

    def entries(field_name):
        out = {}
        for entry in getattr(element, field_name) or []:
            if is_index:
                out[entry[1]] = (str(entry[0]), None)
            else:
                out[entry.id] = (entry.text, entry)
        return out

    starts, ends = entries(start_field), entries(end_field)
    # Keyed by the run's start, so the runs keep the order of their starts.
    runs, used = {}, set()
    for group in element.groups or []:
        if group.type != GroupType.PAGE_RANGE.value:
            continue
        run_starts = [m for m in group.members if m in starts]
        run_ends = [ends[m] for m in group.members if m in ends]
        if run_starts:
            runs[run_starts[0]] = run_ends[0] if run_ends else None
            used.update(m for m in group.members if m in starts or m in ends)
    runs.update({key: None for key in starts if key not in used})

    for start, end in ((starts[key], runs[key]) for key in starts if key in runs):
        container, target = record.container(record.root, "part", type=part_type)
        extent = ET.SubElement(container, _m("extent"), {"unit": "pages"})
        record.leaf(extent, "start", start[0])
        if start[1] is not None:
            record.value(target, container, "start", start[1], start_field)
        if end is not None:
            record.leaf(extent, "end", end[0])
            if end[1] is not None:
                record.value(target, container, "end", end[1], end_field)


def _classified(record: _Record, target: str, prop: str, field_name: str,
                label: str, confidence: float, page_ref: Optional[UUID] = None) -> None:
    record.classifications.append(_Classification(
        target, prop, field_name, label, confidence,
        f"{record.element.id}-{field_name}-{label}", page_ref,
    ))


# ------------------------------------------------------------------- records

# Which MODS section each field is written in, per base. None marks a field
# with no MODS element. Every field of the base must be listed: an unlisted
# one fails the export rather than being silently left out.
_COMMON_SECTIONS = {
    "type": None, "id": None, "parent_id": None, "groups": None, "email": None,
    "title": "titleInfo", "subTitle": "titleInfo", "partNumber": "titleInfo",
    **{field_name: "name" for field_name in AGENT_FIELDS}, "etal": "name",
    "language": "language",
}
_BIBLIOGRAPHIC_SECTIONS = {
    **_COMMON_SECTIONS,
    "hierarchy": None,
    "partName": "titleInfo",
    "placeTerm": "originInfo:publication", "publisher": "originInfo:publication",
    "publisherStatement": "originInfo:publication",
    "dateIssued": "originInfo:publication", "edition": "originInfo:publication",
    "frequency": "originInfo:publication",
    "distributionPlaceTerm": "originInfo:distribution", "distributor": "originInfo:distribution",
    "distributionDate": "originInfo:distribution",
    "manufacturePlaceTerm": "originInfo:manufacture", "manufacturePublisher": "originInfo:manufacture",
    "manufacturePublisherStatement": "originInfo:manufacture",
    "manufactureDate": "originInfo:manufacture",
    "copyrightDate": "originInfo:copyright",
    "originalLanguage": "language",
    "form": "physicalDescription", "illustrativeContent": "physicalDescription",
    "statementOfResponsibility": "note",
    "seriesName": "relatedItem:series", "seriesPartNumber": "relatedItem:series",
    "seriesPartName": "relatedItem:series", "seriesIssn": "relatedItem:series",
    "seriesEditor": "relatedItem:series",
    # The DMF maps no more of a series than its titles: MetaKat's only.
    "seriesEditorTermsOfAddress": None, "seriesEditorDate": None, "seriesEditorDescription": None,
    "seriesEditorAffiliation": None,
    "isbn": "identifier", "issn": "identifier",
}
_INTERNAL_PART_SECTIONS = {
    **_COMMON_SECTIONS,
    "titleTocPage": "titleInfo", "subTitleTocPage": "titleInfo", "partNumberTocPage": "titleInfo",
    # The normalization makes a title of it; MODS has no place for the marker itself.
    "designationTocPage": None,
    **{field_name: "name" for field_name in TOC_AGENT_FIELDS}, "etalTocPage": "name",
    "authorCipher": None, "authorCipherTocPage": None,
    "articleGenre": "genre",
    # An internal part has no <originInfo>; its date is written to provenance only.
    "dateIssued": "provenance:dateIssued",
    "abstract": "abstract", "abstractTocPage": "abstract",
    "keywords": "subject",
    "reviewedWorkTitle": "relatedItem:reviewOf", "reviewedWorkTitleTocPage": "relatedItem:reviewOf",
    "reviewedWorkAuthor": "relatedItem:reviewOf", "reviewedWorkAuthorTocPage": "relatedItem:reviewOf",
    "reviewedWorkImprint": "relatedItem:reviewOf",
    "reviewedWorkCitation": None, "reviewedWorkCitationTocPage": None,
    "pageReferenceTocPage": None,
    "pageNumberStartTocPage": "part:pageNumber", "pageNumberEndTocPage": "part:pageNumber",
    "pageIndexStart": "part:pageIndex", "pageIndexEnd": "part:pageIndex",
    "pageIndexTocPage": None, "entryKindTocPage": None,
}


def _sections_of(element: MetakatElement) -> dict:
    return _INTERNAL_PART_SECTIONS if element.type in INTERNAL_PART_TYPES else _BIBLIOGRAPHIC_SECTIONS


def section_order(model: type) -> list[str]:
    """The MODS sections of a unit, in the order its model declares their fields.

    The record's identity fields lead the model but not a MODS record, so their
    elements have the fixed places the DMF tables give them instead: <genre>
    right after <name> unless a field puts it elsewhere, <identifier> before
    the <part> elements - or last if there are none - and <recordInfo> last.
    """
    internal = model.model_fields["type"].default in INTERNAL_PART_TYPES
    sections = _INTERNAL_PART_SECTIONS if internal else _BIBLIOGRAPHIC_SECTIONS
    order = []
    for field_name in model.model_fields:
        section = sections[field_name]
        if section is not None and section not in order:
            order.append(section)
    if "genre" not in order:
        order.insert(order.index("name") + 1, "genre")
    if "identifier" not in order:
        parts = [index for index, section in enumerate(order) if section.startswith("part:")]
        order.insert(parts[0] if parts else len(order), "identifier")
    return [*order, "recordInfo"]


def _genre(record: _Record) -> None:
    element = record.element
    genre_type = getattr(element, "articleGenre", None) if element.type == DocumentType.ARTICLE.value else None
    attributes = {"type": genre_type.text} if genre_type else {}
    if element.type == DocumentType.SUPPLEMENT.value:
        # Periodical DMF: a supplement of an issue stands under it, one of a
        # volume in place of an issue. The monograph DMF types no supplement.
        parent = next((other for other in record.metakat_io.elements if other.id == element.parent_id), None)
        if parent is not None and parent.type == DocumentType.ISSUE.value:
            attributes = {"type": "issue_supplement"}
        elif parent is not None and getattr(parent, "hierarchy", None) == HierarchyType.PERIODICAL.value:
            attributes = {"type": "volume_supplement"}
    genre, genre_id = record.container(record.root, "genre", **attributes)
    genre.text = element.type
    if genre_type:
        _classified(record, genre_id, "type", "articleGenre", genre_type.text, genre_type.confidence)


def _languages(record: _Record) -> None:
    # The languages of the text, then those it was translated from (DMF:
    # objectPart "translation", MARC 041 $h).
    for field_name, attributes in (("language", {}), ("originalLanguage", {"objectPart": "translation"})):
        for value in getattr(record.element, field_name, None) or []:
            code, confidence = value.text, value.confidence
            language, target = record.container(record.root, "language", **attributes)
            record.leaf(language, "languageTerm", code, type="code", authority="iso639-2b")
            _classified(record, target, "languageTerm", field_name, code, confidence)


def _physical_description(record: _Record) -> None:
    # One <physicalDescription>: the form, and each printed statement of the
    # illustrations as a note of the type MARC 300 details map to.
    form = getattr(record.element, "form", None)
    notes = _values(record.element, "illustrativeContent")
    if form is None and not notes:
        return
    description, target = record.container(record.root, "physicalDescription")
    if form is not None:
        record.leaf(description, "form", form.text, authority="marcform")
        _classified(record, target, "form", "form", form.text, form.confidence)
    for value in notes:
        record.leaf(description, "note", value.text, type="physical details")
        record.value(target, description, "note", value, "illustrativeContent")


def _provenance_only_dates(record: _Record) -> None:
    for value in _values(record.element, "dateIssued"):
        record.assertions.append(_Assertion(None, "dateIssued", 1, [(value, "dateIssued")]))


def _record_info(record: _Record, created: datetime) -> None:
    record_info = ET.SubElement(record.root, _m("recordInfo"))
    record.leaf(record_info, "recordCreationDate", created.strftime("%Y-%m-%dT%H:%M:%SZ"), encoding="iso8601")
    record.leaf(record_info, "recordOrigin", "machine generated")


_SECTION_WRITERS = {
    "titleInfo": _title_infos,
    "name": _names,
    "genre": _genre,
    "originInfo:publication": lambda record: _origin_info(
        record, GroupType.ORIGIN_INFO_PUBLICATION.value, "publication", "publisher", {
            "placeTerm": ("place",), "publisher": ("agent",), "publisherStatement": ("statement", "publisher"),
            "dateIssued": ("dateIssued", {}), "edition": ("edition", {}), "frequency": ("frequency", {}),
        }),
    "originInfo:distribution": lambda record: _origin_info(
        record, GroupType.ORIGIN_INFO_DISTRIBUTION.value, "distribution", "distributor", {
            "distributionPlaceTerm": ("place",), "distributor": ("agent",),
            "distributionDate": ("dateOther", {"type": "distribution"}),
        }),
    "originInfo:manufacture": lambda record: _origin_info(
        record, GroupType.ORIGIN_INFO_MANUFACTURE.value, "manufacture", "manufacturer", {
            "manufacturePlaceTerm": ("place",), "manufacturePublisher": ("agent",),
            "manufacturePublisherStatement": ("statement", "manufacturePublisher"),
            "manufactureDate": ("dateOther", {"type": "manufacture"}),
        }),
    # No group type binds a copyright date to anything: each is its own event.
    "originInfo:copyright": lambda record: _origin_info(
        record, None, "copyright", None, {"copyrightDate": ("copyrightDate", {})}),
    "provenance:dateIssued": _provenance_only_dates,
    "language": _languages,
    "physicalDescription": _physical_description,
    "abstract": lambda record: [_simple(record, field_name, "abstract", lang=True)
                                for field_name in ("abstract", "abstractTocPage")
                                if field_name in type(record.element).model_fields],
    "note": lambda record: _notes(record),
    "subject": lambda record: _simple(record, "keywords", "subject", child=("topic", {}), lang=True),
    "relatedItem:series": lambda record: _related_items(record, GroupType.SERIES.value, "series", {
        "seriesName": "title", "seriesPartNumber": "partNumber", "seriesPartName": "partName",
        "seriesIssn": "identifier", "seriesEditor": "name",
    }),
    "relatedItem:reviewOf": lambda record: _related_items(record, GroupType.REVIEWED_WORK.value, "reviewOf", {
        "reviewedWorkTitle": "title", "reviewedWorkTitleTocPage": "title",
        "reviewedWorkAuthor": "name", "reviewedWorkAuthorTocPage": "name",
        "reviewedWorkImprint": "imprint",
    }),
    "part:pageNumber": lambda record: _page_runs(
        record, "pageNumberStartTocPage", "pageNumberEndTocPage", "pageNumber"),
    "part:pageIndex": lambda record: _page_runs(record, "pageIndexStart", "pageIndexEnd", "pageIndex"),
    "identifier": lambda record: _identifier(record),
}


def _unit_record(record: _Record, created: datetime) -> None:
    _mark_toc_readings(record)
    for section in section_order(type(record.element)):
        if section == "recordInfo":
            _record_info(record, created)
        else:
            _SECTION_WRITERS[section](record)


def _page_record(record: _Record) -> None:
    page: MetakatPage = record.element
    page_type = page.pageType.text if page.pageType else None
    if page.pageNumber is not None:
        attributes = {"type": page_type} if page_type else {}
        part, target = record.container(record.root, "part", **attributes)
        detail = ET.SubElement(part, _m("detail"), {"type": "pageNumber"})
        record.leaf(detail, "number", page.pageNumber.text)
        extent = ET.SubElement(part, _m("extent"), {"unit": "pages"})
        record.leaf(extent, "start", page.pageNumber.text)
        record.value(target, part, "number", page.pageNumber, "pageNumber")
    if page.pageIndex is not None:
        part, _ = record.container(record.root, "part")
        detail = ET.SubElement(part, _m("detail"), {"type": "pageIndex"})
        record.leaf(detail, "number", str(page.pageIndex))
    if page.side is not None:
        note, target = record.container(record.root, "note")
        note.text = page.side.text
        _classified(record, target, "note", "side", page.side.text, page.side.confidence, page.id)
    genre, genre_id = record.container(record.root, "genre", **({"type": page_type} if page_type else {}))
    genre.text = "reprePage" if page.representative else "page"
    if page_type:
        _classified(record, genre_id, "type", "pageType", page_type, page.pageType.confidence, page.id)
    _identifier(record)


def _identifier(record: _Record) -> None:
    # The unit's own uuid, then the ISBNs and ISSNs printed in it.
    identifier, _ = record.container(record.root, "identifier", type="uuid")
    identifier.text = str(record.element.id)
    for field_name in ("isbn", "issn"):
        if field_name in type(record.element).model_fields:
            _simple(record, field_name, "identifier", type=field_name)


# ---------------------------------------------------------------- provenance

def _provenance(record: _Record) -> Optional[ET.Element]:
    if not record.assertions and not record.classifications:
        return None
    io = record.metakat_io
    extension = ET.Element(_m("extension"), {"type": "metakatProvenance"})
    provenance = ET.SubElement(extension, _p("provenance"), {"version": "1.0"})

    for assertion in record.assertions:
        attributes = {"property": assertion.property, "index": str(assertion.index),
                      "selectedEvent": str(assertion.values[0][0].id)}
        if assertion.target is not None:
            attributes["target"] = f"#{assertion.target}"
        node = ET.SubElement(provenance, _p("assertion"), attributes)
        for value, field_name in assertion.values:
            event = ET.SubElement(node, _p("event"), {"id": str(value.id), "action": "extract", "field": field_name})
            observed = ET.SubElement(event, _p("observedValue"), {"lang": value.lang} if value.lang else {})
            observed.text = value.text
            ET.SubElement(event, _p("confidence")).text = repr(value.confidence)
            _evidence(event, io, value.id)
            _source(event, io)

    for item in record.classifications:
        node = ET.SubElement(provenance, _p("assertion"), {
            "target": f"#{item.target}", "property": item.property, "index": "1", "selectedEvent": item.event_id,
        })
        event = ET.SubElement(node, _p("event"), {"id": item.event_id, "action": "classify", "field": item.field})
        ET.SubElement(event, _p("observedValue")).text = item.label
        ET.SubElement(event, _p("confidence")).text = repr(item.confidence)
        if item.page_ref is not None:
            ET.SubElement(event, _p("evidence"), {"page": item.page_ref.urn})
        _source(event, io)
    return extension


def _source(event: ET.Element, io: MetakatIO) -> None:
    # One event, two software agents told apart by their role, as PREMIS
    # links several agents to one event: MetaKat, and the engine it ran,
    # when known.
    ET.SubElement(event, _p("source"), {
        "type": "software", "role": "application",
        "name": io.application.name, "version": io.application.version,
    })
    if io.engine is not None:
        engine = {"type": "software", "role": "engine", "name": io.engine.name}
        if io.engine.version:
            engine["version"] = io.engine.version
        ET.SubElement(event, _p("source"), engine)


# The ALTO element each level of MetakatAltoRefs points at.
_ALTO_ELEMENTS = (("blocks", "TextBlock"), ("lines", "TextLine"), ("words", "String"))


def _evidence(event: ET.Element, io: MetakatIO, value_id: UUID) -> None:
    # The page as a URN (RFC 4122) and the box as a W3C Media Fragments
    # spatial dimension, which is defined in exactly the space
    # MetakatIO.bbox_coordinates declares: pixels of the page image, x and y
    # from its top-left corner, then width and height. Then the ALTO elements
    # the value was read from, by their ID attributes, which are unique only
    # within that page's ALTO: so they sit inside the evidence naming the page.
    page_id = (io.detection_to_page_mapping or {}).get(value_id)
    if page_id is None:
        return
    attributes = {"page": page_id.urn}
    bbox = (io.detection_to_bbox or {}).get(value_id)
    if bbox is not None:
        attributes["xywh"] = _media_fragment_xywh(bbox)
    evidence = ET.SubElement(event, _p("evidence"), attributes)
    refs = (io.detection_to_alto or {}).get(value_id)
    if refs is not None:
        for level, element in _ALTO_ELEMENTS:
            for alto_id in getattr(refs, level):
                ET.SubElement(evidence, _p("altoRef"), {"element": element, "id": alto_id})


def _media_fragment_xywh(bbox) -> str:
    """`pixel:x,y,w,h` of the smallest whole-pixel box enclosing `bbox`.

    Media Fragments admits only whole pixels; the detector's boxes may fall on
    half pixels, so the box is widened to the pixels it touches rather than
    rounded, which could cut off part of what was read.
    """
    x, y, width, height = bbox
    left, top = math.floor(x), math.floor(y)
    right, bottom = math.ceil(x + width), math.ceil(y + height)
    return f"pixel:{left},{top},{right - left},{bottom - top}"


# -------------------------------------------------------------------- public

def build_mods(
    element: MetakatElement,
    metakat_io: MetakatIO,
    *,
    provenance: bool = True,
    created: Optional[datetime] = None,
) -> ET.Element:
    """Build the MODS record of one unit or page."""
    root = ET.Element(_m("mods"), {
        "ID": f"MODS_{element.type.upper()}_0001",
        "version": "3.8",
        f"{{{XSI_NS}}}schemaLocation": MODS_SCHEMA_LOCATION,
    })
    record = _Record(element, metakat_io, root)
    if element.type == DocumentType.PAGE.value:
        _page_record(record)
    else:
        _unit_record(record, created or datetime.now(timezone.utc))
    if provenance:
        extension = _provenance(record)
        if extension is not None:
            root.append(extension)
    ET.indent(root)
    return root


def export_mods(
    metakat_io: MetakatIO,
    output_dir: str | Path,
    *,
    provenance: bool = True,
    overview_path: str | Path | None = None,
    created: Optional[datetime] = None,
) -> list[Path]:
    """Write <uuid>.xml for every unit and page of `metakat_io` into `output_dir`.

    With `overview_path`, also write every record into one text file in the
    order of the MetaKat JSON's elements, for reading side by side with it.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    created = created or datetime.now(timezone.utc)
    written, overview = [], []
    for position, element in enumerate(metakat_io.elements):
        if element.type not in UNIT_TYPES and element.type != DocumentType.PAGE.value:
            continue
        root = build_mods(element, metakat_io, provenance=provenance, created=created)
        path = output_dir / f"{element.id}.xml"
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
        written.append(path)
        if overview_path is not None:
            overview.append(_overview_entry(position, element, root, path.name))
    if overview_path is not None:
        Path(overview_path).write_text("\n".join(overview), encoding="utf-8")
    logger.info("Exported %d MODS record(s) to %s", len(written), output_dir)
    return written


def _overview_entry(position: int, element: MetakatElement, root: ET.Element, file_name: str) -> str:
    label = ""
    # The own-page title, else a chapter's TOC reading - whichever MODS writes.
    title = next(iter(_values(element, "title") or _values(element, "titleTocPage")), None) \
        if element.type != DocumentType.PAGE.value else None
    if title is not None:
        label = f" | {title.text}"
    elif element.type == DocumentType.PAGE.value and element.pageNumber is not None:
        label = f" | page {element.pageNumber.text}"
    header = f"==== elements[{position}] {element.type}{label} | {element.id} | {file_name}"
    return f"{header}\n{ET.tostring(root, encoding='unicode')}\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a MetaKat JSON as one MODS 3.8 record per unit and page.")
    parser.add_argument("--metakat-json", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--overview", type=Path, help="Also write all records, in JSON order, to this text file")
    parser.add_argument("--no-provenance", action="store_true", help="Write plain MODS without the extension")
    args = parser.parse_args()
    metakat_io = MetakatIO.model_validate(json.loads(args.metakat_json.read_text(encoding="utf-8")))
    export_mods(metakat_io, args.output_dir, provenance=not args.no_provenance, overview_path=args.overview)


if __name__ == "__main__":
    main()
