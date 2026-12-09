"""Read MODS records into MetaKat bibliographic elements: the reverse of writer.py.

Every value read is a catalogue value: `annotated` is true, it names the
record's source, and it has no confidence - a catalogue gives none. A record becomes one element of its record's type, with the record's id,
hierarchy and parent, and with the fields MetaKat models filled in from its
MODS. What MetaKat does not model - classification, subjects, locations,
other identifiers, most notes - is not read: the archive keeps it, and nothing
in the pipeline would use it.

The fields go where writer.py writes them (mapping.py holds the tables both
use), and each MODS container becomes a group, as the writer writes a group
as one container: a <titleInfo> a titleInfo group with a part group per part,
an <originInfo> a group of its event, a <name> an agent group, a series
<relatedItem> a series group with a seriesTitleInfo group per <titleInfo>.

Both the MODS 3.8 publisher, <originInfo><agent><namePart>, and the earlier
<originInfo><publisher> are read; an <originInfo> with no eventType is a
publication, and an agent in it whose roleTerm says manufacturer or
distributor goes to that event.

A record whose MODS cannot be parsed keeps its identity: the element is still
made, with no fields, since its id and place are what the consumer maps the
result back by.
"""
import logging
import re
import xml.etree.ElementTree as ET
from typing import Dict, Iterable, List, Optional
from uuid import UUID, uuid4

from metakat.io.mods.mapping import MODS_NS, ORIGIN_INFO_EVENTS, ROLE_CODES, SERIES_FIELDS
from metakat.io.mods.record import ModsRecord
from metakat.schemas.base_objects import (
    AgentValue,
    ClassifiedValue,
    DocumentType,
    FormType,
    GroupType,
    MetakatBibliographic,
    MetakatGroup,
    MetakatIssue,
    MetakatSupplement,
    MetakatTitle,
    MetakatVolume,
    NameType,
    TitleValue,
    Value,
)

logger = logging.getLogger(__name__)

_ELEMENT_TYPES = {
    DocumentType.TITLE: MetakatTitle,
    DocumentType.VOLUME: MetakatVolume,
    DocumentType.ISSUE: MetakatIssue,
    DocumentType.SUPPLEMENT: MetakatSupplement,
}

# The agent fields by their marcrelator code. Several fields share a code in
# ROLE_CODES (an internal part's TOC fields, the series editor); a record of a
# bibliographic unit has only the plain ones. "red" is the older code for an
# editor that Czech records still carry.
_FIELD_OF_ROLE = {code: field_name for field_name, code in ROLE_CODES.items()
                  if not field_name.endswith("TocPage") and field_name in (
                      "author", "illustrator", "photographer", "translator", "editor", "composer",
                      "reviewer", "issuingBody", "contributor", "other")}
_FIELD_OF_ROLE["red"] = "editor"

# The event an agent's roleTerm text names, for an agent in an <originInfo>
# that does not say its event itself.
_EVENT_OF_AGENT_ROLE = {"publisher": "publication", "manufacturer": "manufacture", "distributor": "distribution"}
_EVENTS = {event.event_type: event for event in ORIGIN_INFO_EVENTS}

# Placeholders Czech catalogue records give instead of leaving a value out.
# A placeholder is no value: kept, it would outrank what MetaKat reads.
SKIP_VALUES = {
    "neuveden", "neuvedeno", "neznámý", "nezjištěn", "nezjištěno",
    "bez nakladatele", "nezname_cislo",
    "s. n.", "s.n.", "[s. n.]", "[s.n.]", "s. l.", "s.l.", "[s. l.]", "[s.l.]",
}
# The ISBD punctuation MARC-derived values keep before the next subfield.
_TRAILING_PUNCTUATION = re.compile(r"\s*[:;/=,]\s*$")


def _m(tag: str) -> str:
    return f"{{{MODS_NS}}}{tag}"


def _clean(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    text = _TRAILING_PUNCTUATION.sub("", " ".join(text.split()))
    if not text or text.lower() in SKIP_VALUES:
        return None
    return text


class _Reader:
    """The fields and groups of one element, as they are read."""

    def __init__(self, source: Optional[UUID] = None) -> None:
        self.fields: Dict[str, list] = {}
        self.groups: List[MetakatGroup] = []
        self.source = source

    def classified(self, cls, text):
        return cls(text=text, confidence=None, annotated=True, source=self.source)

    def value(self, field_name: str, text: Optional[str], cls=Value, lang: Optional[str] = None,
              **extra) -> Optional[UUID]:
        text = _clean(text)
        if text is None:
            return None
        value = cls(text=text, confidence=None, id=uuid4(), annotated=True, lang=lang, source=self.source,
                    **extra)
        self.fields.setdefault(field_name, []).append(value)
        return value.id

    def group(self, group_type: str, members: Iterable[Optional[UUID]]) -> Optional[UUID]:
        members = [member for member in members if member is not None]
        if not members:
            return None
        group = MetakatGroup(type=group_type, members=members)
        self.groups.append(group)
        return group.id


def _find_mods(root: ET.Element) -> Optional[ET.Element]:
    if root.tag == _m("mods"):
        return root
    return root.find(_m("mods"))


def _title_info(reader: _Reader, title_info: ET.Element, group_type: str = GroupType.TITLE_INFO.value,
                fields: Optional[dict] = None, part_groups: bool = True) -> Optional[UUID]:
    """One <titleInfo> as a group of `group_type`: its title and subtitle, then its parts.

    With `part_groups`, each part is a part group of its own: a partNumber
    begins a part and the partName after it names that part, and a partName
    with no partNumber before it is a part of its own. A series name keeps its
    number and part name in its own group directly.
    """
    fields = fields or {"title": "title", "subTitle": "subTitle",
                        "partNumber": "partNumber", "partName": "partName"}
    lang = title_info.get("lang")
    translated = title_info.get("type") == "translated"
    members = []
    parts: List[List[UUID]] = []
    open_part = False
    for child in title_info:
        tag = child.tag.removeprefix(f"{{{MODS_NS}}}")
        field_name = fields.get(tag)
        if tag == "title":
            non_sort = title_info.findtext(_m("nonSort"))
            text = f"{non_sort.strip()} {child.text or ''}" if non_sort and non_sort.strip() else child.text
            members.append(reader.value(field_name, text, TitleValue, lang, translated=translated)
                           if field_name else None)
        elif tag == "subTitle" and field_name:
            members.append(reader.value(field_name, child.text, TitleValue, lang, translated=translated))
        elif tag == "partNumber" and field_name:
            parts.append([reader.value(field_name, child.text, lang=lang)])
            open_part = True
        elif tag == "partName" and field_name:
            value_id = reader.value(field_name, child.text, lang=lang)
            if open_part:
                parts[-1].append(value_id)
                open_part = False
            else:
                parts.append([value_id])
    if part_groups:
        members += [reader.group(GroupType.PART.value, part) for part in parts]
    else:
        members += [member for part in parts for member in part]
    return reader.group(group_type, members)


def _name_text(name: ET.Element) -> Optional[str]:
    """The name a <name> gives, as a Czech catalogue writes it: "Family, Given"."""
    parts = {}
    plain = []
    for name_part in name.findall(_m("namePart")):
        part_type = name_part.get("type")
        text = _clean(name_part.text)
        if text is None:
            continue
        if part_type in ("family", "given"):
            parts.setdefault(part_type, []).append(text)
        elif part_type is None:
            plain.append(text)
    if parts:
        family = " ".join(parts.get("family", []))
        given = " ".join(parts.get("given", []))
        return ", ".join(text for text in (family, given) if text)
    return ". ".join(plain) or None


def _names(reader: _Reader, mods: ET.Element) -> None:
    for name in mods.findall(_m("name")):
        codes = [term.text.strip() for term in name.findall(f"{_m('role')}/{_m('roleTerm')}")
                 if term.text and term.get("type", "code") == "code"]
        if codes:
            field_names = list(dict.fromkeys(_FIELD_OF_ROLE.get(code, "other") for code in codes))
        else:
            # A name with no role is the record's main entry when it is the
            # primary one, and an unspecified agent otherwise.
            field_names = ["author" if name.get("usage") == "primary" else "other"]
        name_type = name.get("type") if name.get("type") in NameType._value2member_map_ else None
        text = _name_text(name)
        members = [reader.value(field_name, text, AgentValue, type=name_type) for field_name in field_names]
        for name_part in name.findall(_m("namePart")):
            if name_part.get("type") == "termsOfAddress":
                members.append(reader.value("termsOfAddress", name_part.text))
            elif name_part.get("type") == "date":
                members.append(reader.value("nameDate", name_part.text))
        members += [reader.value("affiliation", element.text) for element in name.findall(_m("affiliation"))]
        members += [reader.value("nameDescription", element.text) for element in name.findall(_m("description"))]
        if any(member is not None for member in members[:len(field_names)]):
            reader.group(GroupType.AGENT.value, members)


def _dates_issued(origin_info: ET.Element) -> List[str]:
    """The dates of an <originInfo> as written for reading.

    A MARC-encoded date repeats the transcribed one in machine form, so it is
    read only when the record has no other: a start and an end then become
    one range.
    """
    dates = origin_info.findall(_m("dateIssued"))
    plain = [date.text for date in dates if date.get("encoding") is None]
    if plain:
        return plain
    points = {date.get("point"): _clean(date.text) for date in dates}
    if points.get("start") or points.get("end"):
        return ["-".join(text for text in (points.get("start"), points.get("end")) if text)]
    return [date.text for date in dates]


def _origin_infos(reader: _Reader, mods: ET.Element) -> None:
    for origin_info in mods.findall(_m("originInfo")):
        event_type = origin_info.get("eventType") or "publication"
        if event_type not in _EVENTS:
            continue
        # Each event the container speaks of collects its own members: an
        # agent may name another event than its container.
        members: Dict[str, list] = {}

        def add(event: str, path_kind: str, text: Optional[str], tag_attributes: Optional[dict] = None) -> None:
            for field_name, path in _EVENTS[event].fields.items():
                if path[0] == path_kind and (tag_attributes is None or path[1] == tag_attributes):
                    members.setdefault(event, []).append(reader.value(field_name, text))
                    return

        for place in origin_info.findall(f"{_m('place')}/{_m('placeTerm')}"):
            if place.get("type", "text") == "text":
                add(event_type, "place", place.text)
        for publisher in origin_info.findall(_m("publisher")):
            add(event_type, "agent", publisher.text)
        for agent in origin_info.findall(_m("agent")):
            role = (agent.findtext(f"{_m('role')}/{_m('roleTerm')}") or "").strip()
            agent_event = _EVENT_OF_AGENT_ROLE.get(role, event_type)
            for name_part in agent.findall(_m("namePart")):
                add(agent_event, "agent", name_part.text)
        if event_type == "publication":
            for text in _dates_issued(origin_info):
                add(event_type, "dateIssued", text, {})
            for edition in origin_info.findall(_m("edition")):
                add(event_type, "edition", edition.text, {})
            for frequency in origin_info.findall(_m("frequency")):
                if frequency.get("authority") is None:
                    add(event_type, "frequency", frequency.text, {})
        for date in origin_info.findall(_m("dateOther")):
            if date.get("type") in ("distribution", "manufacture"):
                add(date.get("type"), "dateOther", date.text, {"type": date.get("type")})
        if event_type == "copyright":
            for date in origin_info.findall(_m("copyrightDate")):
                add(event_type, "copyrightDate", date.text, {})
        for event, event_members in members.items():
            if _EVENTS[event].group_type is not None:
                reader.group(_EVENTS[event].group_type, event_members)


def _languages(reader: _Reader, mods: ET.Element) -> None:
    for language in mods.findall(_m("language")):
        field_name = {None: "language", "translation": "originalLanguage"}.get(language.get("objectPart"))
        if field_name is None:
            continue
        for term in language.findall(_m("languageTerm")):
            code = _clean(term.text)
            if code and term.get("type") == "code" and term.get("authority") == "iso639-2b":
                reader.fields.setdefault(field_name, []).append(reader.classified(ClassifiedValue[str], code))


def _physical_description(reader: _Reader, mods: ET.Element) -> Optional[ClassifiedValue]:
    form = None
    for description in mods.findall(_m("physicalDescription")):
        for element in description.findall(_m("form")):
            text = _clean(element.text)
            if form is None and element.get("authority") == "marcform" and text in FormType._value2member_map_:
                form = reader.classified(ClassifiedValue[FormType], text)
        for note in description.findall(_m("note")):
            if note.get("type") == "physical details":
                reader.value("illustrativeContent", note.text)
    return form


def _series(reader: _Reader, mods: ET.Element) -> None:
    title_fields = {mods_tag: field_name for field_name, mods_tag in SERIES_FIELDS.items()
                    if mods_tag in ("title", "partNumber", "partName")}
    for item in mods.findall(_m("relatedItem")):
        if item.get("type") != "series":
            continue
        members = [_title_info(reader, title_info, GroupType.SERIES_TITLE_INFO.value, title_fields,
                               part_groups=False)
                   for title_info in item.findall(_m("titleInfo"))]
        members += [reader.value("seriesIssn", identifier.text) for identifier in item.findall(_m("identifier"))
                    if identifier.get("type") == "issn" and identifier.get("invalid") != "yes"]
        members += [reader.value("seriesEditor", _name_text(name), AgentValue) for name in item.findall(_m("name"))]
        reader.group(GroupType.SERIES.value, members)


def _fields_of(mods: ET.Element, source: Optional[UUID] = None) -> dict:
    reader = _Reader(source)
    for title_info in mods.findall(_m("titleInfo")):
        # A uniform, abbreviated or alternative title is the catalogue's own
        # access point, not a title printed on the item.
        if title_info.get("type") in (None, "translated"):
            _title_info(reader, title_info)
    _names(reader, mods)
    _origin_infos(reader, mods)
    _languages(reader, mods)
    form = _physical_description(reader, mods)
    for note in mods.findall(_m("note")):
        if note.get("type") == "statement of responsibility":
            reader.value("statementOfResponsibility", note.text)
    _series(reader, mods)
    for identifier in mods.findall(_m("identifier")):
        if identifier.get("type") in ("isbn", "issn") and identifier.get("invalid") != "yes":
            reader.value(identifier.get("type"), identifier.text)
    fields = dict(reader.fields)
    if form is not None:
        fields["form"] = form
    if reader.groups:
        fields["groups"] = reader.groups
    return fields


def read_mods_record(record: ModsRecord) -> MetakatBibliographic:
    """The element `record` describes, its MODS fields read as annotated values."""
    element_type = _ELEMENT_TYPES[DocumentType(record.type)]
    identity = dict(id=record.id, parent_id=record.parent_id,
                    hierarchy=record.hierarchy.value if record.hierarchy else None)
    try:
        mods = _find_mods(ET.fromstring(record.mods))
        if mods is None:
            raise ValueError("no <mods:mods> element")
        fields = _fields_of(mods, record.source.id if record.source else None)
    except (ET.ParseError, ValueError) as error:
        logger.warning("Could not read the MODS of %s %s; keeping it with its identity only: %s",
                       element_type.model_fields["type"].default, record.id, error)
        fields = {}
    return element_type(**identity, **fields)


def read_mods_records(records: Iterable[ModsRecord]) -> List[MetakatBibliographic]:
    """The elements of `records`, in their order."""
    return [read_mods_record(record) for record in records]
