"""What MetaKat field maps to which MODS element, shared by the MODS writer
and reader so that both directions of the mapping are kept side by side.

Only data lives here: namespaces, the MARC relator codes of the agent fields,
the titleInfo leaves, and the MODS section each field of a unit is written in.
How a section is written is writer.py's business, how it is read reader.py's.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

from dataclasses import dataclass
from typing import Optional

from metakat.schemas.base_objects import DocumentType, GroupType, MetakatElement

MODS_NS = "http://www.loc.gov/mods/v3"
PROVENANCE_NS = "https://github.com/DCGM/MetaKat/ns/provenance/1.0"
# The minor version of the provenance format: additions keep PROVENANCE_NS.
PROVENANCE_VERSION = "1.1"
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
AFFILIATION_FIELDS = ("affiliation", "affiliationTocPage")
TERMS_FIELDS = ("termsOfAddress", "termsOfAddressTocPage")
DATE_FIELDS = ("nameDate", "nameDateTocPage")
DESCRIPTION_FIELDS = ("nameDescription", "nameDescriptionTocPage")
# What a <name> holds besides the names in their roles.
NAME_DETAIL_FIELDS = (*TERMS_FIELDS, *DATE_FIELDS, *AFFILIATION_FIELDS, *DESCRIPTION_FIELDS)


TITLE_LEAF = {
    "title": "title", "subTitle": "subTitle", "partNumber": "partNumber", "partName": "partName",
    "titleTocPage": "title", "subTitleTocPage": "subTitle", "partNumberTocPage": "partNumber",
}


@dataclass(frozen=True)
class OriginInfoEvent:
    """One eventType of <originInfo> and where each of its fields sits in it.

    A field's path is ("place",) for <place><placeTerm type="text">, ("agent",)
    for <agent><namePart> (MODS 3.8; 3.6 and earlier have <publisher>), a
    ("statement", field) for a phrase printed instead of that field's name,
    written as an agent too, and (tag, attributes) for a leaf of its own.
    `group_type` is the group that binds the fields of one event, None when
    nothing binds them; `role` is the agent's roleTerm.
    """
    event_type: str
    group_type: Optional[str]
    role: Optional[str]
    fields: dict


ORIGIN_INFO_EVENTS = (
    OriginInfoEvent("publication", GroupType.ORIGIN_INFO_PUBLICATION.value, "publisher", {
        "placeTerm": ("place",), "publisher": ("agent",), "publisherStatement": ("statement", "publisher"),
        "dateIssued": ("dateIssued", {}), "edition": ("edition", {}), "frequency": ("frequency", {}),
    }),
    OriginInfoEvent("distribution", GroupType.ORIGIN_INFO_DISTRIBUTION.value, "distributor", {
        "distributionPlaceTerm": ("place",), "distributor": ("agent",),
        "distributionDate": ("dateOther", {"type": "distribution"}),
    }),
    OriginInfoEvent("manufacture", GroupType.ORIGIN_INFO_MANUFACTURE.value, "manufacturer", {
        "manufacturePlaceTerm": ("place",), "manufacturePublisher": ("agent",),
        "manufacturePublisherStatement": ("statement", "manufacturePublisher"),
        "manufactureDate": ("dateOther", {"type": "manufacture"}),
    }),
    # No group type binds a copyright date to anything: each is its own event.
    OriginInfoEvent("copyright", None, None, {"copyrightDate": ("copyrightDate", {})}),
)

# The fields of a <relatedItem type="series">, by the MODS element each is.
SERIES_FIELDS = {
    "seriesName": "title", "seriesPartNumber": "partNumber", "seriesPartName": "partName",
    "seriesIssn": "identifier", "seriesEditor": "name",
}


REAL_NAME_NOTES = {"publisher": "Skutečný nakladatel", "manufacturePublisher": "Skutečný tiskař"}


# Which MODS section each field is written in, per base. None marks a field
# with no MODS element. Every field of the base must be listed: an unlisted
# one fails the export rather than being silently left out.
COMMON_SECTIONS = {
    "type": None, "id": None, "parent_id": None, "groups": None, "email": None,
    "title": "titleInfo", "subTitle": "titleInfo", "partNumber": "titleInfo",
    **{field_name: "name" for field_name in AGENT_FIELDS}, "etal": "name",
    "language": "language",
}
BIBLIOGRAPHIC_SECTIONS = {
    **COMMON_SECTIONS,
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
INTERNAL_PART_SECTIONS = {
    **COMMON_SECTIONS,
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


def sections_of(element: MetakatElement) -> dict:
    return INTERNAL_PART_SECTIONS if element.type in INTERNAL_PART_TYPES else BIBLIOGRAPHIC_SECTIONS


def section_order(model: type) -> list[str]:
    """The MODS sections of a unit, in the order its model declares their fields.

    The record's identity fields lead the model but not a MODS record, so their
    elements have the fixed places the DMF tables give them instead: <genre>
    right after <name> unless a field puts it elsewhere, <identifier> before
    the <part> elements - or last if there are none - and <recordInfo> last.
    """
    internal = model.model_fields["type"].default in INTERNAL_PART_TYPES
    sections = INTERNAL_PART_SECTIONS if internal else BIBLIOGRAPHIC_SECTIONS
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
