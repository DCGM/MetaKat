"""The biblio binder of monograph scans: one monograph, several unrelated monographs, or one multipart monograph.

A monograph scan never holds periodicals, two multipart monographs, or a
multipart monograph next to other monographs, so whether the scan is one
multipart monograph is one decision for all of its documents (is_multipart).
Every bottom-level document becomes one volume: a `monograph` volume without a
parent, or a part, a `multipart` volume under the one title of the work. Where
a document of a multipart scan holds two parts, each with its title page, it is
split on the later one. Who decides where the parts begin is configured
(`multipart_boundaries`, MultipartBoundaries). A document the core tells is a
supplement's - a map, an atlas, plates issued with a volume - is a supplement
under the volume before it, split off the volume's document in any scan (NDK
monograph DMF). Reading the scan and writing the result are shared with the
periodical binder (biblio_binding).
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from enum import Enum
from typing import Any, List, Optional, Tuple
from uuid import uuid4

from metakat.biblio.engines.bind.bilbio_bind_engine import BiblioBindEngine
from metakat.biblio.engines.bind.catalogue import Catalogue, adopt, fit_documents, take_catalogue, volume_affinity
from metakat.biblio.engines.bind.biblio_binding import (
    Scan,
    TitleSpan,
    authoritative_spans,
    different_supplements,
    different_titles,
    move_set_isbns,
    part_paths,
    read_scan,
    same_part,
    split_documents,
    SPLIT_MINIMUM_SCORE,
    title_from,
    write_scan,
)
from metakat.schemas.base_objects import (
    HierarchyType,
    MetakatElement,
    MetakatIO,
    MetakatPage,
    MetakatSupplement,
    MetakatVolume,
    PageType,
    is_annotated,
)

logger = logging.getLogger(__name__)


# The share of the documents named by a title page that must read a part
# number or name for the scan to be one multipart monograph (is_multipart).
PART_MINIMUM_SHARE = 0.5
# The page types of a volume's opening before its title page, and those that
# can stand anywhere around it, for where a part found inside a document
# begins (opening_start).
OPENING_PAGE_TYPES = frozenset((PageType.FRONT_COVER, PageType.FRONT_END_PAPER, PageType.FRONT_END_SHEET,
                                PageType.FRONT_JACKET, PageType.FRONTISPIECE))
NEUTRAL_PAGE_TYPES = frozenset((PageType.BLANK, PageType.COVER, PageType.JACKET, PageType.SPINE,
                                PageType.EDGE, PageType.FLY_LEAF, PageType.CALIBRATION_TABLE))


class MultipartBoundaries(str, Enum):
    """Who decides where the parts of a multipart monograph begin: the `multipart_boundaries`
    of the binder's configuration.

    - `page_type` (the default): the page-type stage's document starts are
      right; the binder only adds the start of a part it finds inside a
      document (split_documents).
    - `binder`: the binder decides alone, from the title pages read: the
      page-type stage's starts are ignored, except annotated ones, and the
      scan is split where a title page opens another part (own_documents).
    """

    PAGE_TYPE = "page_type"
    BINDER = "binder"


def opening_start(document: List[MetakatPage], span: TitleSpan, opened: List[TitleSpan]) -> MetakatPage:
    """The first page of the opening run before a title page: where a book whose title page it is begins.

    A volume is scanned front cover, end papers, frontispiece, half-title,
    title page, so the pages right before its title page belong to it.
    Walking back from the title page over pages of opening types (front
    cover, end papers, front jacket, frontispiece), over the pages of the
    spans that describe this part without opening one - its half-title,
    series title page - and over neutral pages (blank, cover, fly leaf, ...),
    the start is the earliest opening page reached; a neutral page before it
    may close the previous volume, so stays there. Without an opening page the
    title page itself starts. The walk stops at a page of any other type - a
    back cover closes the previous volume - and never reaches the open part's
    other spans (`opened`)."""
    leading = []
    for earlier in reversed(opened):
        if earlier.opens or not same_part(earlier, span):
            break
        leading.append(earlier)
    rest = opened[:len(opened) - len(leading)]
    limit = rest[-1].end if rest else document[0].batch_index - 1
    leading_pages = {page.id for earlier in leading for page in earlier.pages}
    by_index = {page.batch_index: page for page in document}
    start = span.pages[0]
    index = span.start - 1
    while index > limit and index in by_index:
        page = by_index[index]
        kind = page.pageType.text if page.pageType is not None else None
        if kind in OPENING_PAGE_TYPES or page.id in leading_pages:
            start = page
        elif kind not in NEUTRAL_PAGE_TYPES:
            break
        index -= 1
    return start


def same_unit(first: TitleSpan, second: TitleSpan) -> bool:
    """Whether two spans read the same part (same_part), neither being a supplement's that the other's is not
    (different_supplements).

    A span that reads no part is among any part, but not of a work with
    another title (different_titles): a scan of two books bound together,
    one without a part number, holds two works, not one part."""
    if different_supplements(first, second) or not same_part(first, second):
        return False
    reads_no_part = any(span.volume is None or not part_paths(span.volume) for span in (first, second))
    return not (reads_no_part and different_titles(first, second))


_ROMAN = re.compile(r"M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
_ROMAN_DIGITS = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def printed_page_number(page: MetakatPage, observed: Mapping) -> Optional[Tuple[str, int]]:
    """The number printed on a page, as (numeral system, value); None when none was read on it.

    Only a number found on the page counts - one with geometry in `observed`
    (detection_to_bbox); a label the NDK pagination supplied has none. A
    number with a letter suffix or brackets is not a plain page of the
    sequence."""
    value = page.pageNumber
    if value is None or value.id not in observed:
        return None
    text = value.text.strip()
    if text.isdigit():
        return "arabic", int(text)
    if text and _ROMAN.fullmatch(text.upper()):
        total, previous = 0, 0
        for character in reversed(text.upper()):
            digit = _ROMAN_DIGITS[character]
            total, previous = (total - digit, previous) if digit < previous else (total + digit, digit)
        return "roman", total
    return None


def resumed_page(volume_pages: List[MetakatPage], pages: List[MetakatPage],
                 observed: Mapping) -> Optional[MetakatPage]:
    """The first of `pages` - those after a supplement's title page - where the numbering of the volume
    before it resumes: the volume enveloping a supplement bound into it.

    The volume's last printed number before the supplement is continued by a
    page printing a higher number of the same numeral system, higher by at
    most the scans between them: the supplement's leaves do not advance the
    volume's numbering, so a supplement paginated on its own (1, 2, ...) or
    a page beyond reach does not continue it. None when the volume printed no
    number before the supplement, or nothing continues it."""
    last = next(((page, number) for page in reversed(volume_pages)
                 if (number := printed_page_number(page, observed)) is not None), None)
    if last is None:
        return None
    (last_page, (system, value)) = last
    for page in pages:
        number = printed_page_number(page, observed)
        if number is not None and number[0] == system and \
                value < number[1] <= value + page.batch_index - last_page.batch_index:
            return page
    return None


def own_documents(scan: Scan) -> List[List[MetakatPage]]:
    """The scan's documents as the binder alone decides them, before any part is found inside one.

    The page-type stage's starts are dropped, except annotated ones and the
    first page's, so the scan is one document between annotated starts;
    split_documents then starts a part where a title page opens one. The
    spans are renumbered to these documents."""
    documents: List[List[MetakatPage]] = []
    for page in scan.pages:
        if not documents or (is_annotated(page.startsDocument) and page.startsDocument.val):
            documents.append([])
        documents[-1].append(page)
    document_of_page = {page.id: index for index, document in enumerate(documents) for page in document}
    for span in scan.spans:
        span.document = document_of_page[span.pages[0].id]
    return documents


def _drop_page_type_starts(documents: List[List[MetakatPage]], spans: List[TitleSpan]) -> None:
    # The binder decided the documents alone: a page-type start inside one is
    # no start, with the confidence of the span naming the document, or
    # SPLIT_MINIMUM_SCORE when none does.
    for document, winner in zip(documents, authoritative_spans(documents, spans)):
        confidence = winner.score if winner is not None else SPLIT_MINIMUM_SCORE
        for page in document[1:]:
            if page.startsDocument is not None and page.startsDocument.val and not is_annotated(page.startsDocument):
                page.startsDocument = (False, confidence)


class BiblioBindEngineMonograph(BiblioBindEngine):
    CONFIG_KEYS = BiblioBindEngine.CONFIG_KEYS | {"multipart_boundaries"}
    multipart_boundaries = MultipartBoundaries.PAGE_TYPE

    def __init__(self, config: Mapping[str, Any], core_config: Mapping[str, Any]):
        super().__init__(config, core_config)
        boundaries = self.config.get("multipart_boundaries", MultipartBoundaries.PAGE_TYPE.value)
        if boundaries not in MultipartBoundaries._value2member_map_:
            raise ValueError(f"Biblio bind config multipart_boundaries must be one of "
                             f"{', '.join(MultipartBoundaries._value2member_map_)}, not {boundaries!r}")
        self.multipart_boundaries = MultipartBoundaries(boundaries)

    def process(self, batch_dir: str, metakat_io: MetakatIO) -> MetakatIO:
        scan = read_scan(self.core_engine, batch_dir, metakat_io)
        catalogue = take_catalogue(scan.metakat_io)
        return write_scan(scan, self.bind(scan, catalogue))

    @staticmethod
    def is_multipart(scan: Scan) -> bool:
        """Whether the scan is one multipart monograph rather than monographs.

        At least PART_MINIMUM_SHARE of the documents named by a title page
        read a part number or part name, or the ISBN of a whole set - which
        a book prints only as one volume of a work in several. A share rather
        than one reading keeps a stray part number from making unrelated
        monographs one work, while a multipart scan needs only every other part
        to show its number. A set ISBN does not split a document (split_documents
        reads parts only): it says the book is a volume, not where one begins."""
        def volume_of_a_set(span: TitleSpan) -> bool:
            return span.part or any(value.id in scan.set_isbn_ids for value in span.volume.isbn or ())

        # A supplement is no part of the work, so neither counts nor is counted.
        named = [[s for s in scan.spans if s.document == index and s.names and not s.supplement]
                 for index in range(len(scan.documents))]
        named = [document for document in named if document]
        if not named:
            return False
        parts = sum(any(volume_of_a_set(span) for span in document) for document in named)
        return parts / len(named) >= PART_MINIMUM_SHARE

    def bind(self, scan: Scan, catalogue: Optional[Catalogue] = None) -> List[MetakatElement]:
        """One volume or supplement per document, named by its authoritative span; the parts of a multipart scan
        under one title.

        In a multipart scan a document holding two parts is first split
        (split_documents); with `multipart_boundaries` `binder`, the documents
        split are the binder's own (own_documents). In any scan a supplement
        left in the document of its volume is split off, starting at the
        opening before its title page (opening_start), and so are two
        supplements with titles that do not agree, however close. Every page of
        a document goes to its unit; a document no span names gets an unnamed
        volume. A supplement stands under the volume before it, or after it
        when it comes first; a scan without a volume has none to belong to,
        so its supplements are volumes. Returns the title, when there is one,
        then the volumes and supplements in document order. The title takes the
        ISBNs of the whole work; a monograph that is not multipart has no unit
        they describe, so they are dropped.

        Supplied volumes (catalogue) are the scan's volumes, in their order:
        the documents are cut to exactly as many (fit_documents), each keeps
        its supplied element with what was read on it added (adopt), and a
        supplied title makes the scan one multipart work under it. Supplied
        periodical structure is no monograph's: it is returned as supplied."""
        catalogue = catalogue or Catalogue()
        records, title_record, passed = catalogue.volumes, catalogue.title, list(catalogue.supplements)
        if catalogue.issues or any(element.hierarchy == HierarchyType.PERIODICAL.value
                                   for element in (*records, *([title_record] if title_record else []))):
            logger.warning("The batch comes with a periodical's structure, which the monograph binder does not "
                           "place; returning it as supplied and binding the scan as read")
            records, title_record, passed = [], None, list(catalogue.elements)
        if records or title_record is not None:
            multipart = title_record is not None
        else:
            multipart = self.is_multipart(scan)
        hierarchy = HierarchyType.MULTIPART if multipart else HierarchyType.MONOGRAPH
        documents = scan.documents
        if multipart:
            if self.multipart_boundaries is MultipartBoundaries.BINDER:
                documents = own_documents(scan)
            documents = split_documents(documents, scan.spans, lambda span: span.part or span.supplement, same_unit,
                                        "part", opening_start, different_unit=different_supplements)
            if self.multipart_boundaries is MultipartBoundaries.BINDER:
                _drop_page_type_starts(documents, scan.spans)
        else:
            documents = split_documents(documents, scan.spans, lambda span: span.supplement,
                                        lambda first, second: not different_supplements(first, second),
                                        "supplement", opening_start, different_unit=different_supplements)
        winners = authoritative_spans(documents, scan.spans)
        supplements = [winner is not None and winner.supplement for winner in winners]
        if all(supplements):
            supplements = [False] * len(winners)
        record_of = [None] * len(documents)
        if records:
            fit = fit_documents(documents, scan.spans, supplements, records, volume_affinity,
                                lambda document, span: opening_start(document, span, []))
            documents, record_of = fit.documents, fit.units
            winners = authoritative_spans(documents, scan.spans)
            supplements = [record is None for record in record_of]
        logger.info(f"Binding {supplements.count(False)} {hierarchy.value} volume document(s) and "
                    f"{sum(supplements)} supplement(s)")
        units: List[MetakatElement] = []
        read_volumes: List[MetakatVolume] = []
        for document, winner, supplement, record in zip(documents, winners, supplements, record_of):
            if supplement:
                # Everything read on its title page but the parts, with its own number and name.
                unit = winner.supplement_unit
            elif record is not None:
                unit = records[record]
                if winner is not None:
                    read_volumes.append(winner.volume)
                    adopt(unit, winner.volume)
                    if unit.id not in scan.anchors and winner.volume.id in scan.anchors:
                        scan.anchors[unit.id] = scan.anchors[winner.volume.id]
                if unit.hierarchy is None:
                    unit.hierarchy = hierarchy
            else:
                unit = winner.volume if winner is not None else MetakatVolume(id=uuid4())
                unit.hierarchy = hierarchy
                read_volumes.append(unit)
            for page in document:
                page.parent_id = unit.id
            units.append(unit)
        volumes = list({id(unit): unit for unit in units if isinstance(unit, MetakatVolume)}.values())
        observed = scan.metakat_io.detection_to_bbox or {}
        for index, unit in enumerate(units):
            if not isinstance(unit, MetakatSupplement):
                continue
            # DMF: a supplement scanned with a volume belongs to that volume.
            before = next((other for other in reversed(range(index)) if isinstance(units[other], MetakatVolume)), None)
            if before is None:
                unit.parent_id = next(other for other in units[index:] if isinstance(other, MetakatVolume)).id
                continue
            host = units[before]
            unit.parent_id = host.id
            # A supplement bound into its volume: the volume's pages after it
            # are the volume's again.
            title_end = max(span.end for span in scan.spans if span.document == index and span.supplement)
            after = [page for page in documents[index] if page.batch_index > title_end]
            # The volume's pages so far, those it resumed after an earlier supplement included.
            host_pages = [page for page in scan.pages
                          if page.parent_id == host.id and page.batch_index < documents[index][0].batch_index]
            resumed = resumed_page(host_pages, after, observed)
            if resumed is not None:
                logger.info("Volume %s resumes on page %s after supplement %s bound into it",
                            host.id, resumed.id, unit.id)
                for page in after[after.index(resumed):]:
                    page.parent_id = host.id
        title = title_from(read_volumes, HierarchyType.MULTIPART) if multipart else None
        if title_record is not None:
            title = adopt(title_record, title)
        # Every title page may print the set's ISBN, not only the one naming its volume.
        read = [span.volume for span in scan.spans if span.volume is not None and not span.supplement]
        move_set_isbns([*volumes, *(volume for volume in read if all(volume is not v for v in volumes))],
                       title, scan.set_isbn_ids)
        # A supplied volume no page could be given is still returned.
        units = list({id(unit): unit for unit in [*units, *records]}.values())
        if title is None:
            return [*units, *passed]
        for volume in volumes:
            volume.parent_id = title.id
        return [title, *units, *passed]
