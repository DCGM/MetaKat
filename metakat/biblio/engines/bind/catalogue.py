"""The bibliographic elements a batch comes with, and how the binders fit the scan to them.

A batch may come with its titles, volumes and issues already known: read
from a catalogue (a ProArc package, through metakat/io/mods) or supplied in
the MetaKat JSON. They are the supplied structure, and the binders keep it:

- **Ids.** Every supplied element comes out with its id, its type, its
  hierarchy and its parent, so the consumer can map the result back to its
  records. No supplied element is dropped, even one no page could be given.
- **Counts.** Where a level is supplied, it is complete: the binder makes
  exactly as many units there as are supplied, in their order, splitting or
  joining its own documents to fit (fit_documents, fit_runs).
- **Values.** What the binder reads on a unit's title pages is added to the
  supplied element after its own values (adopt): the supplied ones are
  annotated, the read ones are not, and the exporters prefer the annotated.

Below the lowest supplied level the binder decides alone: a periodical
supplied with its title only gets its volumes and issues as read.
"""
from __future__ import annotations

import dataclasses
import logging
import math
from typing import Callable, List, Optional, Sequence, Tuple

from metakat.biblio.engines.bind.biblio_binding import TitleSpan, normalize_text, title_similarity
from metakat.schemas.base_objects import (
    DocumentType,
    MetakatElement,
    MetakatIO,
    MetakatIssue,
    MetakatPage,
    MetakatSupplement,
    MetakatTitle,
    MetakatVolume,
    Value,
    is_annotated,
)

logger = logging.getLogger(__name__)

_BIBLIOGRAPHIC_TYPES = frozenset((DocumentType.TITLE.value, DocumentType.VOLUME.value, DocumentType.ISSUE.value,
                                  DocumentType.SUPPLEMENT.value))
# The fields that place an element rather than describe it: adopt keeps the
# supplied element's own.
_IDENTITY_FIELDS = frozenset(("type", "id", "parent_id", "hierarchy", "groups"))
# The score of a start the binder adds or keeps where it has no evidence of
# one, only the supplied count to meet.
NO_EVIDENCE = 0.


@dataclasses.dataclass
class Catalogue:
    """The supplied bibliographic elements of a batch, in the order they were supplied."""

    elements: List[MetakatElement] = dataclasses.field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.elements)

    def of(self, kind: type) -> list:
        return [element for element in self.elements if type(element) is kind]

    @property
    def title(self) -> Optional[MetakatTitle]:
        titles = self.of(MetakatTitle)
        return titles[0] if titles else None

    @property
    def volumes(self) -> List[MetakatVolume]:
        return self.of(MetakatVolume)

    @property
    def issues(self) -> List[MetakatIssue]:
        return self.of(MetakatIssue)

    @property
    def supplements(self) -> List[MetakatSupplement]:
        return self.of(MetakatSupplement)


def take_catalogue(metakat_io: MetakatIO) -> Catalogue:
    """Remove the supplied bibliographic elements from `metakat_io` and return them.

    The binder returns them among its own elements, so they must not stay in
    the list it prepends those to."""
    supplied = [element for element in metakat_io.elements if element.type in _BIBLIOGRAPHIC_TYPES]
    if supplied:
        metakat_io.elements = [element for element in metakat_io.elements if element.type not in _BIBLIOGRAPHIC_TYPES]
        logger.info("The batch comes with %d bibliographic element(s): %s", len(supplied),
                    ", ".join(f"{element.type} {element.id}" for element in supplied))
    return Catalogue(supplied)


def adopt(supplied: MetakatElement, read: Optional[MetakatElement]) -> MetakatElement:
    """`supplied` with what was read on its unit added after its own values.

    A list field gets the read values after the supplied ones; a single
    field keeps the supplied value and takes the read one only when it has
    none. The read groups are added to the supplied ones. Identity and place
    are the supplied element's.

    A supplied title that nothing read on the unit resembles is warned
    about: the supplied structure may describe another scan. It is kept all
    the same - the supplied elements are the consumer's."""
    if read is None:
        return supplied
    _warn_if_unlike(supplied, read)
    fields = type(supplied).model_fields
    for field_name in type(read).model_fields:
        if field_name in _IDENTITY_FIELDS or field_name not in fields:
            continue
        values = getattr(read, field_name)
        if values is None:
            continue
        own = getattr(supplied, field_name)
        if isinstance(values, list):
            setattr(supplied, field_name, [*(own or []), *values])
        elif own is None:
            setattr(supplied, field_name, values)
    if read.groups:
        supplied.groups = [*(supplied.groups or []), *read.groups]
    return supplied


# ----------------------------------------------------------------- matching

# Below this title similarity a supplied title and every title read for its
# unit name different works: on the real packages, titles of the same work
# read with OCR errors score 0.8 and up, those of other works 0.3 and below.
UNLIKE_TITLE = 0.35


def _warn_if_unlike(supplied: MetakatElement, read: MetakatElement) -> None:
    own, seen = _texts(getattr(supplied, "title", None)), _texts(getattr(read, "title", None))
    if not own or not seen or _best_similarity(own, seen) >= UNLIKE_TITLE:
        return
    # A short title within a longer one ("Spisy" in "Spisy Boženy Němcové")
    # is the same work.
    normalized = [(normalize_text(a), normalize_text(b)) for a in own for b in seen]
    if any(a and b and (a in b or b in a) for a, b in normalized):
        return
    logger.warning("Supplied %s %s is titled %r, but its pages read %r: the supplied structure may not "
                   "describe this scan; keeping it as supplied", supplied.type, supplied.id, own[0], seen[0])


def _texts(values: Optional[list]) -> List[str]:
    return [value.text for value in values or () if isinstance(value, Value) and value.text]


def _best_similarity(first: List[str], second: List[str]) -> float:
    return max((title_similarity(a, b) for a in first for b in second), default=0.)


def _same_text(first: List[str], second: List[str]) -> bool:
    return bool({normalize_text(text) for text in first} & {normalize_text(text) for text in second})


def volume_affinity(span: TitleSpan, record: MetakatElement) -> float:
    """How well a title-page span names a supplied volume: the similarity of the titles both have, and whether
    a part number both have agrees. 0 when the span reads no title."""
    if span.volume is None or not span.names:
        return 0.
    score = _best_similarity(_texts(span.volume.title), _texts(record.title))
    numbers = (_texts(span.volume.partNumber), _texts(record.partNumber))
    if all(numbers):
        score = (score + (1. if _same_text(*numbers) else 0.)) / 2
    return score


def issue_affinity(span: TitleSpan, record: MetakatElement) -> float:
    """How well a title-page span names a supplied issue: whether the issue numbers both have agree, else the
    issue dates. 0 when they have neither in common."""
    if span.issue is None:
        return 0.
    for field_name in ("partNumber", "dateIssued"):
        pair = (_texts(getattr(span.issue, field_name)), _texts(getattr(record, field_name)))
        if all(pair):
            return 1. if _same_text(*pair) else 0.
    return 0.


# ------------------------------------------------------------- segmentation

def segment(count: int, parts: int, boundary: Sequence[Optional[float]], mandatory: Sequence[bool],
            affinity: Callable[[int, int], float], combine: str = "max") -> Optional[List[int]]:
    """The best way to cut positions 0..count-1 into exactly `parts` consecutive runs, as the runs' starts.

    Position 0 always starts a run. A position p > 0 may start one with the
    score boundary[p]; None forbids it, and mandatory[p] requires it. A run
    also scores how well it fits the supplied element it is cut for, the
    affinity(position, run index) of its positions, combined by max or sum.
    The cut maximizing the total is returned, None when none exists: fewer
    positions than runs, or more mandatory starts than runs allow."""
    if parts < 1 or count < parts:
        return None
    # Where the next mandatory start after each position is: a run may not
    # reach past it.
    next_mandatory = [count] * (count + 1)
    for position in range(count - 1, 0, -1):
        next_mandatory[position - 1] = position if mandatory[position] else next_mandatory[position]
    if sum(mandatory[1:]) > parts - 1:
        return None
    allowed = [position == 0 or boundary[position] is not None for position in range(count)]

    minus = -math.inf
    # best[j][b]: the best total of the first j runs when run j ends before b.
    best = [[minus] * (count + 1) for _ in range(parts + 1)]
    back = [[-1] * (count + 1) for _ in range(parts + 1)]
    best[0][0] = 0.
    for run in range(1, parts + 1):
        ends = [count] if run == parts else [b for b in range(1, count) if allowed[b]]
        for end in ends:
            closing = boundary[end] if end < count else 0.
            fit = minus
            # Walk the run's start back from its end, keeping its affinity.
            for start in range(end - 1, -1, -1):
                score = affinity(start, run - 1)
                fit = score if fit == minus else (max(fit, score) if combine == "max" else fit + score)
                if not allowed[start] or best[run - 1][start] == minus or next_mandatory[start] < end:
                    continue
                total = best[run - 1][start] + fit + closing
                if total > best[run][end]:
                    best[run][end], back[run][end] = total, start
    if best[parts][count] == minus:
        return None
    starts, end = [], count
    for run in range(parts, 0, -1):
        end = back[run][end]
        starts.append(end)
    return starts[::-1]


@dataclasses.dataclass
class Fit:
    """The documents fitted to the supplied units: the documents, and per document the index of the supplied
    unit it holds, None for a document of the binder's own (a supplement). Several documents may hold one unit."""

    documents: List[List[MetakatPage]]
    units: List[Optional[int]]


def _start_score(page: MetakatPage) -> Optional[float]:
    """How strongly a page is the start of a document, by its startsDocument; None when an annotated value says
    it is not one."""
    starts = page.startsDocument
    if starts is None:
        return NO_EVIDENCE
    if is_annotated(starts) and not starts.val:
        return None
    return starts.confidence if starts.val else 1. - starts.confidence


def fit_documents(documents: List[List[MetakatPage]], spans: List[TitleSpan], own: Sequence[bool], records: list,
                  affinity: Callable[[TitleSpan, MetakatElement], float],
                  opening: Optional[Callable[[List[MetakatPage], TitleSpan], MetakatPage]] = None) -> Fit:
    """Cut the scan into exactly as many units as `records`, the n-th unit the n-th record.

    The documents flagged `own` - the supplements the binder found - stay as
    they are, and belong to no record. The others are cut anew, at the
    starts that score best overall: a document's first page, scored by its
    startsDocument; the first page of a title-page span inside a document
    (or the page `opening` walks back to), scored by the span; and, only
    when those are too few, the other pages, scored by their startsDocument.
    A unit also scores how well the spans in it name its record rather than
    any other (`affinity`): a span adds how much better it names the unit's
    record than the best of the others, so a span naming another record
    counts against the unit, and one naming all records alike counts for
    none.
    An annotated start is always one, an annotated non-start never. The
    pages' startsDocument is set to agree with the cut.

    When the scan cannot be cut so - fewer pages than records, or more
    annotated starts than records - its documents are kept, and given to
    the records in order as far as they go; a record left over holds no
    page."""
    pages = [page for document, is_own in zip(documents, own) if not is_own for page in document]
    if not pages:
        return Fit(documents, [None] * len(documents))
    first_of_document = {document[0].id for document, is_own in zip(documents, own) if not is_own}
    by_id = {page.id: page for page in pages}
    candidates = {pages[0].id: 0.}
    for page in pages[1:]:
        if page.id in first_of_document and (score := _start_score(page)) is not None:
            candidates[page.id] = score
    document_of = {page.id: index for index, document in enumerate(documents) for page in document}
    for span in spans:
        if span.pages[0].id not in by_id or not span.opens:
            continue
        start = span.pages[0]
        if opening is not None:
            start = opening(documents[document_of[start.id]], span)
        if start.id in by_id and start.id != pages[0].id:
            score = _start_score(start)
            if score is not None:
                candidates[start.id] = max(candidates.get(start.id, NO_EVIDENCE), span.score, score)
    if len(candidates) < len(records):
        for page in pages[1:]:
            score = _start_score(page)
            if page.id not in candidates and score is not None:
                candidates[page.id] = score

    order = sorted(candidates, key=lambda page_id: by_id[page_id].batch_index)
    position_of = {page_id: index for index, page_id in enumerate(order)}
    mandatory = [False] + [is_annotated(by_id[page_id].startsDocument) and by_id[page_id].startsDocument.val
                           for page_id in order[1:]]
    boundary = [None if position == 0 else candidates[page_id] for position, page_id in enumerate(order)]
    # A position covers the pages from its candidate to the next one, and
    # the spans starting there.
    contrast = [[0.] * len(records) for _ in order]
    for span in spans:
        if span.pages[0].id not in by_id or not span.names:
            continue
        covering = max(index for index, page_id in enumerate(order)
                       if by_id[page_id].batch_index <= span.start)
        scores = [affinity(span, record) for record in records]
        for record_index, score in enumerate(scores):
            others = max((other for index, other in enumerate(scores) if index != record_index), default=0.)
            contrast[covering][record_index] += score - others
    starts = segment(len(order), len(records), boundary, mandatory,
                     lambda position, record_index: contrast[position][record_index], combine="sum")
    if starts is None:
        logger.warning("The scan cannot be cut into the %d supplied unit(s); keeping its %d document(s) and "
                       "giving them to the supplied units in order", len(records), own.count(False))
        units, next_record = [], 0
        for is_own in own:
            units.append(None if is_own else min(next_record, len(records) - 1))
            next_record += not is_own
        return Fit(documents, units)

    start_pages = {order[position] for position in starts}
    record_of_start = {order[position]: index for index, position in enumerate(starts)}
    for page in pages[1:]:
        if is_annotated(page.startsDocument):
            continue
        was = page.id in first_of_document
        now = page.id in start_pages
        if was != now:
            score = candidates.get(page.id, NO_EVIDENCE)
            page.startsDocument = (now, score if now else 1. - score)
    added = len(start_pages - first_of_document)
    removed = len((first_of_document - start_pages) & set(order))
    if added or removed:
        logger.info("Fitting the scan to %d supplied unit(s): %d start(s) added, %d removed",
                    len(records), added, removed)

    fitted: List[List[MetakatPage]] = []
    units: List[Optional[int]] = []
    record = 0
    for document, is_own in zip(documents, own):
        if is_own:
            fitted.append(document)
            units.append(None)
            continue
        for page in document:
            if page.id in record_of_start:
                record = record_of_start[page.id]
                fitted.append([])
                units.append(record)
            elif not fitted or units[-1] is None:
                # A unit going on after a supplement inside it.
                fitted.append([])
                units.append(record)
            fitted[-1].append(page)
    document_of_page = {page.id: index for index, document in enumerate(fitted) for page in document}
    for span in spans:
        span.document = document_of_page[span.pages[0].id]
    return Fit(fitted, units)


def fit_runs(count: int, parts: int, boundary: Sequence[float],
             affinity: Callable[[int, int], float]) -> Optional[List[Tuple[int, int]]]:
    """Positions 0..count-1 - the issues of a periodical in scan order - cut into exactly `parts` runs, as
    (start, end) pairs, end exclusive. The affinity of a run is the sum of its positions'. None when there
    are fewer positions than runs."""
    starts = segment(count, parts, [None, *boundary[1:]], [False] * count, affinity, combine="sum")
    if starts is None:
        return None
    return list(zip(starts, [*starts[1:], count]))
