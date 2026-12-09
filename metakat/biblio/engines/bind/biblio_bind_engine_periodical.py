"""The biblio binder of periodical scans: the volumes and issues of one periodical.

A periodical scan holds one periodical and nothing else, in scan order: a
volume, its issues, the next volume, its issues. Every bottom-level document
is therefore an issue. A document holding two issues, each with its title
page, is split on the later one. The volumes are contiguous runs of issues,
told apart by the volume number or year read on the issues' title pages, and
all of them go under the one title of the periodical. A document the core
tells is a supplement's is a supplement: under the issue whose number it
reads, otherwise under its volume (NDK DMF). Reading the scan and
writing the result are shared with the monograph binder (biblio_binding).

Following the NDK periodical DMF, an issue keeps the title printed on it, the
periodical's title is the one its issues agree on, and a volume is described
by its number and year only: a volume title distinct from the periodical's is
rare and cannot be told apart from it.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import re
from typing import Callable, Container, Dict, Hashable, List, Optional, Tuple

from uuid import uuid4

from metakat.biblio.engines.bind.bilbio_bind_engine import BiblioBindEngine
from metakat.biblio.engines.bind.catalogue import (
    Catalogue,
    adopt,
    fit_documents,
    fit_runs,
    issue_affinity,
    take_catalogue,
)
from metakat.biblio.engines.bind.biblio_binding import (
    Scan,
    TitleSpan,
    agreed_events,
    authoritative_spans,
    different_issue,
    different_supplements,
    kept,
    normalize_text,
    read_scan,
    same_issue,
    split_documents,
    texts_match,
    title_similarity,
    write_scan,
)
from metakat.schemas.base_objects import (
    GroupType,
    HierarchyType,
    MetakatElement,
    MetakatIO,
    MetakatIssue,
    MetakatSupplement,
    MetakatTitle,
    MetakatVolume,
    Value,
)

logger = logging.getLogger(__name__)



def reads_issue(span: TitleSpan) -> bool:
    """Whether a span reads what makes an issue its own: an issue number or date, a volume number or year,
    or that it is a supplement."""
    return span.periodical or span.supplement


def same_unit(first: TitleSpan, second: TitleSpan) -> bool:
    """Whether two spans read the same issue or supplement: not different_supplements, and same_issue."""
    return not different_supplements(first, second) and same_issue(first, second)


def different_unit(first: TitleSpan, second: TitleSpan) -> bool:
    """Whether two spans read different issues or supplements, which splits however close they are: a cover,
    a second sheet or a repeated masthead of one issue reads the same numbering or none, and issues and
    supplements are often only a few pages long."""
    return different_supplements(first, second) or different_issue(first, second)


def belongs_to(supplement: TitleSpan, issue: TitleSpan) -> bool:
    """Whether a supplement belongs to an issue: the issue number both read agrees, else the issue date both
    read; with neither read by both, it does not."""
    for field_name in ("partNumber", "dateIssued"):
        readings = [getattr(span.issue, field_name) if span.issue is not None else None
                    for span in (supplement, issue)]
        if all(reading is not None for reading in readings):
            return texts_match(*readings)
    return False


def unit_of(winner: Optional[TitleSpan]):
    """The issue a document's authoritative span names, or its supplement when the span is one's.

    A supplement has its own number, date and name only, never those of the
    issue it belongs to: the DMF fills a supplement's <originInfo> only where
    it differs from the issue's. The DMF gives a frequency to the
    periodical's title and a supplement, not to an issue: an issue's
    frequency is left to the title (periodical_title)."""
    if winner is not None and winner.supplement:
        return winner.supplement_unit if winner.supplement_unit is not None else MetakatSupplement(id=uuid4())
    issue = winner.issue if winner is not None and winner.issue is not None else MetakatIssue(id=uuid4())
    issue.frequency = None
    return issue


class BiblioBindEnginePeriodical(BiblioBindEngine):
    def process(self, batch_dir: str, metakat_io: MetakatIO) -> MetakatIO:
        scan = read_scan(self.core_engine, batch_dir, metakat_io, periodical=True)
        catalogue = take_catalogue(scan.metakat_io)
        return write_scan(scan, self.bind(scan, catalogue))

    def bind(self, scan: Scan, catalogue: Optional[Catalogue] = None) -> List[MetakatElement]:
        """One issue or supplement per document, named by its authoritative span; the volumes; the title.

        A document holding two issues is first split (split_documents). Every
        page of a document goes to its issue; a document no span names gets an
        unnamed issue. Returns the title, the volumes, then the issues in
        document order.

        Supplied structure (catalogue) is kept, each element with what was
        read on it added (adopt). Supplied issues are the scan's issues, in
        their order: the documents are cut to exactly as many
        (fit_documents), and the issues stay under their supplied volumes.
        Supplied volumes without their issues are the scan's volumes: the
        issues found are cut into exactly as many runs (fit_runs). A supplied
        title is the periodical's. Supplied monograph structure is no
        periodical's: it is returned as supplied."""
        catalogue = catalogue or Catalogue()
        title_record, volume_records, issue_records = catalogue.title, catalogue.volumes, catalogue.issues
        passed = list(catalogue.supplements)
        if any(element.hierarchy not in (None, HierarchyType.PERIODICAL.value)
               for element in (*volume_records, *([title_record] if title_record else []))):
            logger.warning("The batch comes with a monograph's structure, which the periodical binder does not "
                           "place; returning it as supplied and binding the scan as read")
            title_record, volume_records, issue_records, passed = None, [], [], list(catalogue.elements)
        documents = split_documents(scan.documents, scan.spans, reads_issue, same_unit, "issue",
                                    different_unit=different_unit)
        winners = authoritative_spans(documents, scan.spans)
        record_of: List[Optional[int]] = [None] * len(documents)
        if issue_records:
            supplements = [winner is not None and winner.supplement for winner in winners]
            fit = fit_documents(documents, scan.spans, supplements, issue_records, issue_affinity)
            documents, record_of = fit.documents, fit.units
            winners = authoritative_spans(documents, scan.spans)
        logger.info(f"Binding {len(documents)} issue document(s)")
        issues: List[MetakatElement] = []
        for document, winner, record in zip(documents, winners, record_of):
            if record is None:
                issue = unit_of(winner)
            else:
                issue = issue_records[record]
                if winner is not None and winner.issue is not None and not winner.supplement:
                    winner.issue.frequency = None
                    adopt(issue, winner.issue)
                    if issue.id not in scan.anchors and winner.issue.id in scan.anchors:
                        scan.anchors[issue.id] = scan.anchors[winner.issue.id]
            for page in document:
                page.parent_id = issue.id
            issues.append(issue)
        readings = [volume_reading(winner) for winner in winners]
        runs = self._volumes(issues, record_of, readings, volume_records, issue_records)
        volumes = []
        for volume, members in runs:
            for position, index in enumerate(members):
                if record_of[index] is None or issues[index].parent_id not in {v.id for v in volume_records}:
                    issues[index].parent_id = volume.id
                if isinstance(issues[index], MetakatSupplement):
                    # DMF: a supplement of an issue stands under it, one of the volume replaces an issue.
                    owner = next((other for other in reversed(members[:position])
                                  if not isinstance(issues[other], MetakatSupplement)
                                  and winners[other] is not None and belongs_to(winners[index], winners[other])), None)
                    if owner is not None:
                        issues[index].parent_id = issues[owner].id
            volumes.append(volume)
        logger.info(f"Bound {len(issues)} issue document(s) in {len(volumes)} volume(s)")
        title = periodical_title(scan.spans, scan.detection_to_bbox)
        if title_record is not None:
            title = adopt(title_record, title)
        # A supplied unit no page could be given is still returned.
        volumes = list({id(volume): volume for volume in [*volumes, *volume_records]}.values())
        issues = list({id(issue): issue for issue in [*issues, *issue_records]}.values())
        for volume in volumes:
            volume.parent_id = title.id
        return [title, *volumes, *issues, *passed]

    @staticmethod
    def _volumes(issues: List[MetakatElement], record_of: List[Optional[int]],
                 readings: List[Optional[VolumeReading]], volume_records: List[MetakatVolume],
                 issue_records: List[MetakatIssue]) -> List[Tuple[MetakatVolume, List[int]]]:
        """The volumes and, per volume, the documents in it.

        Supplied issues under supplied volumes keep them: a volume holds its
        issues' documents and the supplements between them. Supplied volumes
        without their issues take the runs the issues are cut into, exactly
        as many (fit_runs); without supplied volumes, the runs are as read
        (volume_runs). A supplied volume takes what its run read (adopt)."""
        volume_ids = {volume.id: volume for volume in volume_records}
        if issue_records and volume_records and all(issue.parent_id in volume_ids for issue in issue_records):
            members: Dict[int, List[int]] = {id(volume): [] for volume in volume_records}
            current = None
            for index, record in enumerate(record_of):
                if record is not None:
                    current = volume_ids[issue_records[record].parent_id]
                elif current is None:
                    current = volume_ids[issue_records[0].parent_id]
                members[id(current)].append(index)
            result = []
            for volume in volume_records:
                run = VolumeRun()
                for index in members[id(volume)]:
                    run.add(index, readings[index])
                result.append((adopt(volume, run.volume()) if run.readings else volume, members[id(volume)]))
            return result
        read_runs = volume_runs(readings)
        if not volume_records:
            return [(run.volume(), run.issues) for run in read_runs]
        read_starts = {run.issues[0] for run in read_runs}
        cut = fit_runs(len(issues), len(volume_records), [1. if index in read_starts else 0.
                                                          for index in range(len(issues))],
                       lambda index, volume: _volume_affinity(readings[index], volume_records[volume]))
        if cut is None:
            logger.warning("The %d issue document(s) cannot be cut into the %d supplied volume(s); giving one to "
                           "each in order", len(issues), len(volume_records))
            cut = [(index, index + 1) for index in range(len(issues))]
        result = []
        for volume, (start, end) in zip(volume_records, cut):
            run = VolumeRun()
            for index in range(start, end):
                run.add(index, readings[index])
            result.append((adopt(volume, run.volume()) if run.readings else volume, run.issues))
        return result


def _volume_affinity(reading: Optional[VolumeReading], volume: MetakatVolume) -> float:
    """How well one issue's volume reading agrees with a supplied volume: the share of the number and year both
    have that agree; 0 when they have none in common."""
    if reading is None:
        return 0.
    compared = []
    for read, supplied, key in ((reading.number, volume.partNumber, volume_number),
                                (reading.year, volume.dateIssued, volume_years)):
        if read is not None and supplied:
            compared.append(any(_same(key(read.text), key(value.text)) for value in supplied))
    return sum(compared) / len(compared) if compared else 0.


# --- the periodical's title ---------------------------------------------------


def periodical_title(spans: List[TitleSpan], located: Container = ()) -> MetakatTitle:
    """The title of the periodical: the title its title pages agree on most; unnamed when none reads one.

    A scan holds one periodical, so every title read on any of its title
    pages is a reading of that one title, or an outlier: a misread title, a
    subtitle or heading taken for it. A reading the core located on its page
    (its value id in `located`, the scan's detection_to_bbox) outranks one it
    did not: a title not printed on the page may be the model's, not the
    page's. Each reading is scored by its mean
    similarity to the most similar half of the others (title_similarity),
    so a minority of outliers does not lower the score of a good reading.
    The highest score wins, the more confident reading on a tie. The title
    takes that span's title, subtitle, titleInfo group, languages and original languages.

    Of what the DMF gives the title of a periodical (DMF periodika 7.4.1) it
    takes the ISSN (periodical_issn) and the place, publisher and frequency
    more than half of the title pages reading them agree on (agreed_events),
    as one <originInfo>. A scan holds some volumes of a periodical, not its
    whole run, so it takes nothing that changes over the run unless the
    title pages agree on it, and never <dateIssued>, which is the years the
    periodical ran ("1900-1939"). Its <name> is the catalogue's (MARC
    1XX/7XX), so the names read stay with the issues."""
    # A supplement's title is its own, not the periodical's, unless only supplements are read.
    candidates = ([span.volume for span in spans if span.volume is not None and span.volume.title
                   and not span.supplement]
                  or [span.volume for span in spans if span.volume is not None and span.volume.title])
    if not candidates:
        return MetakatTitle(id=uuid4(), hierarchy=HierarchyType.PERIODICAL)
    issn = periodical_issn(candidates)
    imprint, imprint_groups = agreed_events(candidates, _PERIODICAL_TITLE_EVENTS)
    candidates =[candidate for candidate in candidates if kept(candidate.title).id in located] or candidates
    texts = [kept(candidate.title).text for candidate in candidates]

    def score(index: int) -> float:
        others = sorted((title_similarity(texts[index], text) for other, text in enumerate(texts) if other != index),
                        reverse=True)
        if not others:
            return 1.
        half = others[:math.ceil(len(others) / 2)]
        return sum(half) / len(half)

    best = max(range(len(candidates)), key=lambda index: (score(index), kept(candidates[index].title).confidence))
    winner = candidates[best]
    logger.info("Periodical title %r chosen from %d title reading(s)", texts[best], len(candidates))
    own_groups = [group for group in winner.groups or () if group.type == GroupType.TITLE_INFO.value]
    return MetakatTitle(id=uuid4(), hierarchy=HierarchyType.PERIODICAL, title=winner.title,
                        subTitle=winner.subTitle, language=winner.language,
                        originalLanguage=winner.originalLanguage, issn=issn, **imprint,
                        groups=[*own_groups, *imprint_groups] or None)


# What the periodical's title takes of its title pages' imprint (agreed_events).
_PERIODICAL_TITLE_EVENTS = {
    GroupType.ORIGIN_INFO_PUBLICATION.value: ("placeTerm", "publisher", "publisherStatement", "frequency"),
}


_ISSN = re.compile(r"(?<![\dXx])(\d{4})\s*[-‐‑–—]?\s*(\d{3}[\dXx])(?![\dXx])")


def issn_key(text: str) -> Optional[str]:
    """The ISSN a reading prints, as NNNN-NNNC, without its label and a qualifier such as "(print)"; None if it
    prints none."""
    match = _ISSN.search(text)
    return None if match is None else f"{match.group(1)}-{match.group(2).upper()}"


def issn_valid(key: str) -> bool:
    """Whether an ISSN's check digit agrees with its first seven digits (ISO 3297, modulus 11)."""
    digits = key.replace("-", "")
    remainder = sum(int(digit) * weight for digit, weight in zip(digits[:7], range(8, 1, -1))) % 11
    check = (11 - remainder) % 11
    return digits[7] == ("X" if check == 10 else str(check))


def periodical_issn(volumes: List[MetakatVolume]) -> Optional[List[Value]]:
    """The ISSN of the periodical, from the ISSNs read on all its title pages; None when none reads one.

    A scan holds one periodical, so every ISSN read is a reading of its ISSN
    or a misread. An ISSN carries its own check digit: one that passes it is
    preferred to one that does not, then the one read on most title pages,
    then the more confident. The ISSN is that one's most confident reading."""
    readings: Dict[str, List[Value]] = {}
    for volume in volumes:
        for value in volume.issn or ():
            key = issn_key(value.text)
            if key is not None:
                readings.setdefault(key, []).append(value)
    if not readings:
        return None
    key = max(readings, key=lambda key: (issn_valid(key), len(readings[key]),
                                         max(value.confidence for value in readings[key])))
    logger.info("Periodical ISSN %s chosen from %d ISSN reading(s)", key,
                sum(len(values) for values in readings.values()))
    return [max(readings[key], key=lambda value: value.confidence)]


# --- the volumes ----------------------------------------------------------------


_ROMAN = re.compile(r"^M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")
_ROMAN_DIGITS = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_YEAR = re.compile(r"(?<!\d)(1[4-9]\d\d|20\d\d)(?:\s*[-/]\s*(\d{2,4}))?(?!\d)")


def volume_number(text: str) -> Hashable:
    """What a volume number reads as: its first numeral with its numeral system, else its normalized text.

    "Ročník IV.", "roč. IV" and "IV" are one volume, "IV" and "4" are not:
    a periodical keeps to one way of numbering its volumes, so a number in
    the other system is more likely a misread - an issue number taken for
    the volume's - than the same volume. A Roman numeral is an uppercase
    token, read before accents are stripped, so neither "č." nor the
    preposition "v" reads as one."""
    for token in re.findall(r"\w+", text):
        if token.isdigit():
            return "arabic", int(token)
        if _ROMAN.match(token):
            value, previous = 0, 0
            for character in reversed(token):
                digit = _ROMAN_DIGITS[character]
                value, previous = (value - digit, previous) if digit < previous else (value + digit, digit)
            return "roman", value
    return normalize_text(text)


def volume_years(text: str) -> Hashable:
    """The years a volume's year reads as, a range spanning each of them ("1887-88" is 1887 and 1888); else its
    normalized text."""
    years = set()
    for match in _YEAR.finditer(text.replace("\u2013", "-").replace("\u2014", "-")):
        first = int(match.group(1))
        years.add(first)
        if match.group(2):
            end = match.group(2)
            last = int(match.group(1)[:4 - len(end)] + end)
            if first < last <= first + 10:
                years.update(range(first + 1, last + 1))
    return frozenset(years) if years else normalize_text(text)


def _same(first: Hashable, second: Hashable) -> bool:
    if isinstance(first, frozenset) and isinstance(second, frozenset):
        return bool(first & second)
    return first == second


def _consensus(values: List[Value], key: Callable[[str], Hashable]) -> Optional[Value]:
    # The reading most of the run agrees on, the more confident reading on a
    # tie; of the agreeing readings, the most confident one.
    groups: List[List[Value]] = []
    for value in values:
        for group in groups:
            if _same(key(group[0].text), key(value.text)):
                group.append(value)
                break
        else:
            groups.append([value])
    if not groups:
        return None
    group = max(groups, key=lambda group: (len(group), max(value.confidence for value in group)))
    return max(group, key=lambda value: value.confidence)


@dataclasses.dataclass
class VolumeReading:
    """The volume number and year one issue's title page reads."""

    number: Optional[Value] = None
    year: Optional[Value] = None


def volume_reading(span: Optional[TitleSpan]) -> Optional[VolumeReading]:
    """The volume number and year read by an issue's authoritative span; None when it reads neither.

    A year that names no year (volume_years) - an issue number or a word
    taken for it - is not read."""
    volume = span.volume if span is not None else None
    if volume is None or volume.hierarchy != HierarchyType.PERIODICAL:
        return None
    year = kept(volume.dateIssued)
    if year is not None and not isinstance(volume_years(year.text), frozenset):
        logger.info("Volume year %r names no year; ignoring it", year.text)
        year = None
    reading = VolumeReading(kept(volume.partNumber), year)
    return reading if reading.number is not None or reading.year is not None else None


@dataclasses.dataclass
class VolumeRun:
    """A run of consecutive issues in one volume, and the volume numbers and years read on them."""

    issues: List[int] = dataclasses.field(default_factory=list)
    numbers: List[Value] = dataclasses.field(default_factory=list)
    years: List[Value] = dataclasses.field(default_factory=list)
    readings: int = 0

    def add(self, index: int, reading: Optional[VolumeReading]) -> None:
        self.issues.append(index)
        if reading is not None:
            self.readings += 1
            if reading.number is not None:
                self.numbers.append(reading.number)
            if reading.year is not None:
                self.years.append(reading.year)

    def extend(self, other: VolumeRun) -> None:
        self.issues += other.issues
        self.numbers += other.numbers
        self.years += other.years
        self.readings += other.readings

    def number(self) -> Optional[Value]:
        return _consensus(self.numbers, volume_number)

    def year(self) -> Optional[Value]:
        return _consensus(self.years, volume_years)

    def agrees(self, number: Optional[Value], year: Optional[Value]) -> Optional[bool]:
        """Whether a volume number and year agree with the run's: True when any field both have agrees, False
        when every such field disagrees, None when they have none in common."""
        compared = []
        own_number, own_year = self.number(), self.year()
        if number is not None and own_number is not None:
            compared.append(_same(volume_number(number.text), volume_number(own_number.text)))
        if year is not None and own_year is not None:
            compared.append(_same(volume_years(year.text), volume_years(own_year.text)))
        return any(compared) if compared else None

    def volume(self) -> MetakatVolume:
        number, year = self.number(), self.year()
        return MetakatVolume(id=uuid4(), hierarchy=HierarchyType.PERIODICAL,
                             partNumber=[number] if number is not None else None,
                             dateIssued=[year] if year is not None else None)


def volume_runs(readings: List[Optional[VolumeReading]]) -> List[VolumeRun]:
    """The issues, given each one's volume reading in scan order, cut into the runs of their volumes.

    An issue starts the next volume only when its reading has something to
    compare with the current volume's - the number most of its issues read,
    its year - and disagrees on all of it; agreeing on anything, or having
    nothing in common, keeps it in the volume. A volume number is compared as
    a numeral, a year as the years it spans. An issue reading neither stays
    in the current volume, and the issues before the first reading belong to
    the first volume. A run whose only reading disagrees with the runs on
    both sides of it, which agree with each other, is a misread and is put
    back between them (A-B-A). Without any reading all issues are one run,
    an unnumbered volume."""
    runs = [VolumeRun()]
    for index, reading in enumerate(readings):
        current = runs[-1]
        if reading is not None and current.readings and current.agrees(reading.number, reading.year) is False:
            runs.append(VolumeRun())
        runs[-1].add(index, reading)

    merged = runs[:1]
    for run in runs[1:]:
        if len(merged) >= 2 and merged[-1].readings == 1:
            blip, before = merged[-1], merged[-2]
            if before.agrees(run.number(), run.year()):
                logger.info("Volume reading of issue %d is a misread between two issues of one volume",
                            blip.issues[0])
                before.extend(merged.pop())
                before.extend(run)
                continue
        merged.append(run)
    return merged
