from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path

from metakat.common.models import AgentRole, DetectionEvidence, PageDimensions
from metakat.common.vlm.report import VLMCallReport
from metakat.schemas.base_objects import ArticleGenre, ClassifiedValue, NameType, TocEntryKind
from metakat.page_number.engines.core.models import (
    PageNumberNumeralSystem,
    PageNumberTextCase,
    apply_page_number_text_case,
)


class TocPageNumberKind(str, enum.Enum):
    SINGLE = "single"
    RANGE = "range"
    LIST = "list"


NormalizedTocPageNumberItem = tuple[
    str,
    int,
    PageNumberNumeralSystem,
]


@dataclass(frozen=True)
class TocPageRun:
    """One page or one range of a TOC entry's page reference, as the reader split it: the printed tokens,
    `end` None for a single page."""

    start: str
    end: str | None = None


@dataclass(frozen=True)
class TocPageInput:
    page_key: str
    position: int
    image_path: Path
    alto_path: Path
    image_dimensions: PageDimensions | None = None
    alto_dimensions: PageDimensions | None = None
    # The page type the page-type stage gave the page (a PageType value) and
    # its confidence; None when it gave none.
    page_type: str | None = None
    page_type_confidence: float | None = None


@dataclass(frozen=True)
class TocPageNumberEvidence(DetectionEvidence):
    kind: TocPageNumberKind | None
    normalized_items: tuple[NormalizedTocPageNumberItem, ...]

    def normalized_text(
        self,
        *,
        case: PageNumberTextCase | None = None,
    ) -> str | None:
        if self.kind is None or not self.normalized_items:
            return None
        separator = {
            TocPageNumberKind.SINGLE: "",
            TocPageNumberKind.RANGE: "-",
            TocPageNumberKind.LIST: ",",
        }[self.kind]
        return separator.join(
            apply_page_number_text_case(item_text, case)
            for item_text, _, _ in self.normalized_items
        )

    def normalized_start(
        self,
        *,
        case: PageNumberTextCase | None = None,
    ) -> str | None:
        if not self.normalized_items:
            return None
        return apply_page_number_text_case(
            self.normalized_items[0][0],
            case,
        )

    def normalized_end(
        self,
        *,
        case: PageNumberTextCase | None = None,
    ) -> str | None:
        if (
            self.kind is not TocPageNumberKind.RANGE
            or len(self.normalized_items) != 2
        ):
            return None
        return apply_page_number_text_case(
            self.normalized_items[1][0],
            case,
        )

    def output_text(
        self,
        *,
        case: PageNumberTextCase | None = None,
    ) -> str:
        normalized = self.normalized_text(case=case)
        if normalized is not None:
            return normalized
        return apply_page_number_text_case(self.text, case)


@dataclass(frozen=True)
class TocAgent:
    """A person or body printed with a TOC entry: its name in its role (MetakatChapter's
    field of the role with the suffix TocPage), what it is when known, its terms
    of address (termsOfAddressTocPage), its life dates (nameDateTocPage), the
    statements describing it (nameDescriptionTocPage) and the institutions it
    belongs to (affiliationTocPage)."""

    role: AgentRole
    name: DetectionEvidence
    type: NameType | None = None
    affiliations: tuple[DetectionEvidence, ...] = ()
    terms_of_address: tuple[DetectionEvidence, ...] = ()
    dates: DetectionEvidence | None = None
    descriptions: tuple[DetectionEvidence, ...] = ()
    emails: tuple[DetectionEvidence, ...] = ()


@dataclass(frozen=True)
class TocTitleVersion:
    """A parallel version of a TOC entry's title in another language: its title,
    subtitle and synopsis, each in that language (titleTocPage, subTitleTocPage
    flagged translated, abstractTocPage, after the entry's main version)."""

    title: DetectionEvidence | None = None
    subtitle: DetectionEvidence | None = None
    description: DetectionEvidence | None = None
    part_number: DetectionEvidence | None = None


@dataclass(frozen=True)
class TocReviewedWork:
    """A work reviewed by an article, read either in a TOC entry or on the
    article's own opening page."""

    title: DetectionEvidence | None = None
    subtitle: DetectionEvidence | None = None
    agents: tuple[TocAgent, ...] = ()
    citation: DetectionEvidence | None = None
    imprint: DetectionEvidence | None = None
    etal: DetectionEvidence | None = None


@dataclass(frozen=True)
class DestinationEntry:
    """Structured metadata read on a candidate chapter/article opening page."""

    title: DetectionEvidence | None = None
    page_key: str | None = field(default=None, kw_only=True)
    subtitle: DetectionEvidence | None = field(default=None, kw_only=True)
    parallel_titles: tuple[TocTitleVersion, ...] = field(default=(), kw_only=True)
    part_number: DetectionEvidence | None = field(default=None, kw_only=True)
    designation: DetectionEvidence | None = field(default=None, kw_only=True)
    agents: tuple[TocAgent, ...] = field(default=(), kw_only=True)
    author_cipher: DetectionEvidence | None = field(default=None, kw_only=True)
    reviewed_works: tuple[TocReviewedWork, ...] = field(default=(), kw_only=True)
    article_genre: ClassifiedValue[ArticleGenre] | None = field(default=None, kw_only=True)
    date_issued: DetectionEvidence | None = field(default=None, kw_only=True)
    language: tuple[ClassifiedValue[str], ...] = field(default=(), kw_only=True)
    abstracts: tuple[DetectionEvidence, ...] = field(default=(), kw_only=True)
    keywords: tuple[DetectionEvidence, ...] = field(default=(), kw_only=True)

    def resolved_page_key(self) -> str:
        if self.page_key is not None:
            return self.page_key
        anchor = self.anchor_evidence()
        if anchor is not None:
            return anchor.page_key
        raise ValueError("DestinationEntry has neither page_key nor detection evidence")

    def anchor_evidence(self) -> DetectionEvidence | None:
        candidates = [
            self.title,
            self.subtitle,
            self.designation,
            self.part_number,
            *(v.title for v in self.parallel_titles),
            *(v.subtitle for v in self.parallel_titles),
            *(w.title for w in self.reviewed_works),
            *(w.citation for w in self.reviewed_works),
            *(a.name for a in self.agents),
            self.author_cipher,
        ]
        for item in candidates:
            if item is not None and item.bbox is not None:
                return item
        for item in candidates:
            if item is not None:
                return item
        return None

    def alignment_text(self) -> str:
        if self.title is not None:
            return self.title.text
        for work in self.reviewed_works:
            if work.title is not None:
                return work.title.text
            if work.citation is not None:
                return work.citation.text
        if self.designation is not None:
            return self.designation.text
        if self.part_number is not None:
            return self.part_number.text
        return ""


# Field names follow the MetaKat schema (MetakatChapter): a `_toc_page` field
# was read in the table-of-contents entry, an unsuffixed one on the chapter's
# own destination page.
@dataclass(frozen=True)
class TocEntryBase:
    toc_page_key: str
    title_toc_page: DetectionEvidence | None
    subtitle_toc_page: DetectionEvidence | None = field(default=None, kw_only=True)
    # The synopsis printed with the entry - what the chapter covers, often with
    # page numbers of its topics - not a subtitle (MetakatChapter.abstractTocPage).
    description_toc_page: DetectionEvidence | None = field(default=None, kw_only=True)
    # The persons and bodies printed with the entry, in printed order.
    agents_toc_page: tuple[TocAgent, ...] = field(default=(), kw_only=True)
    # The phrase printed with them saying there are more than named ("a kol.").
    etal_toc_page: DetectionEvidence | None = field(default=None, kw_only=True)
    # Author/reviewer cipher or initials printed apart from a full name.
    author_cipher_toc_page: DetectionEvidence | None = field(default=None, kw_only=True)
    # The entry's title in other languages, after the version above.
    parallel_titles_toc_page: tuple[TocTitleVersion, ...] = field(default=(), kw_only=True)
    # Whether the title and subtitle above are a parallel version: false when
    # the reader says they are the main one, None when it cannot tell.
    title_translated_toc_page: bool | None = field(default=None, kw_only=True)
    part_number_toc_page: DetectionEvidence | None = None
    # The whole printed entry marker, its words and punctuation ("Kapitola 3."),
    # which the part number above is read from. Not a title: the normalization
    # makes the title of a chapter printed with only it.
    designation_toc_page: DetectionEvidence | None = field(default=None, kw_only=True)
    # The entry's page reference parsed into numbers, which the alignment
    # anchors the chapter by.
    page_number_toc_page: TocPageNumberEvidence | None = None
    # The page reference as printed, unparsed, when the reader gives it apart
    # from page_number_toc_page, whose text is otherwise the printed one.
    page_reference_toc_page: DetectionEvidence | None = field(default=None, kw_only=True)
    # The page reference split into its pages and ranges by the reader, in the
    # printed order; None when the reader does not split it, and the binder
    # splits page_number_toc_page by its parsed shape.
    page_runs_toc_page: tuple[TocPageRun, ...] | None = field(default=None, kw_only=True)
    # Whether the entry is a heading or an item, when the reader tells it.
    kind_toc_page: ClassifiedValue[TocEntryKind] | None = field(default=None, kw_only=True)
    # Works reviewed by this entry, as printed in the TOC.
    reviewed_works_toc_page: tuple[TocReviewedWork, ...] = field(default=(), kw_only=True)
    children: tuple[TocEntryBase, ...] = ()


@dataclass(frozen=True)
class TocBase:
    entries: tuple[TocEntryBase, ...]
    # One per VLM call, a failed one included, naming the pages it sent by
    # their keys; an engine without a VLM has none.
    reports: tuple[VLMCallReport, ...] = ()


@dataclass(frozen=True)
class TocEntryResult(TocEntryBase):
    destination: DestinationEntry | None = None
    page_start_key: str | None = None
    page_end_key: str | None = None
    children: tuple[TocEntryResult, ...] = ()


@dataclass(frozen=True)
class TocResult:
    entries: tuple[TocEntryResult, ...]
    # The reports of the extraction stage's TocBase.
    reports: tuple[VLMCallReport, ...] = ()
