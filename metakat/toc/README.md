# TOC processing

## Navigation

- [Purpose](#purpose)
- [TOC core engine contract](#toc-core-engine-contract)
- [Replaceable three-stage pipeline processing](#replaceable-three-stage-pipeline-processing)
  - [Shared pipeline types](#shared-pipeline-types)
  - [Stage 1 contract: TOC page analysis](#stage-1-contract-toc-page-analysis)
  - [Stage 2 contract: TOC extraction](#stage-2-contract-toc-extraction)
  - [Stage 3 contract: TOC alignment](#stage-3-contract-toc-alignment)
  - [Pipeline wrapper orchestration](#pipeline-wrapper-orchestration)
  - [Pipeline configuration and extension](#pipeline-configuration-and-extension)
- [Available stage implementations](#available-stage-implementations)
  - [Stage 1: TOC page analysis](#stage-1-toc-page-analysis)
  - [Stage 2: TOC extraction](#stage-2-toc-extraction)
  - [Stage 3: TOC alignment](#stage-3-toc-alignment)
- [TOC page-number parsers](#toc-page-number-parsers)
  - [Arabic and Roman TOC page-number parser](#arabic-and-roman-toc-page-number-parser)
- [Available bind implementations](#available-bind-implementation)
  - [Base](#engine-base-toc_bind_engine_base)
  - [Article](#engine-article-toc_bind_engine_article)
- [Article processing](#article-processing)
- [Observability and revision](#observability-and-revision)

## Purpose

The `metakat.toc` package extracts a table of contents (TOC), connects its
entries to destination pages, and writes a hierarchical set of
`MetakatChapter` elements into `MetakatIO`.

Chapter processing deliberately has two boundaries:

1. The **[core engine](#toc-core-engine-contract)** performs all document analysis. It returns a chapter
   tree with detected text, geometry provenance, TOC-page provenance, and
   resolved destination page keys.
2. The **[bind engine](#available-bind-implementation)** projects that result into the existing `MetakatIO`. It
   groups pages by their lowest document container, converts page keys into
   `pageIndex` values, and creates detection UUIDs. It resolves nothing of its
   own.

The core engine may implement chapter extraction in any way. The bind engine
depends only on the [core interface and result model](#toc-core-engine-contract).

## TOC core engine contract

Every chapter core engine subclasses `TocCoreEngine` and implements:

```python
process(
    images: Sequence[str],
    alto_files: Sequence[str],
    page_numbers: Sequence[PhysicalPageNumberEvidence] | None = None,
    image_dimensions: Sequence[PageDimensions | None] | None = None,
    alto_dimensions: Sequence[PageDimensions | None] | None = None,
) -> TocResult
```

The bind engine invokes the core independently for each lowest-level document
group, normally a monograph or periodical issue. Images, ALTO files, and
dimension sequences use the same physical page order. Physical-number
evidence is sparse and identifies pages by key.

| Argument | Contract |
|---|---|
| `images` | Ordered image paths. The image filename stem is the page key used by the result. |
| `alto_files` | Ordered ALTO paths corresponding position by position to `images`. |
| `page_numbers` | Optional externally supplied, already parsed, sparse physical page-number evidence. Each item identifies its source page through `page_key`; pages without external evidence are omitted. `None` means the caller supplied no external page-number source, while an empty sequence means it supplied a source containing no evidence. |
| `image_dimensions` | Optional image canvas dimensions corresponding position by position to `images`; individual values may be `None`. |
| `alto_dimensions` | Optional ALTO canvas dimensions corresponding position by position to `images`; individual values may be `None`. |

A core engine must accept all arguments in this signature even when its
implementation does not use every optional input.

The method returns:

```python
TocResult(
    chapters: tuple[TocEntryResult, ...],
)
```

`chapters` contains the hierarchy roots. A core engine reports no other
result: how it judged its own TOC evidence, and what it did with that
judgement, stays inside the engine.

One core chapter is represented by:

```python
TocEntryResult(
    toc_page_key: str,
    title_toc_page: DetectionEvidence | None,
    subtitle_toc_page: DetectionEvidence | None = None,
    description_toc_page: DetectionEvidence | None = None,
    agents_toc_page: tuple[TocAgent, ...] = (),
    etal_toc_page: DetectionEvidence | None = None,
    part_number_toc_page: DetectionEvidence | None = None,
    page_number_toc_page: TocPageNumberEvidence | None = None,
    title: DetectionEvidence | None = None,
    page_start_key: str | None = None,
    page_end_key: str | None = None,
    children: tuple[TocEntryResult, ...] = (),
)
```

| Field | Core result contract |
|---|---|
| `toc_page_key` | Input image stem of the page containing the source TOC entry. |
| `title_toc_page` | Title evidence from the TOC page, when available. |
| `subtitle_toc_page` | Optional subtitle completing the entry's title on the TOC page. |
| `agents_toc_page` | The persons and bodies printed with the TOC entry, in printed order; empty when none. |
| `etal_toc_page` | Optional phrase printed with them saying there are more than named ("a kol."). |
| `description_toc_page` | Optional synopsis printed with the TOC entry: what the chapter covers, often with the page numbers of its topics. It is not a subtitle. |
| `part_number_toc_page` | Optional chapter or section-number evidence from the TOC page. |
| `page_number_toc_page` | Optional parsed destination-page reference from the TOC page. It retains the original OCR evidence as well as the normalized values supplied by the TOC-producing engine. It is not the physical number detected on the destination page. |
| `title` | Optional title evidence found on the resolved destination page. |
| `page_start_key` | Input image stem of the resolved first page, or `None` when unresolved. |
| `page_end_key` | Input image stem of the resolved last page, whether read from an explicit TOC range or inferred by the engine, or `None` when the engine resolved no end. |
| `children` | Nested chapter hierarchy of arbitrary depth. |

The field names follow `MetakatChapter`: a `_toc_page` field was read in the
TOC entry, an unsuffixed one on the chapter's own destination page.

An unresolved chapter may still be returned with TOC evidence and children;
its `title`, `page_start_key`, and `page_end_key` remain `None`.

The bind engine converts every retained evidence object into a MetaKat
`Value` with its own detection UUID. Every `toc_page_key`, evidence `page_key`,
`page_start_key`, and `page_end_key` must refer to an input image stem.

### Implementing another chapter core engine

Every engine receives its configuration mapping directly. The mapping must
contain the registered engine name:

```json
{
  "name": "chapter_core_engine_custom"
}
```

To add a core engine:

1. subclass `TocCoreEngine` and call its constructor with the engine
   configuration mapping;
2. implement the complete [`process()` contract](#toc-core-engine-contract);
3. return `TocResult` with valid page-key provenance;
4. register the config `name` in `chapter_core_engines` in core
   `definitions.py`;
5. test loading, optional inputs, unresolved chapters, hierarchy, and page-key
   output.

[`TocBindEngineBase`](#engine-base-toc_bind_engine_base) can bind any
implementation satisfying this contract.
An implementation that returns a different result model requires its own
`TocBindEngine` and bind-engine registration.

## Replaceable three-stage pipeline processing

`toc_core_engine_pipeline` is one implementation of the chapter core
contract. It composes three independently replaceable stages, allowing a
different model or algorithm to replace one stage without changing the other
stages or the [MetaKat binder](#available-bind-implementation).

```mermaid
flowchart LR
    P[Images + ALTO + optional physical page numbers]
    A[1. Chapter page analysis]
    E[2. Chapter extraction]
    L[3. Chapter alignment]
    T[TocResult]
    B[MetaKat bind engine]
    M[MetakatIO with chapters and geometry maps]

    P --> A
    A -- selected TOC pages --> E
    A -- selected TOC pages + optional destination evidence --> L
    E -- one reference TOC tree --> L
    P -- all document pages --> L
    L --> T --> B --> M
```

The pipeline processes one document as follows:

1. **[Chapter page analysis](#stage-1-contract-toc-page-analysis)** examines all
   document pages, selects the pages that
   form the reference TOC, and may also produce title and physical-page-number
   evidence for possible destination pages.
2. **[Chapter extraction](#stage-2-contract-toc-extraction)** processes the
   selected TOC pages together and produces
   one hierarchical `TocBase` containing the entries read from the TOC.
3. **[Chapter alignment](#stage-3-contract-toc-alignment)** combines that hierarchy
   with the complete ordered page
   sequence and the available destination evidence. It resolves TOC entries
   to destination pages where possible and returns `TocResult`.

The resulting `TocResult` is passed to the
[MetaKat bind engine](#available-bind-implementation). Validation,
evidence-source precedence, early termination, and the exact stage handoffs
are described in
[Pipeline wrapper orchestration](#pipeline-wrapper-orchestration).

The models in this section form the stable boundaries between the three
stages. A replacement stage may use any implementation mechanism as long as
it honors the corresponding interface and field meanings.

| Stage | Reads | Produces |
|---|---|---|
| [Chapter page analysis](#stage-1-contract-toc-page-analysis) | `Sequence[TocPageInput]` | `TocPageAnalysisResult` |
| [Chapter extraction](#stage-2-contract-toc-extraction) | `Sequence[TocPageInput]` | `TocBase` |
| [Chapter alignment](#stage-3-contract-toc-alignment) | All document `TocPageInput` pages, selected TOC pages, `TocBase`, and optional destination-title and physical-number evidence | `TocResult` |

### Shared pipeline types

The general geometry, dimensions, and evidence models in this section are
defined by `metakat.common.models`. They are MetaKat-owned models; objects
received from lower-level image or alignment libraries are explicitly copied
into these representations at the processing boundary.

#### `BoundingBox`

`BoundingBox` represents an axis-aligned MetaKat rectangle using top-left
coordinates:

```python
BoundingBox(
    x: float,
    y: float,
    width: float,
    height: float,
)
```

It exposes the calculated right and bottom edges as `x_max` and `y_max`.

#### `PageDimensions`

`PageDimensions` represents the dimensions of an image or ALTO canvas:

```python
PageDimensions(
    width: float,
    height: float,
)
```

Both values must be finite and positive; construction raises `ValueError`
otherwise.

#### `TocPageInput`

`TocPageInput` is defined in `metakat.toc.engines.core.models`. It is
the shared page input for all three stages and does not belong to any one
stage. It identifies one physical page throughout the pipeline:

```python
TocPageInput(
    page_key: str,
    position: int,
    image_path: Path,
    alto_path: Path,
    image_dimensions: PageDimensions | None = None,
    alto_dimensions: PageDimensions | None = None,
)
```

| Field | Meaning |
|---|---|
| `page_key` | Stable page identifier, unique within one pipeline invocation. All later evidence and resolutions refer back to this key. |
| `position` | Zero-based physical order within the processed document. |
| `image_path` | Path to the page image. |
| `alto_path` | Path to the ALTO OCR corresponding to the image. |
| `image_dimensions` | Optional positive width and height of the image canvas. |
| `alto_dimensions` | Optional positive width and height of the ALTO canvas. |

#### `DetectionEvidence`

`DetectionEvidence` retains detected text together with its source geometry
and page provenance:

```python
DetectionEvidence(
    text: str,
    confidence: float,
    bbox: BoundingBox,
    page_key: str,
    *,
    alto: AltoRefs = AltoRefs(),
)
```

| Field | Meaning |
|---|---|
| `text` | Text retained for the detected value. |
| `confidence` | Confidence of the source geometry detection, not necessarily OCR confidence. |
| `bbox` | Source bounding box. |
| `page_key` | Stable key of the page containing the evidence. |
| `alto` | ID attributes of the ALTO `TextBlock`s, `TextLine`s and `String`s holding the evidence's words (`blocks`, `lines`, `words`), each once in reading order and only where the ALTO provides them. Unique only within the page's ALTO file. Optional; every stage that builds evidence from an aligned region fills it from the region's words, and the TOC page-number parser keeps it from the evidence it parses. |

Pipeline stages use `DetectionEvidence` wherever detected text must retain
confidence and source geometry.

#### `PhysicalPageNumberEvidence`

`PhysicalPageNumberEvidence` represents a number printed on a possible
destination page. It is defined in the page-number core package and is shared
by the [chapter core input](#toc-core-engine-contract),
[stage 1](#stage-1-contract-toc-page-analysis), and
[stage 3](#stage-3-contract-toc-alignment):

```python
PhysicalPageNumberEvidence(DetectionEvidence):
    normalized: str | None
    value: int | None
    numeral_system: PageNumberNumeralSystem | None
```

| Field | Meaning |
|---|---|
| `normalized` | Parsed Arabic or Roman token with decoration removed, or `None` when parsing failed. Unicode digits and Roman-numeral glyphs are represented with ASCII characters. |
| `value` | Integer value used for number comparison, or `None` when parsing failed. |
| `numeral_system` | `arabic`, `roman`, or `None` when parsing failed. |

The physical-number model inherits `text`, `confidence`, `bbox`, and
`page_key` from `DetectionEvidence`.

`normalized_text(case=None)` returns `normalized` and optionally changes its
letter case with `case="lowercase"` or `case="uppercase"`. It returns `None`
when parsing failed. `output_text(case=None)` returns the same normalized
value when available and otherwise falls back to the original `text`.

### Stage 1 contract: TOC page analysis

#### Input

```python
process(
    pages: Sequence[TocPageInput],
) -> TocPageAnalysisResult
```

The input is the complete ordered document, not just suspected TOC pages.
Every item supplies the image and ALTO pair needed for analysis, and the page
type the page-type stage gave the page with its confidence (`page_type`,
`page_type_confidence`, None without one). The chapter bind passes the page
types of the document's pages to the core as `page_types`, a
`(PageType value, confidence)` or None per page.

#### Output

```python
TocPageAnalysisResult(
    toc_pages: tuple[TocPageInput, ...],
    destination_chapters:
        tuple[DestinationPageEvidence, ...] | None = None,
    destination_page_numbers: tuple[
        PhysicalPageNumberEvidence, ...
    ] | None = None,
)
```

| Field | Produced information |
|---|---|
| `toc_pages` | Ordered pages identified as the source of the reference TOC, represented by the original `TocPageInput` objects. |
| `destination_chapters` | Candidate title evidence located on pages outside `toc_pages`. `None` means destination-title detection is not implemented; `()` means it is implemented but found nothing. |
| `destination_page_numbers` | Physical page-number evidence located on pages outside `toc_pages`. `None` means physical-number detection is not implemented; `()` means it is implemented but found nothing. |
| `propose_destinations` | Optional callable for a destination reader that runs after TOC extraction. It receives the non-TOC pages and returns title proposals and VLM call reports. |

Every `toc_pages` item must have a `page_key` present in the stage input, and
each page key may occur at most once. The pipeline raises `ValueError` when
stage 1 returns an unknown or duplicate TOC page key.

Each item in `destination_chapters` is represented as:

```python
DestinationPageEvidence(
    title: DetectionEvidence,
)
```

The nested `title.page_key` identifies the possible destination page. Multiple
title detections may belong to the same page; they remain separate candidates
for alignment.

Each item in `destination_page_numbers` is the fully parsed
[`PhysicalPageNumberEvidence`](#physicalpagenumberevidence) model.
Stage 1, rather than [stage 3](#stage-3-contract-toc-alignment), is responsible
for choosing and parsing at most one physical number per destination page. If
stage 1 returns more than one
item with the same `page_key`, the pipeline raises `ValueError`.

For use in the three-stage pipeline, stage 1 must implement at least one of
`destination_chapters` or `destination_page_numbers`, unless physical page
numbers are supplied externally through the chapter core input. If neither
stage-1 capability is implemented and no external page-number sequence is
provided, the [pipeline wrapper](#pipeline-wrapper-orchestration) raises
`ValueError` before [stage 2](#stage-2-contract-toc-extraction).

The registered stage-1 implementation is documented under
[Stage 1: TOC page analysis](#stage-1-toc-page-analysis).

### Stage 2 contract: TOC extraction

#### Input

```python
process(
    toc_pages: Sequence[TocPageInput],
) -> TocBase
```

The input is exactly
[`TocPageAnalysisResult.toc_pages`](#stage-1-contract-toc-page-analysis).

#### Output

```python
TocBase(
    chapters: tuple[TocEntryBase, ...],
)
```

`chapters` contains the top-level entries of one logical TOC. The result
represents all selected TOC pages together. It is not one tree per physical
TOC page. Each extracted TOC entry is represented as:

```python
TocEntryBase(
    toc_page_key: str,
    title_toc_page: DetectionEvidence | None,
    subtitle_toc_page: DetectionEvidence | None = None,
    description_toc_page: DetectionEvidence | None = None,
    agents_toc_page: tuple[TocAgent, ...] = (),
    etal_toc_page: DetectionEvidence | None = None,
    part_number_toc_page: DetectionEvidence | None = None,
    page_number_toc_page: TocPageNumberEvidence | None = None,
    page_reference_toc_page: DetectionEvidence | None = None,
    page_runs_toc_page: tuple[TocPageRun, ...] | None = None,
    kind_toc_page: ClassifiedValue[TocEntryKind] | None = None,
    children: tuple[TocEntryBase, ...] = (),
)
```

| Field | Meaning |
|---|---|
| `toc_page_key` | Physical TOC page containing the entry. It is present even when the entry has no title evidence. |
| `title_toc_page` | Chapter title detected on the TOC page. This remains distinct from a title later found on the destination page, which `TocEntryResult` holds as `title`. |
| `subtitle_toc_page` | Optional subtitle completing the entry's title on the TOC page; the VLM engine reads it, the YOLO engine has none. |
| `agents_toc_page` | The persons and bodies printed with the entry - a byline before or after the title - in printed order, each a `TocAgent`: its `role` (`AgentRole`, the MetaKat field it goes to), its `name` evidence, its `type` (`NameType`, `None` when unknown), its `terms_of_address`, its life `dates`, its `descriptions` (position, profession) and its `affiliations` (the institutions it belongs to) evidence. The VLM engine reads them, the YOLO engine none. |
| `etal_toc_page` | Optional phrase printed with the agents saying there are more than named ("a kol.", "et al."); bound to `etalTocPage`, a `<name><etal>` of its own in MODS unless the chapter's own page reads one. The VLM engine reads it, the YOLO engine none. |
| `description_toc_page` | Optional synopsis printed with the entry: what the chapter covers, often with the page numbers of its topics. The YOLO engine fills it from its `Subtitle` class (`podnadpis`), which the annotators put on the synopsis, the VLM engine from `titleInfo[].description`. A description never creates an entry by itself. |
| `part_number_toc_page` | Optional chapter/section number printed as part of the TOC entry, such as `2.3`. It is not the destination page number. |
| `page_number_toc_page` | Optional parsed `PageNumber` printed in the TOC entry. It denotes the destination page number and retains the complete source evidence together with normalized semantic values for alignment. |
| `page_reference_toc_page` | Optional page reference as printed, unparsed, when the engine reads it apart from `page_number_toc_page` (the VLM engine); otherwise the text of `page_number_toc_page` is the printed one. |
| `page_runs_toc_page` | Optional reference split by the engine into its pages and ranges, in printed order, each a `TocPageRun(start, end)` of printed tokens (`end` `None` for a single page); the VLM engine's `pages`. `None` when the engine does not split it, and the binder splits `page_number_toc_page` by its parsed kind. |
| `kind_toc_page` | Optional `TocEntryKind` of the entry - `heading`, grouping the entries below it, or `item` - with its confidence; the VLM engine reads it, the YOLO engine has none. |
| `children` | Nested TOC entries. The model supports arbitrary hierarchy depth. |

The `TocPageNumberEvidence` model extends `DetectionEvidence`:

```python
TocPageNumberEvidence(DetectionEvidence):
    kind: TocPageNumberKind | None
    normalized_items: tuple[
        tuple[str, int, PageNumberNumeralSystem], ...
    ]
```

The inherited `text` retains the complete source evidence supplied by the
extraction engine rather than only the numeric token recognized by the
parser. `kind` is `single`, `range`, or `list` for a successfully parsed page
number and `None` when parsing failed. Each `normalized_items` tuple
contains normalized token text, its integer value, and its `arabic` or
`roman` numeral system. The tuple is empty when parsing failed.

`normalized_text(case=None)` joins normalized items with `-` for a range and
`,` for a list. `normalized_start(case=None)` returns the first normalized
item, while `normalized_end(case=None)` returns the second item only for a
range. The optional case is `"lowercase"` or `"uppercase"`; `None` preserves
the normalized token case. `output_text(case=None)` returns normalized text
when available and otherwise falls back to the complete original OCR text.

`title_toc_page`, `subtitle_toc_page`, `description_toc_page`, `part_number_toc_page`, and
`page_number_toc_page` each retain independent text,
confidence, geometry, and source-page provenance. For every non-null field,
its `DetectionEvidence.page_key` is expected to equal `toc_page_key`, and its
bounding box is expected to belong to that TOC page. These expectations are
not explicitly validated, so the pipeline does not raise an error solely
because they are violated. The explicit `toc_page_key` identifies the
physical location of the complete TOC entry.

The registered stage-2 implementation is documented under
[Stage 2: TOC extraction](#stage-2-toc-extraction).

### Stage 3 contract: TOC alignment

#### Inputs

```python
process(
    *,
    pages: Sequence[TocPageInput],
    toc_pages: Sequence[TocPageInput],
    reference_toc: TocBase,
    destination_chapters:
        Sequence[DestinationPageEvidence] | None,
    destination_page_numbers:
        Sequence[PhysicalPageNumberEvidence] | None,
) -> TocResult
```

| Argument | Information supplied |
|---|---|
| `pages` | Complete ordered document. `position` preserves physical document order, and selected TOC pages remain available to alignment implementations that need them. |
| `toc_pages` | From [stage 1](#stage-1-contract-toc-page-analysis): `TocPageAnalysisResult.toc_pages`, the ordered subset of `pages` selected as the source of the reference TOC. |
| `reference_toc` | From [stage 2](#stage-2-contract-toc-extraction): the extracted `TocBase` hierarchy, including TOC text and geometry provenance. |
| `destination_chapters` | From [stage 1](#stage-1-contract-toc-page-analysis): `TocPageAnalysisResult.destination_chapters`, containing candidate destination-title evidence whose page keys identify possible chapter starts. `None` means the capability is not implemented; an empty sequence means it ran but found nothing. |
| `destination_page_numbers` | Physical page-number evidence originating either from the external core `page_numbers` input or from [stage 1](#stage-1-contract-toc-page-analysis) as `TocPageAnalysisResult.destination_page_numbers`. Source resolution and precedence are described under [Pipeline wrapper orchestration](#pipeline-wrapper-orchestration). `None` means the capability is not implemented; an empty sequence means it ran but found nothing. Each page may occur at most once. |


#### Output

```python
TocResult(
    chapters: tuple[TocEntryResult, ...],
)
```

`chapters` contains the top-level aligned entries of the logical TOC. Each
aligned TOC entry is represented as:

```python
TocEntryResult(TocEntryBase):
    title: DetectionEvidence | None = None
    page_start_key: str | None = None
    page_end_key: str | None = None
    children: tuple[TocEntryResult, ...] = ()
```

| Additional or overridden field | Meaning |
|---|---|
| `title` | Optional title evidence detected on the resolved destination page. This remains distinct from the TOC-page `title_toc_page` inherited from `TocEntryBase`. |
| `page_start_key` | `TocPageInput.page_key` of the resolved first destination page, or `None` when the chapter was not aligned. |
| `page_end_key` | `TocPageInput.page_key` of the resolved final destination page, whether read from an explicit TOC range or inferred by the stage, or `None` when no end was resolved. |
| `children` | Nested aligned chapter results. This overrides `TocEntryBase.children` so the recursive elements are `TocEntryResult` objects. |

The fields inherited by `TocEntryResult`, including `page_number_toc_page`, retain the
values and meanings documented for `TocEntryBase` in the
[stage-2 contract](#stage-2-contract-toc-extraction). An
alignment engine adds destination bindings without reparsing, normalizing, or
otherwise replacing the TOC entry.

Chapters that cannot be connected to a destination may be returned with
`title=None`, `page_start_key=None`, and
`page_end_key=None`.

The registered stage-3 implementation is documented under
[Stage 3: TOC alignment](#stage-3-toc-alignment).

### Pipeline wrapper orchestration

`TocPipelineCoreEngine` connects the three contracts as follows:

1. It creates one `TocPageInput` per paired image and ALTO file. The image
   filename stem becomes `page_key`, stems must be unique, and `position`
   follows input order.
2. It passes the complete page sequence to
   [stage 1](#stage-1-contract-toc-page-analysis).
3. After [stage 1](#stage-1-contract-toc-page-analysis) finishes, it determines
   the effective destination-title and
   destination-page-number capabilities:

   - Destination titles come from `TocPageAnalysisResult.destination_chapters`,
     or from the stage's deferred destination reader when configured.
   - When the core `page_numbers` argument is a sequence, its
     `PhysicalPageNumberEvidence` items are used as the complete external
     destination-page-number source. The sequence is sparse: an absent page
     key means that no external evidence is available for that page. Stage-1
     results do not supplement it, including when the sequence is empty.
   - When the core `page_numbers` argument is `None`, destination page numbers
     come from `TocPageAnalysisResult.destination_page_numbers`.
   - For either capability, `None` means it is unavailable, while `()` means
     it is implemented or externally supplied but contains no evidence.
   - If both effective capabilities are `None`, the wrapper raises
     `ValueError` at this point and does not invoke stages 2 or 3. If at least
     one capability is an empty or non-empty tuple, processing continues and
     the alignment implementation decides which available evidence to use.
   - Physical page numbers detected by stage 1 are pipeline inputs only and
     are not included in `TocResult`.
4. If [stage 1](#stage-1-contract-toc-page-analysis) returns no `toc_pages`, it
   logs a warning and returns an empty `TocResult` without invoking
   [stage 2](#stage-2-contract-toc-extraction) or
   [stage 3](#stage-3-contract-toc-alignment).
5. It passes `TocPageAnalysisResult.toc_pages` to
   [stage 2](#stage-2-contract-toc-extraction). When stage 2 returns entries,
   the wrapper calls any deferred destination reader on the remaining pages.
6. It passes the complete page sequence, the explicit selected TOC-page
   subset, stage 2's `TocBase`, and destination evidence to
   [stage 3](#stage-3-contract-toc-alignment).
   Beforehand it removes destination evidence located on selected TOC pages.
   It raises `ValueError` when a
   `DestinationPageEvidence.title.page_key` or
   `PhysicalPageNumberEvidence.page_key` is not present in the complete
   `TocPageInput` sequence created from the core input in step 1. It also
   raises `ValueError` when more than one destination-page-number evidence
   item refers to the same page key. Multiple destination-title evidence
   items for one page remain allowed.
7. It recursively prunes titleless entries from the stage-3 `TocResult`.
   An entry is retained when it has a TOC title, a destination title, or
   reviewed-work title evidence for an untitled review. The wrapper removes
   entries without this evidence and promotes their retained children into the removed
   entry's parent level. The pruned result is returned to
   `TocBindEngineBase`.

### Pipeline configuration and extension

#### Pipeline configuration

The complete MetaKat pipeline configuration nests the core and bind
configuration under `chapter`. The chapter core then nests its three stage
configurations under `page_analysis`, `extraction`, and `alignment`:

```json
{
  "chapter": {
    "core": {
      "name": "toc_core_engine_pipeline",
      "page_analysis": {
        "name": "toc_page_analysis_engine_yolo_alto",
        "model_path": "chapter/page_analysis/model.pt"
      },
      "extraction": {
        "name": "toc_extraction_engine_yolo_alto",
        "model_path": "chapter/extraction/model.pt"
      },
      "alignment": {
        "name": "toc_alignment_engine_fuzzy",
        "minimum_title_substring_similarity": 0.7,
        "maximum_destination_page_position_offset_from_expected": 2,
        "toc_monotonic_order_constraints": "auto",
        "minimum_toc_number_monotonicity_ratio": 0.9,
        "use_anchors": true,
        "solver_time_limit_seconds": null,
        "infer_chapter_ends": true,
        "minimum_toc_monotonicity_score_for_end_inference": 0.9
      }
    },
    "bind": {
      "name": "toc_bind_engine_base"
    }
  }
}
```

The central pipeline loader resolves every relative `*_path` and `*_dir`
value against the directory containing the main pipeline configuration before
constructing any engine. Engines receive only their prepared mapping. The
worker uses the downloaded engine directory as the base and rejects any path
that resolves outside it.

#### Adding a stage implementation

The three stage interfaces are structural `Protocol` types. Their signatures
are defined by the [stage-1](#stage-1-contract-toc-page-analysis),
[stage-2](#stage-2-contract-toc-extraction), and
[stage-3](#stage-3-contract-toc-alignment) contracts. A new class must:

1. accept its configuration mapping in the constructor;
2. implement the appropriate linked `process()` contract;
3. use a unique configuration `name`;
4. be added to the appropriate registry in
   `TocPipelineCoreEngine._load_stage()`;
5. have tests for its contract and registration.

Registration is explicit; placing a class in a package does not
make it discoverable automatically. A stage is free to use YOLO, a VLM, rules,
or an external service as long as it honors the same input/output models.

When a new implementation needs files, expose their paths through explicit
`*_path` or `*_dir` fields. Do not add stage-specific settings to the pipeline
wrapper unless they affect orchestration itself.

## Available stage implementations

This section documents the stage engines registered for
`toc_core_engine_pipeline`. Their models and interfaces are defined by the
[three-stage contracts](#replaceable-three-stage-pipeline-processing); the
algorithms described here are properties of the available engines, not
requirements of the pipeline.

| Stage | Config `name` | Implementation |
|---|---|---|
| [TOC page analysis](#stage-1-toc-page-analysis) | `toc_page_analysis_engine_yolo_alto` | TOC scan selection and destination-page proposals via YOLO + ALTO |
| [TOC page analysis](#engine-local-vllm-toc_page_analysis_engine_vlm_article_opening) | `toc_page_analysis_engine_vlm_article_opening` | TOC scan selection and local Qwen VLM article/review opening proposals |
| [TOC extraction](#stage-2-toc-extraction) | `toc_extraction_engine_yolo_alto` | TOC entry extraction via YOLO + ALTO |
| [TOC extraction](#engine-vision-language-model-toc_extraction_engine_vlm_prompts) | `toc_extraction_engine_vlm_prompts` | Remote/full-page VLM with bundled `book` or `article` prompts (`vlm_prompts/<profile>/`) and ALTO grounding |
| [TOC extraction](#engine-local-windowed-vllm-toc_extraction_engine_vlm_windowed) | `toc_extraction_engine_vlm_windowed` | Local windowed Qwen3.5 line24 + OCR TOC extraction over vLLM (book or article checkpoints) |
| [TOC alignment](#stage-3-toc-alignment) | `toc_alignment_engine_fuzzy` | Entry-to-destination alignment via physical-number anchors and global CP-SAT resolution |

### Stage 1: TOC page analysis

The following engines implement the
[stage-1 contract](#stage-1-contract-toc-page-analysis).

#### Engine: YOLO + ALTO (`toc_page_analysis_engine_yolo_alto`)

This engine detects page-layout regions with YOLO, fills their text from ALTO,
selects one consecutive TOC-page block, and returns destination-title
and physical-page-number evidence from pages outside that block.

##### TOC pages from the page types

The TOC pages are the ones the page-type stage classified `tableOfContents`:
its detection of TOC pages is reliable, so the engine does not second-guess
it. A document has one TOC, so the consecutive runs of such pages compete
(`toc_pages_from_page_types`): the longest run is the TOC, the one with the
greater mean page-type confidence on a tie, the first on a full tie. A stray
page classified as a TOC elsewhere in the document is ignored. Without a
`tableOfContents` page the document has no TOC pages.

Only when no page of the document has a page type - the page-type stage did
not run - are the TOC pages found from the detections and the TOC keywords,
as the rest of this section describes.

##### Configuration

```json
{
  "name": "toc_page_analysis_engine_yolo_alto",
  "model_path": "chapter/page_analysis/model.pt",
  "labels": {
    "Level1Title": "kapitola",
    "Level2Title": "jiny nadpis",
    "PageNumber": "cislo strany",
    "DestinationTitle": "nadpis v textu"
  },
  "label_deduplication_groups": [
    {
      "labels": ["kapitola", "jiny nadpis"],
      "minimum_coverage": 0.8
    }
  ],
  "toc_search_fraction": 0.25,
  "toc_candidate_min_title_count": 2,
  "toc_candidate_min_page_number_count": 2,
  "toc_candidate_window_height_multiplier": 10.0,
  "toc_candidate_min_window_height_fraction": 0.2,
  "toc_candidate_max_window_height_fraction": 0.5,
  "page_number_edge_band_ratio": 0.15,
  "page_number_edge_score_weight": 0.65,
  "toc_keywords": [
    "obsah",
    "content",
    "contents",
    "table of contents",
    "содержание",
    "зміст",
    "inhalt",
    "sommaire"
  ]
}
```

`toc_search_fraction` must be in `(0, 0.5]`. The two candidate-count
thresholds must be positive integers and both default to `2` when omitted.
`toc_candidate_window_height_multiplier` must be positive and defaults to
`10.0`. `toc_candidate_min_window_height_fraction` must be in `(0, 1]` and
defaults to `0.2`. `toc_candidate_max_window_height_fraction` must be in
`(0, 1]`, defaults to `0.5`, and must not be smaller than the minimum
fraction.

##### Geometry and text loading

`model_path` must identify the YOLO `.pt` model explicitly.

For every input page, the engine:

1. runs YOLO on the image;
2. reads the corresponding ALTO document;
3. aligns ALTO words to detected geometry using bidirectional containment and
   greatest-coverage word assignment;
4. exposes the resulting aligned regions to its page-analysis decisions.

Optional settings are `yolo_batch_size` (default `32`),
`yolo_confidence_threshold` (`0.25`), `yolo_image_size` (`640`),
`yolo_device` (`0`), and `minimum_overlap_coverage` (`0.65`).

The `labels` keys must be the supported `ChapterType` values `Level1Title`,
`Level2Title`, `PageNumber`, and `DestinationTitle`; their values must match
the YOLO model labels. Omitted keys retain the engine defaults. Unknown keys,
non-string values, and empty values are rejected.

A region becomes `DetectionEvidence` only if it has non-empty aligned ALTO
text, geometry, and input-geometry confidence. Its text is stripped ALTO text,
and its confidence is the YOLO geometry confidence.

`label_deduplication_groups` is passed by the shared `EngineYOLOALTO` to the
text-geometry-aligner `YOLOReader`. Its labels are raw YOLO model class names,
not `ChapterType` keys. Before ALTO word assignment, the reader compares
detections with different labels in the same group. The lower-confidence
detection is removed when the intersection covers at least
`minimum_coverage` of both boxes; confidence ties retain the detection produced
first by YOLO. Same-class detections and labels outside configured groups are
not affected. Each label may belong to only one group. Omitting the setting or
supplying an empty list disables deduplication.

##### Page-candidate decision

Pages are sorted by `position`. Before examining detection geometry, the engine
restricts candidate analysis to the beginning and ending search areas:

```python
distance_from_start = position
distance_from_end = page_count - position - 1

distance_from_start < page_count * toc_search_fraction
or distance_from_end < page_count * toc_search_fraction
```

| Parameter | Default | Meaning |
|---|---:|---|
| `toc_search_fraction` | `0.25` | Fraction of the document considered from each physical edge. |

`position` and both distances are zero-based, and both comparisons are strict.
Pages outside these search areas skip all candidate-region counting and window
analysis. They remain available as possible destination pages. The engine
collects their destination-title and physical-page-number evidence.

For pages inside the search areas, candidate selection considers regions with
the configured `Level1Title`, `Level2Title`, and `PageNumber` labels and non-null
input geometry. These are the regions remaining after configured cross-class
deduplication. Successfully aligned ALTO text is not required for this visual
decision.

For each relevant region, the engine takes the height of
`region.input_geometry.bounds`. Every
relevant region contributes one value regardless of its label, confidence, or
ALTO text match. The values are sorted and their statistical median is used:
the middle value for an odd count, or the arithmetic mean of the two middle
values for an even count.

The engine then calculates the vertical scanning-window height as:

```text
min(
    max(
        median relevant-region height
            * toc_candidate_window_height_multiplier,
        resolved page height
            * toc_candidate_min_window_height_fraction,
    ),
    resolved page height
        * toc_candidate_max_window_height_fraction,
)
```

| Parameter | Default | Meaning |
|---|---:|---|
| `toc_candidate_window_height_multiplier` | `10.0` | Multiplier applied to the median relevant-region height. |
| `toc_candidate_min_window_height_fraction` | `0.2` | Minimum window height as a fraction of the resolved page height. |
| `toc_candidate_max_window_height_fraction` | `0.5` | Maximum window height as a fraction of the resolved page height. |

The engine obtains the resolved page height in this order:

1. `TocPageInput.image_dimensions.height`, supplied from
   `MetakatPage.imageDim`;
2. `TocPageInput.alto_dimensions.height`, supplied from
   `MetakatPage.altoDim`;
3. the height read directly from `TocPageInput.image_path` with Pillow.

Failure to read the image in the third case raises `ValueError`; candidate
analysis does not estimate the height from OCR content or detection extent.

Regions are represented by their vertical bounding-box centers and sorted from
top to bottom. Each scanning window is a full-page-width horizontal band. Its
upper edge is placed at the vertical center (`y` coordinate) of a relevant
region, and its lower edge is that coordinate plus the calculated window
height. Horizontal coordinates do not affect window membership. A page
satisfies the visual predicate only when one such window contains:

```text
(Level1Title + Level2Title) >= toc_candidate_min_title_count
and
PageNumber >= toc_candidate_min_page_number_count
```

| Parameter | Default | Meaning |
|---|---:|---|
| `toc_candidate_min_title_count` | `2` | Minimum combined number of `Level1Title` and `Level2Title` detections in a window. |
| `toc_candidate_min_page_number_count` | `2` | Minimum number of `PageNumber` detections in the same window. |

With the defaults, at least two detected TOC titles of either level and at
least two detected page numbers must therefore occur inside the same related
vertical area. Detections elsewhere on the page do not contribute to that
window.

All qualifying windows contribute to the page score. The engine takes the
union of their title and page-number detections and counts each detection only
once, even when it occurs in several overlapping windows. The number of unique
detections in that union becomes the page's cumulative visual score for the
later consecutive-block decision.

The geometry of this same detection union defines the TOC area:

```text
toc_area_top = minimum detection bbox y
toc_area_bottom = maximum detection bbox y_max
```

These two bounds are diagnostic. `toc_area_top` is also the reference used to
report each keyword occurrence's absolute vertical distance from the detected
TOC area; neither bound is itself a keyword-acceptance boundary. Keyword
acceptance uses the uppermost participating detection's bottom edge as
described in
[Keyword and consecutive-block decision](#keyword-and-consecutive-block-decision).

##### Keyword and consecutive-block decision

For each accepted candidate, ALTO words are grouped by text line. Lines are
normalized by lowercasing, removing accents and punctuation, and collapsing
whitespace. Grouping supports multi-word keywords such as `table of contents`
while preventing a phrase from being assembled from unrelated words on
different lines. Consequently, a multi-word keyword split across ALTO lines
does not match. A configured normalized keyword is valid when it occurs within
a line whose top coordinate satisfies:

```text
keyword line top <= uppermost TOC detection bbox bottom
```

The uppermost TOC detection is the detection with the smallest bounding-box
`y` among the detection union that defines the TOC area in the page-candidate
decision. The right-hand side of the equation is that detection's bottom edge,
calculated as `y + height`. If several detections have the same smallest `y`,
the one with the smallest bottom edge supplies the boundary. The complete ALTO
page is searched, and the boundary accepts keyword lines above the TOC area as
well as keyword text inside or overlapping its uppermost detection.

Every valid occurrence is logged with its normalized keyword, ALTO line
bounding box, and vertical distance from `toc_area_top`. Keyword validity
remains a page-level boolean for consecutive-block selection, while diagnostic
logging retains every occurrence separately.

Accepted candidates are split into groups of consecutive page positions. For
each group:

- if it contains a keyword page, all pages before the first keyword page are
  removed from that group;
- otherwise the complete group is retained;
- its visual score is the sum of its page visual scores.

The selected group follows these priorities from the first row to the last:

| Rank | TOC candidate group |
|---:|---|
| 1 | Contains a TOC keyword |
| 2 | Greatest total visual score |
| 3 | Fewest pages |
| 4 | Earliest physical start position |

Therefore any keyword-containing group beats every group without a keyword,
regardless of visual score. For equal keyword presence and total evidence,
the shorter group represents the greater visual-evidence density. If length
also ties, the group beginning earlier in the document is selected. Exactly
this one final consecutive group becomes `toc_pages`.

If no page satisfies the visual predicate, no group is selected and the
engine returns `toc_pages=()`. The
[three-stage pipeline wrapper](#pipeline-wrapper-orchestration) then logs a
warning and ends processing without invoking stages 2 and 3.

##### Other outputs

Every page outside the selected group—including rejected TOC candidates—is a
possible destination page. Every usable `DestinationTitle` detection on
those pages becomes destination-title evidence. Collection applies no further
deduplication; any configured YOLO-reader deduplication has already happened
before alignment. This engine implements destination-title detection, so it
returns an empty tuple rather than `None` when no title evidence is found.

After the final TOC group is selected, stage 1 processes `PageNumber`
detections only on pages outside that group. It uses the YOLO + ALTO alignments
already produced during page analysis, parses each retained detection with
[`DecoratedPageNumberParser`](../page_number/README.md#decorated-page-number-parser),
and passes the successfully parsed `PhysicalPageNumberEvidence` candidates to
[`PhysicalPageNumberResolver`](../page_number/README.md#physical-page-number-resolver)
in `STANDARD` mode. The parser, the resolver and the evidence model are the
chapter engine's own copy (`engines/core/physical_page_numbers`) of the
page-number stage's, linked here for their description: the two engines do
not import from each other, and the copies evolve independently. The selected result, when present, is returned as
destination-page-number evidence for chapter alignment.

Stage 1 exposes these resolver parameters:

| Parameter | Default | Meaning |
|---|---:|---|
| `page_number_edge_band_ratio` | `0.15` | Resolver edge-band ratio. |
| `page_number_edge_score_weight` | `0.65` | Resolver edge-score weight. |

`page_number_edge_band_ratio` must be greater than `0` and smaller than `0.5`.
`page_number_edge_score_weight` must be in `[0, 1]`.

Successful physical-number results are returned as
fully parsed `PhysicalPageNumberEvidence` objects in
`TocPageAnalysisResult.destination_page_numbers`. Their precedence relative
to external evidence is defined by
[Pipeline wrapper orchestration](#pipeline-wrapper-orchestration). This
engine implements physical-number detection, so it returns an empty tuple
rather than `None` when no page-number evidence is found.

#### Engine: article-opening VLM (`toc_page_analysis_engine_vlm_article_opening`)

This implementation proposes article and review openings for periodical issues.
It selects the TOC run from the page-type stage. It uses physical page numbers
from the periodical page-number stage. Once extraction returns TOC entries,
it serves Qwen3.5-2B checkpoint 600 through the shared local vLLM launcher
and sends one request per candidate scan. Each request carries the scan's
ALTO text and a line24 image in the checkpoint's training format.

The local model is configured under `page_analysis.local`. For an untitled
review, the reviewed work's title and subtitle form one alignment string.

### Stage 2: TOC extraction

The following engines implement the
[stage-2 contract](#stage-2-contract-toc-extraction): the YOLO + ALTO
engine below and the
[vision-language model](#engine-vision-language-model-toc_extraction_engine_vlm_prompts).

#### Engine: YOLO + ALTO (`toc_extraction_engine_yolo_alto`)

This engine detects TOC components with YOLO, assigns ALTO text to them,
constructs title-associated TOC entries, and combines entries from all
selected pages into one hierarchy.

```mermaid
flowchart LR
    A[Selected TOC pages]
    B[YOLO and ALTO chapter candidates]
    C{Multi-column layout?}
    D[Ordered candidate groups]
    E[Filter and construct units per group]
    F[Flat reading-order units across pages]
    G[Infer PageNumber-only levels and build hierarchy]
    H[TocBase]

    A --> B --> C
    C -- No: page-wide group --> D
    C -- Yes: column groups --> D
    D --> E --> F --> G --> H
```

Each recognized aligned region with geometry becomes one flat internal
chapter candidate containing its `ChapterType`, source page key, bounding
box, optional stripped ALTO text, and optional YOLO confidence. Column
analysis and partitioning operate on these candidates before any TOC unit is
created. Both layout outcomes then produce the same representation: a
left-to-right sequence of candidate groups. An unsplit page is represented by
a sequence containing one page-wide group.

One shared loop processes every group. It removes candidates without complete
construction evidence, constructs units without knowing whether the group
represents a column or a complete page, and appends the group result to the
page result.
Page results are appended by ascending input-page position, producing one flat
reading-order unit sequence. The engine infers levels for its
`PageNumber`-only units and then constructs the hierarchy from that sequence.
TOC page-number parsing is documented separately under
[TOC page-number parsing](#toc-page-number-parsing).

##### Configuration

```json
{
  "name": "toc_extraction_engine_yolo_alto",
  "model_path": "chapter/extraction/model.pt",
  "labels": {
    "Level1Title": "kapitola",
    "Level2Title": "jiny nadpis",
    "Subtitle": "podnadpis",
    "PageNumber": "cislo strany",
    "PartNumber": "jine cislo"
  },
  "label_deduplication_groups": [
    {
      "labels": ["kapitola", "jiny nadpis"],
      "minimum_coverage": 0.8
    }
  ],
  "multicolumn_axis_min_count": 2,
  "multicolumn_axis_min_page_number_detection_count": 3,
  "multicolumn_axis_min_provisional_title_count": 1,
  "multicolumn_axis_spread_median_page_number_bbox_width_multiplier": 0.5,
  "multicolumn_axis_min_spread_page_width_fraction": 0.005,
  "multicolumn_axis_max_spread_page_width_fraction": 0.02,
  "multicolumn_axis_min_separation_page_width_fraction": 0.20,
  "multicolumn_axis_min_explained_page_number_fraction": 0.75,
  "multicolumn_axis_max_title_overlap_page_width_fraction": 0.03,
  "subtitle_max_vertical_gap_height_multiplier": 1.5,
  "subtitle_max_vertical_overlap_height_fraction": 0.25,
  "subtitle_min_horizontal_overlap_fraction": 0.25
}
```

The multi-column parameters are described with the corresponding
[page-number-axis and column-decision rules](#page-number-alignment-axes-and-the-column-decision).
The subtitle parameters are described with the corresponding
[TOC-unit construction rules](#title-bands-and-toc-unit-construction).

##### Geometry and text loading

`model_path` must identify the YOLO `.pt` model explicitly.

An empty `toc_pages` sequence returns `TocBase(())` without running YOLO or
reading ALTO. For non-empty input, every requested page must occur in the
resulting aligned document; if any page is missing, the extraction engine
raises `ValueError`.

For every selected TOC page, the engine:

1. runs YOLO on the image;
2. reads the corresponding ALTO document;
3. aligns ALTO words to detected geometry using bidirectional containment and
   greatest-coverage word assignment;
4. exposes the resulting `AlignmentRegion` objects, including unmatched YOLO
   regions, to its column and title-band decisions.

Optional settings are `yolo_batch_size` (default `32`),
`yolo_confidence_threshold` (`0.25`), `yolo_image_size` (`640`),
`yolo_device` (`0`), and `minimum_overlap_coverage` (`0.65`).

This engine also supports `label_deduplication_groups`. Each group contains at
least two raw YOLO model labels and a `minimum_coverage` in `(0, 1]`. For
differently labelled detections in the same group, the lower-confidence box is
removed when the intersection covers at least that fraction of both boxes;
confidence ties retain the detection produced first by YOLO. Same-class
detections are unaffected, each label may occur in only one group, and an
omitted or empty setting disables this deduplication. It runs in the YOLO
reader before ALTO assignment. The extraction engine performs no additional
geometry deduplication after alignment.

The `labels` keys must be the supported `ChapterType` values `Level1Title`,
`Level2Title`, `Subtitle`, `PageNumber`, and `PartNumber`; their values must
match the YOLO model labels. Omitted keys retain the engine defaults. Unknown
keys, non-string values, and empty values are rejected.

##### Page-number alignment axes and the column decision

Each selected TOC page is processed independently before its units are added
to the cross-page sequence. Every aligned region with a recognized configured
type and input geometry becomes a chapter candidate. Aligned ALTO text and
input-geometry confidence are optional at this point. Consequently, a
geometrically valid `PageNumber` candidate participates in alignment
clustering and provisional title-area validation even when OCR did not read
its text.

Before associating any number with a title, the engine estimates possible
columns directly from all raw `PageNumber` candidates. This ordering is
important: a title cannot consume a page number from a neighbouring column
before the column boundaries are known.

The engine resolves page width from `TocPageInput.image_dimensions`, then
`TocPageInput.alto_dimensions`, and finally by reading the input image. If
the image cannot be read or reports a non-positive width, the extraction stage
raises `ValueError`; it does not continue with a single-column fallback.

The right edge (`bbox.x_max`) represents a page-number detection because
numbers and ranges of different widths can still share the same vertical
alignment axis. The permissible complete spread around an axis is:

```text
axis_spread_tolerance = min(
    page_width * multicolumn_axis_max_spread_page_width_fraction,
    max(
        median_page_number_bbox_width
            * multicolumn_axis_spread_median_page_number_bbox_width_multiplier,
        page_width * multicolumn_axis_min_spread_page_width_fraction,
    ),
)
```

The defaults used to establish a supported page-number alignment axis are:

| Parameter | Default |
|---|---:|
| `multicolumn_axis_min_page_number_detection_count` | `3` |
| `multicolumn_axis_spread_median_page_number_bbox_width_multiplier` | `0.5` |
| `multicolumn_axis_min_spread_page_width_fraction` | `0.005` |
| `multicolumn_axis_max_spread_page_width_fraction` | `0.02` |

Using the median makes isolated wide ranges less influential. The minimum
page fraction prevents narrow one-digit boxes from producing an excessively
tight tolerance, while the maximum prevents wide detections from merging
distinct alignment clusters.

The engine sorts every page-number detection by `bbox.x_max`. It starts a
cluster at the leftmost remaining detection and adds subsequent detections
while the complete cluster span satisfies:

```text
cluster maximum x_max - cluster minimum x_max
    <= axis_spread_tolerance
```

The comparison is against the cluster minimum, not merely the previously
added detection, so a chain of locally close detections cannot grow past the
permitted complete spread. A cluster establishes a supported page-number
alignment axis when:

```text
cluster page-number detection count
    >= multicolumn_axis_min_page_number_detection_count
```

The median member `x_max` is the axis position. Clusters below the support
threshold do not establish alignment axes or columns.

For layout validation only, each `PageNumber` candidate supporting an axis
provisionally selects one `Level1Title` or `Level2Title` candidate. A title is
eligible when the page number's vertical centre lies within the title's full
vertical extent and the page number's horizontal centre lies to the right of
the title's horizontal centre. Eligible titles are ranked by the horizontal
gap between the title's right edge and the page number's left edge, clamped to
`0` for overlapping boxes. Ties prefer higher title confidence, then smaller
title `bbox.y`, and finally smaller title `bbox.x`. Missing confidence ranks
below any numeric confidence.

This provisional relationship does not consume either candidate and is not a
TOC-unit assignment. It is used only to determine whether the supported axes
have distinct, plausible title areas rather than representing ragged page
numbers in one column.

Multi-column processing is accepted only when all of these conditions hold:

1. At least `multicolumn_axis_min_count` supported page-number alignment axes
   exist.

   The default affecting this condition is:

   | Parameter | Default |
   |---|---:|
   | `multicolumn_axis_min_count` | `2` |

2. Every adjacent pair of supported axes satisfies:

   ```text
   right axis x - left axis x
       >= page_width * multicolumn_axis_min_separation_page_width_fraction
   ```

   The default affecting this equation is:

   | Parameter | Default |
   |---|---:|
   | `multicolumn_axis_min_separation_page_width_fraction` | `0.20` |

3. The supported axes explain enough raw page-number detections:

   ```text
   explained_detection_count = number of page-number detections whose x_max
       is within axis_spread_tolerance of the nearest supported axis

   explained_fraction =
       explained_detection_count / total_page_number_detection_count

   explained_fraction
       >= multicolumn_axis_min_explained_page_number_fraction
   ```

   The default affecting this equation is:

   | Parameter | Default |
   |---|---:|
   | `multicolumn_axis_min_explained_page_number_fraction` | `0.75` |

4. Every supported axis has at least
   `multicolumn_axis_min_provisional_title_count` distinct vertically
   compatible provisional titles. Multiple page-number detections that
   provisionally select the same title count as one title.

   The default affecting this condition is:

   | Parameter | Default |
   |---|---:|
   | `multicolumn_axis_min_provisional_title_count` | `1` |

5. For every adjacent pair of axes, provisional titles associated with the
   right axis form a distinct title area:

   ```text
   median right-axis title bbox x
       >= left page-number axis x
          - page_width * multicolumn_axis_max_title_overlap_page_width_fraction
   ```

   The default affecting this equation is:

   | Parameter | Default |
   |---|---:|
   | `multicolumn_axis_max_title_overlap_page_width_fraction` | `0.03` |

   A single-column TOC can contain two or more apparent page-number axes
   because its numbers are ragged or skewed. In that case, the titles
   provisionally associated with the right-hand axis still begin in the title
   area left of the preceding axis, so column processing is rejected.

Both `multicolumn_axis_min_page_number_detection_count` and
`multicolumn_axis_min_count` must be integers of at least `2`.
`multicolumn_axis_min_provisional_title_count` must be an integer of at least
`1`.
`multicolumn_axis_spread_median_page_number_bbox_width_multiplier` must be
finite and greater than zero. Minimum axis spread and maximum axis-title
overlap fractions must be in `[0, 1]`; maximum axis spread and minimum axis
separation fractions must be in `(0, 1]`. The minimum axis-spread fraction
cannot exceed the maximum.

If any condition fails, the engine does not split the page. It applies
page-wide title association and ordinary top-to-bottom unit order. Diagnostic
logging records whether column processing was accepted or rejected, the
adaptive spread tolerance, supported axis positions, support counts and
spreads, provisional title counts, or the rejection reason.

Supported layouts and known limitations:

- Multi-column processing is designed for one vertical group of columns. The
  expected reading order is the complete leftmost column from top to bottom,
  followed by each subsequent column from left to right.
- Grid-like TOCs containing multiple horizontal groups of columns are not
  supported. For example, a layout whose intended order is all columns in the
  upper row followed by all columns in the lower row requires both horizontal
  group detection and column detection within each group. This engine does
  not estimate those horizontal groups and would instead traverse the entire
  leftmost alignment-axis column before moving right, producing an incorrect
  reading order.
- Each column must provide enough geometrically aligned page-number
  detections to establish its axis. A column with fewer than
  `multicolumn_axis_min_page_number_detection_count` detections cannot be
  recognized, even when its titles are otherwise clear.
- Strongly ragged, curved, or skewed page-number alignment can prevent an
  axis from satisfying the spread checks. The page then uses the unsplit
  top-to-bottom fallback.
- Titles spanning multiple columns, decorative page-number-like detections,
  or unusually overlapping title areas can invalidate the distinct-title-area
  check or associate a title with the wrong axis.

##### Column partition

When multi-column processing is accepted, candidates are partitioned before
TOC-unit construction:

- A `Level1Title`, `Level2Title`, or `Subtitle` detection belongs to the closest
  axis at or to the right of its bounding-box right edge. If no axis lies to
  its right, it belongs to the axis nearest its right edge.
- A `PartNumber` belongs to the first axis at or to the right of its
  horizontal centre. If no such axis exists, the detection is discarded
  because its column cannot be determined reliably.
- A `PageNumber` belongs to the column of its nearest axis when the distance
  between its right edge and that axis is at most `axis_spread_tolerance`. If
  the distance is greater, the detection is discarded because its column
  cannot be determined reliably.

This step only partitions chapter candidates into columns; it does not
associate numbers with titles or construct TOC units. Its complete output is
one candidate group per accepted axis, ordered from the leftmost axis to the
rightmost. Each group can contain `Level1Title`, `Level2Title`, `Subtitle`,
`PartNumber`, and `PageNumber` candidates. Only after this partition is
complete does TOC-unit construction receive those column-local groups.
Subtitle assignment therefore operates only on the candidates already
assigned to its group and needs no multi-column awareness.

##### Title bands and TOC-unit construction

Both layout outcomes are represented as a sequence of candidate groups. An
accepted multi-column layout supplies one group per column in left-to-right
order. A rejected layout supplies a sequence containing one group with all
page candidates.

Before [constructing units](#title-bands-and-toc-unit-construction), one shared filtering step removes every candidate
that lacks non-empty aligned ALTO text or input-geometry confidence. This is
the only readiness filter used by either layout outcome. A geometry-only
candidate can therefore contribute to the preceding
[column decision](#page-number-alignment-axes-and-the-column-decision) but
cannot populate a TOC unit.

The same unit-construction method processes each remaining group and receives
no layout, column-axis, or processing-mode information. Every `Level1Title` or
`Level2Title` candidate received by this method starts one TOC unit. Candidates
are processed by ascending bounding-box `y`, using ascending `x` to make
equal-height ordering deterministic. The complete vertical extent of the
title box defines its horizontal association band within that candidate
group.

`PageNumber` association is decided as follows:

1. Its vertical centre must lie within the complete vertical extent of the
   title box:

   ```text
   title bbox y
       <= PageNumber bbox vertical centre
       <= title bbox y_max
   ```

2. Its horizontal centre must lie to the right of the title's horizontal
   centre:

   ```text
   PageNumber bbox horizontal centre
       > title bbox horizontal centre
   ```

3. Eligible candidates whose boxes are horizontally outside the title are
   separated from candidates whose boxes overlap it:

   ```text
   PageNumber is outside when:
       PageNumber bbox x >= title bbox x_max
   ```

   When at least one outside candidate exists, only outside candidates remain
   eligible for selection. Overlapping candidates are considered only when
   no outside candidate exists.

4. Within the selected candidate group, distance is measured between the
   right edge of the title box and the left edge of the `PageNumber` box:

   ```text
   page_number_distance = abs(
       PageNumber bbox x - title bbox x_max,
   )
   ```

   Candidate selection follows the
   [assignment ranking summary](#assignment-ranking-summary).

`PartNumber` association is the horizontal mirror of this process. It uses
the same vertical-centre eligibility rule, but its horizontal centre must lie
to the left of the title's centre. A `PartNumber` is outside when its right
edge is at or to the left of the title's left edge, and its distance is
measured between those two facing edges. Its complete selection priority is
shown in the [assignment ranking summary](#assignment-ranking-summary).

An assigned number is removed immediately and cannot be assigned to another
title. Consequently, an earlier title in top-to-bottom processing order owns
a number that would also be eligible for a later overlapping title band. With
accepted column processing, candidates from other columns are never
considered by either selection.

Every title produces a unit even when neither number can be assigned.
Unassigned page numbers produce separate titleless TOC units so that an
alignment engine can use them as number evidence. Unassigned part numbers are
discarded because they cannot independently identify a TOC entry.

At this point, basic unit construction is complete. Every unit has its title,
part number, and page number assignments, and the group-local unit list is in
top-to-bottom reading order. Every unit has `subtitle=None`.

###### Subtitle assignment to constructed units

The `Subtitle` class (`podnadpis`) was annotated on the synopsis printed with an
entry, so an assigned candidate becomes the entry's `description_toc_page`,
not a subtitle. The class and its parameters keep their names, which the
trained model and the engine configurations use.

The unit-construction method then assigns the remaining `Subtitle` candidates
to the completed units. A subtitle never creates a standalone unit. Only
titled units in the same candidate group are considered. The title must start
no lower than the subtitle, and the signed vertical gap is:

```text
subtitle_vertical_gap = Subtitle bbox y - title bbox y_max
```

The gap may be slightly negative to accommodate overlapping detections, but
must satisfy both configured limits:

```text
subtitle_vertical_gap
    >= -min(title bbox height, Subtitle bbox height)
        * subtitle_max_vertical_overlap_height_fraction

subtitle_vertical_gap
    <= max(title bbox height, Subtitle bbox height)
        * subtitle_max_vertical_gap_height_multiplier
```

The boxes must also overlap horizontally. Their overlap is normalized by the
width of the smaller box:

```text
subtitle_horizontal_overlap_fraction =
    horizontal intersection width
    / min(title bbox width, Subtitle bbox width)
```

It must be at least `subtitle_min_horizontal_overlap_fraction`. Zero-width
boxes are ineligible. The defaults are:

| Parameter | Default |
|---|---:|
| `subtitle_max_vertical_gap_height_multiplier` | `1.5` |
| `subtitle_max_vertical_overlap_height_fraction` | `0.25` |
| `subtitle_min_horizontal_overlap_fraction` | `0.25` |

The maximum-gap multiplier must be finite and greater than zero. Both fraction
parameters must be finite values in `[0, 1]`.

The completed units are processed in group reading order. Titleless units are
skipped. For each titled unit, the best still-unassigned eligible subtitle is
selected according to the
[assignment ranking summary](#assignment-ranking-summary).

The selected subtitle is assigned to that unit and immediately removed from
the available pool, so it cannot be reassigned to a later unit. Each unit can
therefore receive at most one subtitle. Subtitle detections left in the pool
after the final unit are unassigned.

###### Assignment ranking summary

For number candidates, the outside/overlapping choice establishes the
selection pool before ranking. The remaining priorities are applied from the
first row to the last:

| Rank | `PartNumber` | `PageNumber` | `Subtitle` |
|---:|---|---|---|
| 1 | Smallest left-facing horizontal edge distance | Smallest right-facing horizontal edge distance | Smallest absolute vertical gap |
| 2 | Highest confidence | Highest confidence | Highest confidence |
| 3 | Greatest bounding-box area | Greatest bounding-box area | Greatest horizontal overlap |
| 4 | Greatest bounding-box width | Greatest bounding-box width | Greatest bounding-box area |
| 5 | — | — | Greatest bounding-box width |

For an accepted multi-column layout, columns are traversed from left to right
and units inside each column from top to bottom. For an unsplit page, all units
are traversed from top to bottom. The resulting page sequences are appended in
page order, creating the flat sequence used for
[hierarchy construction](#hierarchy-construction).

##### Hierarchy construction

Units created from `Level1Title` candidates have level 1, and units created
from `Level2Title` candidates have level 2. `PageNumber`-only units created from
unassigned page-number candidates have no model-derived level. Such a unit
uses the level of the most recent preceding unit with a title. If no preceding
titled unit exists, it uses level 1. Following units do not affect this
decision.

The selected TOC pages are traversed by ascending `TocPageInput.position`.
Within each page, units follow the reading order established by
[TOC-unit construction](#title-bands-and-toc-unit-construction): either
top-to-bottom order or accepted column-wise order. Units from all TOC pages
are therefore processed as one sequence ordered first by page position and
then by the per-page reading order. Level inference for `PageNumber`-only
units operates on this complete sequence rather than restarting for each page.
Consequently, a `PageNumber`-only unit at the beginning of a TOC page can
inherit its level from the last titled unit on the preceding TOC page.

For an entry at level `N`, the parent is the most recent active entry at the
nearest lower level. If none exists, the entry becomes a root. The new entry
then becomes the active entry for its own level, and entries at deeper levels
are removed from the temporary active-parent stack. This only controls where
subsequent entries are attached; it does not remove or modify entries already
added to the hierarchy.

For example, this level sequence:

```text
1 Chapter A
2 Section B
2 Section C
1 Chapter D
2 Section E
```

produces:

```text
Chapter A
├── Section B
└── Section C
Chapter D
└── Section E
```

`Section C` replaces `Section B` as the active level-2 entry. `Chapter D` then
replaces `Chapter A` as the active level-1 entry and clears the temporary
level-2 parent choice, so `Section E` is attached to `Chapter D`. Because
units from all TOC pages share this active-parent stack, the hierarchy can
continue across TOC page boundaries.

After its level is inferred, a `PageNumber`-only unit participates in the same
parent and active-level rules as a titled unit. It can therefore replace the
active entry at its inferred level and can become the parent of a later,
deeper-level entry.

This engine's model mapping produces two levels, but `TocBase` itself can
represent arbitrary depth and a future extraction engine may return more.

When materializing the hierarchy, this implementation converts every retained
`PageNumber` candidate into `TocPageNumberEvidence` with the reusable
[`ArabicRomanTocPageNumberParser`](#arabic-and-roman-toc-page-number-parser).

#### Engine: vision-language model (`toc_extraction_engine_vlm_prompts`)

This engine asks a vision-language model for the whole TOC at once: all
selected TOC pages, their images attached in page order and the ALTO text of
each under its image index, go in one request. Select the bundled prompts and schema with `prompt_profile` (`book` or
`article`), stored under `toc_extraction/vlm_prompts/<profile>/` (`prompt_system.txt`,
`prompt_user.txt`, `schema.json`), parallel to `biblio/engines/core/vlm_prompts/{monograph,periodical}/`.
The `article` profile handles article bylines, sections, parallel titles, and
reviews. The `book` profile is the default and uses the book TOC resources in
`toc_extraction/vlm_prompts/book/` (smart_digiline `books_toc.2026-10-20`,
`prompt_toc.txt`, its newest revision, v3 "OCR grounding"; the complete run
there used v2). The prompt is written for N images. MetaKat moved the page
data - the OCR of each image under its index - to the user prompt, so that
the system prompt is the same in every request and can be cached
(`vlm.prompt_cache`), and left out the rules for human annotations and the
TOC drafts made from them, since MetaKat has neither. It reads a subtitle
apart from the title, by the same rule as the monograph biblio prompt, and
the persons and bodies of an entry's byline - a proceedings volume's or an
anthology's contributors - as the NDK describes a chapter (`<subTitle>`,
`<name>`), as `agents` with the roles and name types the VLM biblio prompts
ask for too. How to read the OCR is
the VLM engines' shared `{{ ocr_rules }}` (metakat.common.vlm), followed by
the TOC's own remarks on it. The prompts receive
`images` (the page keys) and `ocr` (a line per `TextLine`, a blank line
between `TextBlock`s, None for a page without text). The client, the API or
local endpoint and its configuration are those of `metakat.common.vlm`, as
for the VLM biblio cores:

```json
{
  "name": "toc_extraction_engine_vlm_prompts",
  "vlm": {
    "api_url": "https://openrouter.ai/api/v1",
    "model": "openai/gpt-6-luna",
    "api_key_env": "OPENROUTER_API_KEY",
    "reasoning_effort": "medium",
    "zdr": true
  },
  "confidence": 0.95
}
```

`system_prompt_path` and `user_prompt_path` may replace the prompts; the schema
is the stage's own. `local` serves a local model with vLLM while the stage
runs, which needs `--limit-mm-per-prompt` to allow as many images as the
longest TOC.

The model returns the entries as a flat list in reading order with their
level, so they are built into the `TocBase` tree as the YOLO engine builds
it: the parent of an entry is the nearest preceding entry of a smaller level.
Of each entry the engine reads:

| Reply | `TocEntryBase` |
|---|---|
| `tocPage`, the index of the image the entry starts on | `toc_page_key` |
| `titleInfo[].title` of the main version - the one not flagged `translated`, the first if all are | `title_toc_page`; its `translated` as `title_translated_toc_page` |
| the main version's `subTitle` | `subtitle_toc_page` |
| the main version's `description`, its synopsis | `description_toc_page` |
| the main version's `lang` | the `lang` of the title, subtitle and synopsis evidence, so of their values (`<titleInfo lang>`, `<abstract lang>`) |
| the other `titleInfo[]` objects, the parallel versions flagged `translated`, each with its title, subtitle, synopsis and `lang` | `parallel_titles_toc_page` (`TocTitleVersion`); bound after the main version in `titleTocPage`, `subTitleTocPage` (flagged `translated`) and `abstractTocPage`, a titleInfo group each |
| `agents[]`, each in its `role`, with its `type`, its `termsOfAddress[]`, its life `dates`, its `description[]` and its `affiliation[]`; each is located on its own, except an affiliation printed in its agent's description, which takes its words from there | `agents_toc_page`; bound to `termsOfAddressTocPage`, `nameDateTocPage`, `nameDescriptionTocPage` and `affiliationTocPage`, in the agent's group |
| `etal`, the phrase saying there are more agents than named | `etal_toc_page`, bound to `etalTocPage` |
| `designation`, the whole printed entry marker with its words and punctuation | `designation_toc_page`, bound to `designationTocPage` |
| `partNumber`, the numbering without its words | `part_number_toc_page` |
| `pageReference`, the reference as printed | `page_reference_toc_page` |
| `kind`, heading or item | `kind_toc_page`, with the configured `confidence` |
| `pages`, the reference split into its pages (strings) and ranges (`start`, `end`) | `page_runs_toc_page`, bound as the page numbers; and `page_number_toc_page`, its pages parsed by `ArabicRomanTocPageNumberParser.parse_page`, for the alignment: one page a single number, one range a range (its start alone when the end is lower or in another numeral system), several runs a list of their first pages, and no number when a page is not one (`12a`) or there are none (`mapa za titulem`) |

An entry printed with only its designation ("Kapitola 3") has no title. The
NDK titles such a chapter by it, its example being "Kapitola 3" (Pravidla pro
popis monografií 2.1), but that title is made from `designationTocPage` by the
normalization, which also settles its punctuation ("Kapitola 3." as printed);
`designationTocPage` itself is not exported to MODS. The part number is
printed in the designation's words, and a word goes to one value only, so the
part number takes its words from the designation.

A grouping heading is an entry like any other: a heading and an item are
both chapters, placed in the hierarchy by their `level`, and the `kind` is
kept beside it.
The model's split of the reference is used rather than parsing
`pageReference` again, which fails on a range inside a list (`58, 69, 81—83`),
on `125., 138., 286` and on a page like `12a`. Parallel title versions are inspected only to decide whether
column reordering is safe.

The model names no regions, so each value is located afterwards among the ALTO
words of all the TOC pages, read in one pass as one text: `align_pages` stacks
the pages one below the other, so an entry is found wherever it is printed,
whatever `tocPage` the model gives it, and a value running over a page break
is found too. Such a value gets the page it starts on, with the box and ALTO
IDs of its words there, as a value's evidence names one page. Text-geometry-aligner's `ordered-groups` mode locates one anchor per entry
in sequence, then matches the other fields nearby without imposing their JSON
field order. Matching uses exact/fuzzy candidates with lowercase and punctuation
normalization. Clear sequential two-column layouts can be reordered within each
original page; ambiguous layouts retain their OCR order. Column reordering is
disabled for the whole TOC if any entry contains multiple nonempty `titleInfo`
versions, avoiding left-column-first reading of parallel translations. This is
a conservative heuristic, not a general layout classifier. The original OCR
geometry and IDs are preserved; each word is given to at most one value within
an alignment pass. A located value gets its page, box and ALTO IDs; one
not found keeps only the entry's page, without a box. Every value carries the
configured `confidence`. A TOC whose reply is still invalid after
`max_attempts` is logged as an error and gives no chapters.

#### Engine: windowed VLM (`toc_extraction_engine_vlm_windowed`)

This engine runs the fine-tuned local Qwen3.5 line24 + OCR TOC models (book or
article checkpoints) through MetaKat's existing vLLM lifecycle
(`metakat.common.vlm.local_server.serve`). Both book and article checkpoints
share the same ALTO windowing, visual markers, prompt contract, and JSON output
envelope (`{"entries": [...]}`); the selected checkpoint in `local.model_dir`
determines whether book or article entries are produced.

For each selected TOC scan in order:

1. `vlm_windowed/windowing.py` estimates column gutters and spanning divider headings from
   ALTO word coordinates, partitions the scan into reading-order regions, and
   plans deterministic windows of up to `max_lines` rows (default `32`, capped
   at 2,200 OCR characters) with up to two context rows above and below.
2. Each crop is resized with the training `line24` rule (`min_width=512`,
   `max_image_tokens=2500`). A 12-pixel left margin is added with a solid black
   stripe beside the target rows where entries may start.
3. On the first window of every TOC scan after the first, the preceding scan's
   last two available OCR rows and corresponding image strips are stitched
   above the current crop, separated by a 12-pixel horizontal black-and-white
   checker band whose normalized `y` position (0–1000) is passed in the prompt.
4. Each window prompt carries the rolling previous TOC context (active
   `headings` and last two `recentItems`), surrounding OCR, and target-region
   coordinates.
5. Every entry's window-local `tocPage` (`0` for single-page views; `0` or `1`
   for stitched views) is mapped back to the document TOC scan index, and all
   assembled entries are grounded in ALTO and converted into the shared
   `TocBase` hierarchy via the same `entries_to_toc_base` helper used by
   `toc_extraction_engine_vlm_prompts`.

```json
{
  "name": "toc_extraction_engine_vlm_windowed",
  "local": {
    "model_dir": "toc/core/toc_extraction_engine_vlm_windowed/metakat-article-toc-qwen",
    "served_model_name": "metakat-article-toc-qwen",
    "vllm_args": [
      "--max-model-len", "7168",
      "--limit-mm-per-prompt", "{\"image\":1}",
      "--default-chat-template-kwargs", "{\"enable_thinking\":false}",
      "--enforce-eager"
    ]
  },
  "confidence": 0.95
}
```

### Stage 3: TOC alignment

The following engine implements the
[stage-3 contract](#stage-3-contract-toc-alignment).

#### Engine: fuzzy alignment (`toc_alignment_engine_fuzzy`)

This engine combines exact matches between parsed page-number values, fuzzy
title matches, and positional constraints to resolve TOC entries to physical
destination pages. Number matching compares the numeral system and integer
value of the first normalized TOC item with the corresponding parsed physical
page number. For a range this is its start; for a list it is its first item.
The engine can align unambiguous numbers without destination titles and can
use title matching without physical page numbers.

The two optional destination-evidence inputs describe independent sources of
information:

- `destination_chapters` supplies titles detected on possible destination
  pages;
- `destination_page_numbers` supplies physical page numbers detected on
  possible destination pages.

For either input, `None` means that its source is not implemented, an empty
sequence means that the source is implemented but found no evidence, and a
non-empty sequence supplies evidence for alignment. The fuzzy engine can run
with either source alone or with both sources.

For every input TOC entry, the engine preserves the original `TocEntryBase`
fields and hierarchy from `TocBase` unchanged. It produces the corresponding
`TocEntryResult` by adding only `title`, `page_start_key`, and
`page_end_key`.

When this engine directly receives `None` for both inputs, it has no
destination evidence from which to create anchors or title matches and leaves
all three added fields as `None` for every entry.

##### Configuration

```json
{
  "name": "toc_alignment_engine_fuzzy",
  "minimum_title_substring_similarity": 0.7,
  "maximum_destination_page_position_offset_from_expected": 2,
  "toc_monotonic_order_constraints": "auto",
  "minimum_toc_number_monotonicity_ratio": 0.9,
  "use_anchors": true,
  "solver_time_limit_seconds": null,
  "infer_chapter_ends": true,
  "minimum_toc_monotonicity_score_for_end_inference": 0.9
}
```

`minimum_title_substring_similarity` must be in `[0, 1]`;
`maximum_destination_page_position_offset_from_expected` must be a
non-negative integer; `toc_monotonic_order_constraints` must be `"auto"`,
`"yes"`, or `"no"`; and `minimum_toc_number_monotonicity_ratio` must be in
`[0, 1]`. `use_anchors` must be a boolean. `solver_time_limit_seconds` must be
`null` or a positive finite number. `null` imposes no solver time limit and is
the default. `infer_chapter_ends` must be a boolean, and
`minimum_toc_monotonicity_score_for_end_inference` must be `null` or in
`[0, 1]`; both are described under
[Chapter end inference](#chapter-end-inference).

The engine always calculates an internal TOC monotonicity score from parsed TOC
start-page values in flattened TOC order. The score is not reported in
`TocResult`; it is evidence the engine keeps to itself and uses for the two
independent decisions below. Values are grouped by numeral system,
so a transition from Roman front matter to Arabic main matter is not treated as
a decrease. Groups containing fewer than two parsed values do not provide
comparable evidence and are excluded. Within every remaining group, the engine
finds the longest nondecreasing subsequence; repeated page values are therefore
monotonic. The score is:

```text
sum of longest nondecreasing subsequence lengths
-------------------------------------------------
sum of parsed values in comparable numeral-system groups
```

If no numeral-system group contains at least two parsed values, the score is
`None`.

`"yes"` always enables TOC monotonic-order constraints and `"no"` always
disables them. `"auto"` enables them when the score is at least
`minimum_toc_number_monotonicity_ratio`. When the score is `None`, auto mode
also enables TOC monotonic-order constraints because there is no evidence of
non-monotonicity. The forced modes never replace or otherwise falsify the
calculated score, so they do not change what
[Chapter end inference](#chapter-end-inference) sees.

Alignment flattens the reference hierarchy in pre-order, performs all matching
on that flat sequence, and reconstructs the original hierarchy afterward.
Hierarchy levels do not constrain destination matching.

The complete document is available through `pages`, but this engine removes
the explicit `toc_pages` subset from its destination position map. Selected
TOC pages therefore cannot become number anchors, title destinations, or
range-end candidates.

##### Number evidence used for alignment

The engine does not parse either number source. It indexes the `value` and
`numeral_system` already present in each destination
`PhysicalPageNumberEvidence`, and consumes each TOC entry's
`TocPageNumberEvidence.normalized_items` produced by
[stage 2](#stage-2-contract-toc-extraction). The first item supplies
the TOC start value; a valid range's second item supplies its end. A physical
or TOC number without normalized semantic values cannot create a number
anchor, although the TOC entry's title can still be matched. The alignment
engine passes the original `TocPageNumberEvidence` object through to the
corresponding `TocEntryResult` unchanged.

##### Title similarity

Titles are lowercased, Unicode-decomposed, stripped of combining accents,
punctuation-normalized, and whitespace-collapsed. Comparison is then
**asymmetric**: `title_similarity(candidate, reference)` treats the TOC entry
as the reference — what the document says the chapter is called — and the
destination-page heading as the uncertain reading tested against it.

| Case | Comparison |
|---|---|
| The TOC entry is **shorter** than the heading | It is looked for anywhere inside the heading: `1 - substring_levenshtein_distance(entry, heading) / len(entry)` |
| The TOC entry is **longer or equal** | The two are compared whole: `1 - levenshtein_distance(heading, entry) / len(entry)` |

The first case is what the licence is for: a destination heading often carries
more than its TOC entry — a running head, a subtitle, a chapter number set into
the heading — and that surrounding text should not be penalized. A heading
`1. ÚVOD` matches a TOC entry `Úvod` exactly.

The second case gets no such licence, which is what keeps a stray heading
detection out. Locating whichever title happened to be shorter inside the other
meant a one-character heading scored a perfect `1.0` against any TOC entry
containing that character — enough on its own to satisfy
`minimum_title_substring_similarity` and win an alignment. Compared whole, `U`
against `Úvod do problematiky` scores `0.05`.

The asymmetry has one cost worth knowing: text the **TOC entry** carries and
the heading does not now counts against the match. A TOC entry `1. Úvod`
against a heading `ÚVOD` scores `0.667`, below the `0.7` default, where it
previously matched at `1.0`. Extraction keeps chapter numbers in
`TocEntryBase.part_number_toc_page` rather than in the title, so this affects entries
whose number leaked into the title text rather than well-formed ones.

An entry with a subtitle read apart from its title (`subtitle_toc_page`, which
the VLM extraction reads) is the reference twice: the title followed by the
subtitle, joined by a space - the whole entry, as it was matched while the
subtitle stayed in the title - and the title alone, and the better score
counts. A heading may print both or only the title: `INTRODUCTION` against
the entry `Introduction` with the subtitle `Background` scores `1.0` by the
title alone, where the joined `Introduction Background` scores `0.522`.

##### Anchor candidates

When `use_anchors` is `false`, the engine skips this entire section and sends
every TOC entry to unified resolution.

An anchor begins with an exact match between a parsed TOC start value and a
physical page value in the same numeral system. The following table separates
the four possible cardinalities of that number match.

###### Cardinality rules and tie-breaking

The following table contains the complete anchor-candidate rule for every
number-match cardinality. Each column is independent. A lower rank applies
only when that column contains a rule at that rank and every higher-ranked
value ties. A rank-1 cell that states an outcome rather than a preference is
the complete decision rule for that column.

| Rank | One TOC entry → one page | One TOC entry → multiple pages | Multiple TOC entries → one page | Multiple TOC entries → multiple pages |
|---:|---|---|---|---|
| 1 | Create a number-only anchor when the page has no destination-title detections; otherwise require exactly one qualifying title match on that page | Require exactly one qualifying title match across all exact-number pages | Greatest number of assigned entries | Create no anchor candidates; defer the entries to unified non-anchor resolution |
| 2 | — | — | Greatest total title similarity | — |
| 3 | — | — | Greatest total TOC-title and destination-title confidence | — |
| 4 | — | — | Lexicographically earliest sequence of assigned destination detections in destination reading order | — |

A qualifying title match reaches `minimum_title_substring_similarity`.
Destination reading order is ascending bounding-box `y`, then `x`, then
original destination index.

- **One TOC entry → one page.** Rank 1 is the complete rule. With no
  destination-title detections, the exact number match creates a number-only
  anchor candidate. Otherwise exactly one qualifying match is required; zero
  or multiple matches reject the anchor, so a titleless TOC entry cannot
  anchor in this situation. An attached detection is claimed immediately.

- **One TOC entry → multiple pages.** Rank 1 is the complete rule. Exactly one
  qualifying title match must exist across the complete exact-number page
  group; it selects the anchor page and is claimed immediately. Zero or
  multiple matches create no anchor candidate.

- **Multiple TOC entries → one page.** Assignment is one-to-one and
  order-preserving. TOC entries use flattened TOC order and destination
  detections use destination reading order. Only qualifying pairs
  participate; each entry and detection can be assigned once, and assignments
  may skip either side but cannot cross or reverse. Ranks 1–3 maximize the
  assigned count, similarity, and confidence. At rank 4, assignments are
  compared in TOC-entry order and the first differing assigned destination
  prefers the earlier detection in destination reading order. This comparison
  makes selection independent of search traversal. Only assigned entries
  become anchor candidates, and their detections are claimed.

- **Multiple TOC entries → multiple pages.** Rank 1 is the complete rule. The
  relationship is too ambiguous to establish anchor bounds, so it creates no
  anchor candidates and remains available for
  [unified non-anchor resolution](#unified-non-anchor-resolution).

###### Document-wide anchor-chain selection

Every candidate produced by the cardinality table is available to the
document-wide anchor chain. Dynamic programming compares the possible
monotonic chains and selects the best-scoring one. Within a chain, entry
indices must increase and physical positions must not decrease, so multiple
chapters may share one page.

The following table is the complete tie-breaking order. A lower rank is
considered only when every higher-ranked value ties:

| Rank | Document-wide anchor chain |
|---:|---|
| 1 | Greatest number of anchors |
| 2 | Greatest total title similarity |
| 3 | Greatest total confidence of all evidence used by the anchors |
| 4 | Chain containing the earliest differing entry in flattened TOC order |

For rank 3, every anchor contributes its TOC page-number confidence and its
physical-page-number confidence. An anchor supported by title matching also
contributes its TOC-title and destination-title confidence.

For rank 4, each chain is represented by its increasing sequence of flattened
TOC entry indices. At the first differing index, the chain containing the
earlier entry wins. Only anchors in the selected chain are subsequently used
to define alignment bounds and offsets; all other anchor candidates are
ignored.

##### Unified non-anchor resolution

After optional anchor selection, every remaining TOC entry is resolved by one
document-wide Google OR-Tools CP-SAT model. The engine creates all valid
entry-to-page candidates and the solver selects one globally compatible
assignment.

Each candidate contains the flattened TOC entry index, destination page and
physical position, optional destination-title detection, evidence source,
optional ideal-position delta, title similarity, confidence, and geometry.
A page may be used by multiple entries, but a destination-title detection may
be used only once.

###### Anchor bounds and ideal positions

When anchors and TOC monotonic-order constraints are both active, each entry
uses inclusive physical bounds from its closest preceding and following
selected anchors in flattened TOC order. Either bound may be absent.

For an entry with a parsed TOC number, every surrounding anchor in the same
numeral system proposes:

```text
physical anchor position - printed TOC number
```

The physical position is zero-based `TocPageInput.position`; it is not
`MetakatPage.pageIndex` and is not the printed page number. An ideal position
is available when all applicable anchors produce one distinct offset. One
compatible anchor is sufficient. If compatible anchors disagree, bounds still
apply but there is no ideal position.

`maximum_destination_page_position_offset_from_expected` is the greatest
allowed absolute difference between a candidate's physical position and this
ideal position. It is applied to multiple exact-number pages and to non-exact
title candidates. A unique exact-number page is checked against anchor bounds
but not rejected by ideal-position tolerance.

###### Candidate generation

Candidate eligibility is determined before optimization:

| TOC-entry evidence | Generated candidates |
|---|---|
| Parsed number with one or more exact physical-number pages | Only bounded exact-number pages participate. Off-number title and anchor-position candidates are prohibited. Every qualifying title on an eligible exact page creates a titled candidate. A titleless candidate is also created when exactly one eligible exact page remains or an ideal position is available. Multiple exact pages without an ideal position therefore require title support. |
| Parsed number without any exact physical-number page | Every qualifying unused destination title inside anchor bounds and ideal-position tolerance creates a candidate. When an ideal position names an available non-TOC page, that page also creates a titleless anchor-position candidate. |
| Missing or unparsed number | Every qualifying unused destination title inside anchor bounds creates a candidate. A detected physical number in the same numeral system may not precede the preceding anchor value or exceed the following anchor value. No anchor-position candidate can be derived. |

A qualifying title reaches `minimum_title_substring_similarity`. A destination
title already claimed by a fixed anchor is unavailable. Exact-number evidence
has hard precedence: when at least one physical page carries the exact parsed
number, the engine generates candidates exclusively from those exact-number
pages.

Here, one eligible exact page means one page remains after anchor-bound and,
when applicable, ideal-position-tolerance filtering. It need not have been the
only raw physical-page-number detection with that value.

For an exact-number page, titled and titleless candidates may coexist. This
allows the global solver to keep the exact page resolution while assigning a
scarce destination-title detection to another entry when that produces the
better document-wide solution.

###### Hard assignment constraints

The CP-SAT model creates one Boolean variable per candidate and enforces:

1. at most one candidate is selected for each non-anchor TOC entry;
2. each destination-title detection is selected at most once;
3. fixed anchors remain assigned and their destination titles remain claimed;
4. when TOC monotonic-order constraints are active, selected physical page
   positions are nondecreasing in flattened TOC order;
5. under the same mode, destination titles selected on one physical page must
   advance in top-to-bottom, left-to-right reading order.

Titleless candidates do not impose same-page title order. Entries may share a
page in either mode.

###### Global tie-breaking

The following table is the complete semantic objective order. Each objective
is optimized separately, fixed to its proven optimum, and followed by the next
rank. A lower rank is considered only when every higher-ranked value ties.

| Rank | Global CP-SAT assignment |
|---:|---|
| 1 | Greatest number of entries resolved through exact physical-page-number evidence |
| 2 | Greatest total number of resolved entries |
| 3 | Greatest number of exact-number assignments supported by an anchor-derived ideal position |
| 4 | Smallest total absolute ideal-position delta for those exact-number assignments |
| 5 | Greatest number of attached destination-title detections |
| 6 | Greatest number of non-exact title assignments supported by an anchor-derived ideal position |
| 7 | Smallest total absolute ideal-position delta for those non-exact title assignments |
| 8 | Greatest total destination-title bbox height |
| 9 | Greatest total title similarity |
| 10 | Greatest total TOC-title and destination-title confidence |
| 11 | Greatest total destination-title bbox width |

Rank 1 gives exact-number resolutions precedence over the total resolved-entry
count. Ranks 3–4 place ideal-position evidence before optional title attachment
inside an exact-number page set. Ranks 5–7 rank qualifying title evidence and
ideal-position distance for non-exact resolution.

CP-SAT accepts integer objectives. Similarity, confidence, and bbox dimensions
are finite floats in the core models, so the engine multiplies them by
`1,000,000` and rounds before optimization. Physical page positions, counts,
and position deltas remain integers. Objectives are optimized separately, so
geometry values are never combined with confidence or similarity through
arbitrary cross-unit weights.

###### Canonical final solution

The engine returns one deterministic optimal solution. When ranks 1–11 permit
multiple optimal assignments, entries are considered in flattened TOC order.
For each entry, the solver fixes the first still-optimal choice in this order:

1. resolved before unresolved;
2. earliest physical page position;
3. a titled candidate before a titleless candidate on the same page;
4. earliest destination title by bbox `y`, then bbox `x`, then original
   destination index;
5. lowest stable candidate ID.

Fixing each entry before considering the next makes the result independent of
CP-SAT search traversal. Solver execution also uses one worker and a fixed
random seed.

###### Optional anchors and monotonic order

`use_anchors` and `toc_monotonic_order_constraints` control independent parts
of alignment:

| `use_anchors` | Effective monotonic order | Behaviour |
|---|---|---|
| `true` | active | Select a monotonic anchor chain, fix it, derive bounds and compatible ideal positions, and require a monotonic global assignment. |
| `true` | inactive | Retain independently valid anchors, but do not infer surrounding bounds, ideal positions, physical-number consistency, destination-page order, or same-page title order from flattened TOC order. |
| `false` | active | Skip anchor generation. Resolve all entries in the CP-SAT model from exact numbers and titles while requiring a monotonic assignment. |
| `false` | inactive | Skip anchors and resolve all entries from exact numbers and titles without TOC-order assumptions. |

With anchors disabled, all entries participate as ordinary candidates in the
unified solver and exact physical-number matching remains available. Anchor
bounds, ideal positions, and anchor-position candidates are unavailable.

When monotonic order is inactive, page assignments may cross and same-page
title assignments may reverse flattened TOC order. Candidate generation,
uniqueness constraints, objectives, and canonical final selection are the same
in both modes. Explicit range ends require an end at or after their resolved
start; a following TOC anchor does not limit the search in this mode.

###### Solver completion

`solver_time_limit_seconds` applies to the complete sequence of optimization
and canonicalization solves. `null` imposes no limit. Every rank must return
CP-SAT status `OPTIMAL`. Expiration of a configured time limit before all
optima are proven raises an error.

##### Explicit range ends

An explicit end is attempted only for a successfully parsed range whose start
page was resolved. The expected end position uses the start resolution's
offset. The search cannot go before the start or after the next selected
anchor.

1. If one or more bounded pages have the exact physical end number in the same
   numeral system, they form the candidate pool.
2. Otherwise, every non-TOC destination page inside the same bounds forms the
   positional-fallback candidate pool. Its winner is accepted only when its
   distance from the expected end position is within
   `maximum_destination_page_position_offset_from_expected`.
3. If the selected pool is empty or the fallback winner exceeds that maximum
   distance, `page_end_key` is left for
   [chapter end inference](#chapter-end-inference) to fill.

When there is no following anchor, only the resolved start position provides
a bound. The following table is the complete tie-breaking order within the
selected candidate pool. A lower rank is considered only when every
higher-ranked value ties:

| Rank | Range-end candidate |
|---:|---|
| 1 | Smallest absolute difference between candidate physical page position and expected end position |
| 2 | Earliest physical page position (`TocPageInput.position`) |

This ranking applies identically to the exact-number and positional-fallback
candidate pools. It does not depend on physical-page-number evidence input
order.

##### Chapter end inference

An entry that reached this point with a resolved start but no `page_end_key`
is given an inferred end. This is alignment's last decision, deliberately: it
runs on the complete entry set, *before* the
[pipeline wrapper](#pipeline-wrapper-orchestration) prunes titleless entries,
so a number-only TOC entry still terminates the chapter preceding it even
though the entry itself is discarded moments later.

Inference is attempted only when `infer_chapter_ends` is `true` **and** the
monotonicity gate passes:

| `minimum_toc_monotonicity_score_for_end_inference` | Behaviour |
|---|---|
| a number in `[0, 1]` | Infer only when the calculated score is present and at least this value. A missing or lower score leaves every implicit end unresolved. |
| `null` | Always infer, including when the score is `None`. |

The gate depends on the calculated TOC evidence alone, not on whether
`toc_monotonic_order_constraints` enforced monotonic order.

When the gate passes, each entry lacking an end and having a resolved start is
filled by walking the pre-order entry sequence:

1. find the next entry later in pre-order whose depth is less than or equal to
   the entry's depth and whose start is resolved;
2. set the end to `max(entry start, that entry's start - 1)`;
3. if no such entry exists, set the end to the last page of the document.

Positions are indices into the complete ordered page sequence, selected TOC
pages included, so every position between two starts maps back to a page.

Children never terminate their parent because they have greater depth. Several
entries starting on the same page each receive an end no earlier than their
start. An explicit range end is never overwritten, and an entry without a
resolved start keeps both ends unset.

##### Reconstructing the result tree

The original reference hierarchy is reconstructed after flat alignment.
Every input entry is retained, including unresolved and titleless entries,
because the alignment engine preserves the input TOC and only adds destination
fields when it resolves them. When a destination title was assigned, it is
exposed as `title`.

After [stage 3](#stage-3-contract-toc-alignment) returns, the
[pipeline wrapper](#pipeline-wrapper-orchestration) performs the final
pruning. A
chapter entry with both `title_toc_page=None` and `title=None` is
removed there, and its retained children are spliced into its parent level.

The alignment engine does not copy `title` into `title_toc_page`: TOC
title and destination-page title remain separate optional evidence fields.

## TOC page-number parsers

TOC page-number parsers interpret the destination-page reference printed in a
TOC entry. They do not detect entries, associate layout elements, construct a
hierarchy, or align an entry with a physical document page. A parser is a
reusable core supporting mechanism rather than an independently loaded stage.

The available parser is:

| Parser | Responsibility |
|---|---|
| `ArabicRomanTocPageNumberParser` | Parse a single Arabic or Roman TOC page number, a range, or a comma-separated list. |

### Arabic and Roman TOC page-number parser

`ArabicRomanTocPageNumberParser` subclasses the general
`TocPageNumberParser`. Its main input and output are:

```python
parse(
    text: str,
) -> tuple[
    TocPageNumberKind,
    tuple[
        tuple[str, int, PageNumberNumeralSystem],
        ...,
    ],
] | None
```

`text` is the complete OCR text associated with a TOC page-number detection.
On success, `parse()` returns the reference kind and its ordered normalized
items. Each item contains the normalized token, integer value, and numeral
system. It returns `None` when the text does not represent one accepted,
unambiguous TOC page reference.

| Input form | Parse result |
|---|---|
| One non-zero Arabic or valid Roman number | `SINGLE` with one normalized item. Surrounding non-numeric decoration is ignored. |
| Two non-descending numbers of the same numeral system separated by `-`, `–`, `—`, or `−` | `RANGE` with the start and end items. |
| Two or more numbers separated by commas | `LIST` with every item. Arabic and Roman items may be mixed. |
| A descending same-system range | `SINGLE` containing only its start item. |
| No number, zero, a leading sign, a mixed-system or chained range, or another ambiguous multiple-number form | `None`. |

Unicode text is normalized before parsing. Arabic digits are normalized to
ASCII and leading zeros are removed. Roman letter case is retained in the
normalized token. Examples of the semantic output are:

| Input | Kind | Normalized items |
|---|---|---|
| `str. 004` | `SINGLE` | `(("4", 4, ARABIC),)` |
| `xiv–xvi` | `RANGE` | `(("xiv", 14, ROMAN), ("xvi", 16, ROMAN))` |
| `23, 27, 31` | `LIST` | `(("23", 23, ARABIC), ("27", 27, ARABIC), ("31", 31, ARABIC))` |
| `45-` | `SINGLE` | `(("45", 45, ARABIC),)` |
| `24-23` | `SINGLE` | `(("24", 24, ARABIC),)` |

Forms such as `-45`, `XIV-15`, `1-2-3`, `3. 45`, `12/45`, and `12 45`
return `None`.

#### Evidence creation helper

`TocPageNumberParser.create()` combines parsing with existing detection
provenance:

```python
create(
    evidence: DetectionEvidence,
) -> TocPageNumberEvidence
```

The helper copies `text`, `confidence`, `bbox`, and `page_key` from `evidence`.
On successful parsing it also fills `kind` and `normalized_items` with the
result of `parse()`. It always returns `TocPageNumberEvidence`; when
parsing fails, `kind` is `None` and `normalized_items` is empty.

`normalized_text(case=None)` renders the normalized items, joining ranges
with `-` and lists with `,`. `normalized_start()` returns the first normalized
token, and `normalized_end()` returns the second normalized token only for a
valid range. Roman case is preserved by default and may be changed with
`case="lowercase"` or `case="uppercase"`. When parsing failed,
`output_text()` falls back to the original OCR evidence.

## Available bind implementation

The registered bind engines are:

| Config `name` | Implementation |
|---|---|
| `toc_bind_engine_base` | Bind `TocResult` as chapter records. |
| [`toc_bind_engine_article`](#engine-article-toc_bind_engine_article) | Bind `TocResult` as article records under periodical issues. |

### Engine: Base (`toc_bind_engine_base`)

The Base bind engine deep-copies the supplied `MetakatIO`, processes each
eligible document group with its configured core engine, and returns the
modified copy.

#### Configuration

```json
{
  "name": "toc_bind_engine_base"
}
```

The binder has no settings of its own. It performs no matching, resolution, or
inference; every such decision belongs to the core engine it invokes.

#### Per-document processing

The binder deep-copies the input and invokes the core independently for each
lowest document group. Eligible containers are:

- every issue;
- every volume that is not an ancestor of an issue.

Only pages whose direct `parent_id` identifies an eligible container are added
to that container's group. Groups and pages are processed by `batch_index`.

The binder never attaches pages to issues or volumes; that is the
[biblio stage's](../biblio/README.md#pages-without-a-detected-unit) job alone,
which is also why a pipeline with a chapter engine must include a biblio
engine - the preflight rejects one that does not. A page with `parent_id=None`
can therefore only come from an input `MetakatIO`; such pages are skipped with a
warning. A page with any other invalid or ineligible parent is ignored because
such a relation violates the MetaKat hierarchy.

When at least one page in a group already has `MetakatPage.pageNumber`, the
binder converts each available MetaKat `Value` into parsed
`PhysicalPageNumberEvidence` and passes the resulting sparse sequence to the
core. Pages without an existing number are omitted. If none exist, it passes
`page_numbers=None`, allowing the source precedence documented in
[Pipeline wrapper orchestration](#pipeline-wrapper-orchestration) to select
[stage 1's](#stage-1-contract-toc-page-analysis)
`destination_page_numbers`.

Physical numbers detected internally by the chapter pipeline are not returned
in `TocResult` and are therefore not written to
`MetakatPage.pageNumber`; that output is owned by the separate page-number
engine.

The binder also passes available `MetakatPage.imageDim` and
`MetakatPage.altoDim` values as ordered `PageDimensions` sequences. Missing
values remain `None` at their page position.

#### Field mapping

For every `TocEntryResult`, the binder creates one `MetakatChapter`:

| MetaKat field | Source and decision |
|---|---|
| `id` | New chapter UUID; it is not a detection UUID. |
| `parent_id` | Parent chapter UUID, or the enclosing issue/volume UUID for a root. |
| `pageIndexStart` | One entry `(pageIndex of page_start_key, entry UUID)`; `None` when unresolved or unavailable. |
| `pageIndexEnd` | One entry `(pageIndex of page_end_key, entry UUID)`; `None` when unresolved or unavailable. |
| `title` | `TocEntryResult.title`: title evidence from the destination page. It is not copied into `titleTocPage`. |
| `pageIndexTocPage` | `pageIndex` of `toc_page_key`; may be `None`. |
| `entryKindTocPage` | `kind_toc_page`: whether the TOC entry is a `heading` or an `item` (`TocEntryKind`), a classified value. MetaKat-only. |
| `titleTocPage` | `title_toc_page`: title evidence detected on the TOC page. |
| `subTitleTocPage` | `subtitle_toc_page`: a subtitle completing the entry's title on the TOC page. |
| `partNumberTocPage` | `part_number_toc_page`: part-number evidence detected on the TOC page. |
| `authorTocPage`, `translatorTocPage`, … | `agents_toc_page`: each name in the TOC field of its role (`<role>TocPage`), an `AgentValue` with the agent's `type`; written to MODS as `<name>` unless the chapter's own page has a name in that role. |
| `termsOfAddressTocPage`, `nameDateTocPage`, `nameDescriptionTocPage`, `affiliationTocPage` | The terms of address, life dates, descriptions and affiliations of those agents, each in an `agent` group with its name. |
| `pageReferenceTocPage` | `page_reference_toc_page`, else the text of `page_number_toc_page`: the reference as printed, unparsed. MetaKat-only: the DMF's `<extent>` has only a start and an end. |
| `pageNumberStartTocPage` | `page_runs_toc_page` when the engine split the reference - the first page of each run as printed - otherwise `page_number_toc_page` split by its parsed kind: a single page gives one start, a range its first page, a list one start per listed page, and a reference that failed to parse its original text. It is not the physical page number. |
| `pageNumberEndTocPage` | The last page of each range run, or of a range reference; otherwise `None`. |
| `abstractTocPage` | `description_toc_page`: the synopsis printed with the TOC entry, written to MODS as `<abstract>`; it is in no group. |
| `groups` | See below. |

Every field is named as in the core result: an unsuffixed field was read on
the destination page, a `TocPage` one in the TOC entry. All values split from
one printed reference share its bounding box but each has its own id.

The binder groups only what it knows belongs together, and creates a group
only when it would have at least two members:

- `titleInfo`: every title reading of the chapter - `title`, `titleTocPage`,
  `subTitleTocPage`, `partNumberTocPage`. They all describe this one chapter.
- `pageRange`: the resolved `pageIndexStart` and `pageIndexEnd` entries, which
  are the chapter's one resolved run, together with the TOC start (and end)
  when the reference is a single page or a range - the number the core aligned
  that run to. Of a reference of several pages and ranges, which one the run
  belongs to is not known here: its pages stay ungrouped, and each range is a
  `pageRange` of its own, its start with its end, so MODS writes it as one
  `<part>`.
- `agent`: a TOC agent's name with its terms of address, life dates, descriptions and affiliations - one `<name>`.

Page keys are translated through the image-stem mapping for the processed
document. An unknown TOC or evidence page key is an error. Unknown start/end
keys and pages without `pageIndex` are logged. A missing start index remains
unset, and so does a missing end index; the binder resolves no end of its own.
A valid end can remain present even when the start is missing.

Each non-null evidence field becomes a one-element list holding a MetaKat
`Value` - `text`, `confidence`, `lang` (not set) and `id`, a detection UUID.
The binder creates a new detection UUID, writes its `(x, y, width, height)` to
`detection_to_bbox`, writes the source MetaKat page UUID to
`detection_to_page_mapping`, and, when the evidence's `alto` holds any ID,
writes its ALTO block, line and word IDs to `detection_to_alto`. The same
chapter can therefore retain separate TOC-title, destination-title,
part-number, and page-number geometries. Values split from one printed page
reference share its geometry and ALTO IDs.

A chapter without a resolved start remains in `MetakatIO` with both start and
end unset. Deciding where a chapter ends belongs to the core engine, which sees
the complete entry set; the registered core resolves ends under
[Chapter end inference](#chapter-end-inference).

For each processed document group, the new chapter elements are inserted
immediately after their enclosing issue or leaf volume in
`MetakatIO.elements`. Each returned chapter tree remains a
contiguous pre-order block: a parent chapter is followed by its descendants
before the next root chapter. Other pre-existing elements retain their
relative order.

### Engine: Article (`toc_bind_engine_article`)

The article binder runs the same chapter core for issue groups and writes
`MetakatArticle` records to MetaKat JSON and MODS. It binds the scanned page
range, opening-page metadata, and the TOC reading with their own provenance.

## Article processing

Both v1.9.0 article configurations extend periodical processing with
`toc_core_engine_pipeline`, `toc_page_analysis_engine_vlm_article_opening`, and
`toc_alignment_engine_fuzzy`. The `article` configuration reads the TOC
with `toc_extraction_engine_yolo_alto`. The `article.luna` configuration
selects `toc_extraction_engine_vlm_prompts` with the `article` profile and a
remote Luna endpoint. Both use the same local checkpoint for opening pages.

### Build and run in development

Use the unpacked periodical and chapter v1.9.0 engine packages and the merged 16-bit export of checkpoint 600 from [BUT-FIT/metakat-article-title-page-qwen](https://huggingface.co/BUT-FIT/metakat-article-title-page-qwen/tree/758846e80fe19cce30c10dfcc4efe515ff03cef9). The builder copies the weights once and writes both CLI configurations and both DocAPI definitions into the output directory.

```bash
python -m metakat.tools.package_article_engine \
  --periodical /path/to/periodical.v1.9.0 \
  --chapter /path/to/chapter.v1.9.0 \
  --checkpoint /path/to/metakat-article-title-page-qwen \
  --output /path/to/article.v1.9.0 --zip

VLLM_EXECUTABLE=/path/to/vllm python -m metakat.process_batch \
  --batch-dir /path/to/issue \
  --engine-config /path/to/article.v1.9.0/engine_config.json \
  --engine-name article --engine-version v1.9.0 \
  --output-metakat-json /path/to/result.json \
  --output-mods-dir /path/to/mods
```

For DocAPI, use the same ZIP with either generated engine definition. The definition selects the TOC reader. Both variants require a worker with vLLM installed. When running locally on input without ALTO, pass the shared OCR engine with `--ocr-engine-config`.

For Luna, use `engine_config.luna.json`, engine name `article.luna`, and the worker's `OPENROUTER_API_KEY`. It submits one attempt per TOC. A refusal, token limit, or deterministic request error blocks further paid requests for that model and run. Two other failures also block the run. The state survives retry and is shared by workers using the same guard directory. DocAPI workers can point `METAKAT_OPENROUTER_GUARDS_DIR` at shared storage. By default they use `.openrouter-guards` below the jobs directory. Local CLI runs keep the state in the batch directory. A blocked run requires a diagnosis before its guard is reset.

The local vLLM requirements and settings are described in [the VLM client documentation](../common/vlm/README.md).

## Observability and revision

The available implementations log high-level stage inputs, timings, selected TOC
blocks, selected anchors, non-anchor bounds and expected offsets, chosen title
matches, unresolved reasons, range-end decisions, the number of inferred
chapter ends or the reason none were inferred, document grouping, and final
binding counts at `INFO` or `WARNING`. Candidate pages, extraction units,
anchor options, individual title candidates, every individually inferred
chapter end, and bound fields are available at `DEBUG`.

Unified alignment logs candidate totals by evidence type, CP-SAT model size,
every optimized and fixed objective value, elapsed solver time, and one final
result for every non-anchor entry. A successful result identifies the selected
number, title, or anchor-position evidence. A failed result distinguishes an
empty candidate pool from an entry omitted by the globally optimal assignment
and reports the applicable candidate-filter counts.

These logs are intended to make the decision rules under
[Available stage implementations](#available-stage-implementations) auditable
before changing thresholds or replacing a stage.
