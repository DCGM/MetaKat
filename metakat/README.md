# MetaKat

MetaKat turns an ordered scan batch into documents with structured metadata
and a table of contents (TOC). A batch can contain several documents; the
pipeline first identifies their boundaries, then describes each document and
its internal parts. It also attempts to identify and describe the higher-level
hierarchy connecting these documents, such as a shared title for a multipart
monograph, or a volume and title for periodical issues.

```mermaid
flowchart TD
    Batch[Ordered scan batch] --> Numbers[Page numbers]
    Numbers --> Types[Page types + document boundaries]
    Types -->|Bottom-level documents: books, periodical issues| Biblio

    subgraph Documents[Process the separated documents]
        Biblio[Biblio: document metadata + hierarchy]

        subgraph TOC[TOC]
            Entries[TOC processing]
            Destinations[Destination pages processing]
            Align[Alignment]
            Entries --> Align
            Destinations --> Align
        end

        Biblio --> Entries
        Biblio --> Destinations
    end

    Align --> Result[Structured documents and their internal parts]
```

- **[Page numbers](page_number/README.md):** Read printed page numbers and
  resolve pagination, retaining the distinction between printed numbers and
  inferred numbers written in brackets.
- **[Page types](page_type/README.md):** Identify each page's role and,
  where supported, its left/right/single placement. Establish the boundaries
  that split the batch into bottom-level documents, such as individual books
  or periodical issues.
- **[Biblio](biblio/README.md):** Read metadata from the title pages of those
  documents and attach their pages to the resulting document elements. It
  also relates documents through higher-level elements, such as a periodical
  volume and title, or the shared title of a multipart work, so this stage
  can consider evidence across document boundaries.
- **[TOC](toc/README.md) (`toc` in configuration):** Work within each
  bottom-level document. Process its TOC entries, read the destination pages,
  and align the two to locate its internal parts. For books, destination
  processing reads chapter titles (`chapter` elements). For periodical issues,
  the [article engine](toc/README.md#article-processing) reads journal TOCs and
  uses a local VLM to propose article and review openings (`article`
  elements).

These stages update a shared `MetakatIO`, preserving page order and recording
document hierarchy and internal parts together. Enabled stages run in the
order above; their engine implementations are configurable. The diagram below
shows how each stage is invoked and its result passed to the next stage.

The pipeline initializes `MetakatIO` from the batch and any supplied
metadata, then passes that object through each enabled pipeline component in
pipeline order. Every pipeline component has a core engine, which produces
component-specific results, and a bind engine, which integrates those results
into `MetakatIO`. The bind engine envelopes the core engine: it may preprocess
the current `MetakatIO` and other inputs, invokes the core with the prepared
source data, and postprocesses the core result into an updated `MetakatIO`.
That updated object becomes the input to the next component.

The engine pipeline is configured independently of the document input and
output. Configuration files and command-line overrides are combined first;
all configured paths are then resolved centrally before any engine is loaded.

```mermaid
flowchart TD
    Base[Pipeline configuration] --> Merge[Merge configuration]
    Override[Optional override] --> Merge
    Set[Optional assignments] --> Merge
    Merge --> Resolve[Resolve configured paths]
    Resolve --> Prepared[Prepared engine configuration]

    Batch[Ordered page batch] --> Initialize[Initialize shared IO]
    Metadata[Optional MetaKat and source metadata] --> Initialize
    Initialize --> Current[Current MetakatIO]

    Prepared --> Pair
    Current --> Pair

    subgraph Component[For each enabled pipeline component]
        Pair[Load core and bind engine pair] --> Preprocess

        subgraph Bind[Bind engine]
            Preprocess[Preprocess MetakatIO and source inputs]
            Core[Core engine]
            Postprocess[Postprocess core result into MetakatIO]

            Preprocess -->|Prepared source data| Core
            Core -->|Component result| Postprocess
        end

        Postprocess --> Updated[Updated MetakatIO]
    end

    Updated --> More{Another enabled component?}
    More -->|Yes| Pair
    More -->|No| Validate[Validate final MetakatIO]
    Validate --> Result[Return or write configured outputs]
```

## Installation

MetaKat requires Python 3.12 or newer, and installs in modes rather than as one
package. The base install carries the schemas, the pipeline configuration
handling and the IO layer, but no engine; each extra adds one capability on top
of it, so an environment installs only the tiers it uses.

| Extra | Adds | Use for |
| --- | --- | --- |
| *(none)* | pydantic, PyYAML, Pillow, natsort | consumers that only read or write `MetakatIO` |
| `vis` | PyMuPDF, numpy, OpenCV | visualization with no engine present: rendering an interactive PDF, sampling and reviewing article title pages (`metakat/toc/download_articles`) |
| `inference` | ultralytics, text-geometry-aligner, numpy, OpenCV, OR-Tools, and the torch runtime | running the pipeline through `process_batch` |
| `vlm` | `inference`, OpenAI-compatible API client, JSON Schema validation, Jinja2 | reading pages with vision-language models |
| `worker` | `inference`, `vis`, `vlm`, and the DocAPI client layer | running `metakat/worker/docapi` |
| `registry` | huggingface_hub, requests | building engine bundles from the [engine registry](../engines/README.md) and uploading them to DocAPI |
| `flash` | flash-attn | optional: unpadded attention for the mmBERT page-text encoder on CUDA, about 1.6x faster; compiles against the installed torch and CUDA |
| `dev` | pytest, pytest-cov, lxml | running the test suite |
| `all` | `worker`, `registry`, `dev` | a full development machine |

Engine implementations are imported only when a pipeline selects them, so a
tier left uninstalled costs nothing at run time. A component whose dependencies
are absent is reported before any page is read, naming the missing module and
the extra that provides it.

`inference` is one tier for the whole pipeline rather than one per engine. What
it carries beyond the detector — array handling, image decoding, OCR geometry
alignment, constraint solving — are general-purpose building blocks that any
engine may reach for, so selecting a pipeline does not mean tracking which
engine needs which library. VLM engines additionally need `vlm` for the API
client and reply validation; `worker` includes it.

The torch runtime — torch, torchvision and transformers — comes with
`inference`. `pyproject.toml` groups it separately as an implementation detail;
that grouping is not meant to be installed on its own.

`vis` is the base install plus what visualization needs and no model runtime:
PyMuPDF for the PDF exporter, which reaches only the schemas and the document
grouping helper, so a processed batch can be rendered where no engine is
installed, and numpy and OpenCV for the window that reviews sampled article
title pages. Its numpy and OpenCV are the versions `inference` pins.

The `worker` extra is the complete set needed to process a job: every engine a
job may select, plus the PDF exporter the worker writes when
`STORE_METAKAT_PDF` is set. `doc-api` is requested through its own `worker`
extra, which keeps the API service's database and ASGI stack out of the
installation.

Each command below installs into an active virtual environment on Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Two of the declared dependencies are git submodules rather than published
packages: `text-geometry-aligner`, which `inference` needs, and `doc-api`,
which `worker` needs. A tier naming either one has to find it in the checkout
rather than on an index, so `inference`, `worker` and `all` need this first:

```bash
git submodule update --init --recursive

pip install -e libs/text-geometry-aligner \
            -e libs/DocAPI
```

The base install and `vis` name neither submodule and work from a plain
checkout. With any prerequisite in place, install the tier itself:

```bash
pip install -e "."             # read or write MetakatIO, nothing else
pip install -e ".[vis]"        # interactive PDF, article title page review; no engine
pip install -e ".[inference]"  # the pipeline through process_batch
pip install -e ".[vlm]"        # the pipeline plus the engines reading pages with a VLM
pip install -e ".[worker]"     # the DocAPI worker in metakat/worker/docapi
pip install -e ".[registry]"   # building and uploading engine bundles
pip install -e ".[dev]"        # the test suite
pip install -e ".[all]"        # a full development machine
```

### Developing MetaKat

`pyproject.toml` declares the minimum versions MetaKat supports, and an
upper bound only where a newer release is known to break it (transformers
`<5.1`); a fresh install may resolve newer releases. The exact tested set is
the worker image's `requirements.lock`
([docker README](worker/docapi/docker/README.md)); upgrading it is a
deliberate, wholesale change.

Working on MetaKat itself means the full tier and an editable install of the
package under development:

```bash
pip install -e ".[all]"
```

An editable install places a pointer to the checkout rather than a copy, so
edits take effect without reinstalling, and no `PYTHONPATH` is needed. The two
submodules above are installed the same way for the same reason.

## Tests

Tests live beside the code they exercise, in a `tests` directory within each
package, so a path selects a subset and no separate mapping has to be
remembered. `testpaths` is configured, so an invocation without arguments runs
everything:

```bash
pytest                                                  # the whole suite
pytest metakat/toc                                      # one component
pytest metakat/toc/engines/core/toc_alignment           # one pipeline stage
pytest metakat/page_number/engines/core                 # parsers, resolver, loaders
pytest metakat/worker/docapi/tests                      # the DocAPI worker
```

Single files, single tests and keyword selection work as usual, the last being
the simplest way to reach the cases of a parametrized test:

```bash
pytest metakat/toc/engines/core/toc_alignment/tests/test_engine_fuzzy.py
pytest metakat/tests/test_engine_config.py::test_deep_merge_replaces_only_leaves_and_lists
pytest -k "anchor"
```

Which tests can run depends on the installed tier, and the directory layout is
what separates them. Most of the suite needs only the base install and `dev`;
the tests that exercise a model runtime, the PDF exporter or the DocAPI worker
fail to collect without the corresponding extra. `metakat[all]` runs all of
them.

The tests directories carry no `__init__.py`, which keeps them out of an
installed distribution. Because several test modules share a file name across
different packages, pytest is configured with `--import-mode=importlib`, which
imports each file under a name derived from its path.

## Pipeline components

Components run in the order shown below. The hierarchy mirrors their pipeline
configuration: each top-level component selects one `core` and one `bind`
implementation. An omitted component is skipped. Links lead to the detailed
documentation for each available implementation.

A component's engines exist only while it runs: they are loaded when it
starts and released when it ends, together with the GPU memory PyTorch keeps
cached for them, so the next component - or a separate process such as a
local vLLM server - finds the GPU free.

1. [`page_number`](page_number/README.md#purpose)
   - [`core`](page_number/README.md#page-number-core-engine-contract)
     - [`page_number_core_engine_yolo`](page_number/README.md#engine-yolo--alto-page_number_core_engine_yolo)
   - [`bind`](page_number/README.md#available-bind-implementation)
     - [`page_number_bind_engine_base`](page_number/README.md#engine-base-page_number_bind_engine_base)
2. [`page_type`](page_type/README.md#purpose)
   - [`core`](page_type/README.md#available-core-implementation)
     - [`page_type_core_engine_vit`](page_type/README.md#engine-vit-page_type_core_engine_vit)
     - [`page_type_core_engine_context`](page_type/README.md#engine-context-classification-page_type_core_engine_context)
   - [`bind`](page_type/README.md#available-bind-implementation)
     - [`page_type_bind_engine_base`](page_type/README.md#engine-base-page_type_bind_engine_base)
3. [`biblio`](biblio/README.md#purpose)
   - [`core`](biblio/README.md#available-core-implementation)
     - [`biblio_core_engine_yolo_monograph`, `biblio_core_engine_yolo_periodical`](biblio/README.md#engine-yolo--alto-biblio_core_engine_yolo_monograph-biblio_core_engine_yolo_periodical)
     - [`biblio_core_engine_vlm_prompts_monograph`, `biblio_core_engine_vlm_prompts_periodical`](biblio/README.md#engine-vision-language-model-biblio_core_engine_vlm_prompts_monograph-biblio_core_engine_vlm_prompts_periodical)
   - [`bind`](biblio/README.md#available-bind-implementation)
     - [`biblio_bind_engine_monograph`, `biblio_bind_engine_periodical`](biblio/README.md#available-bind-implementation)
4. [`toc`](toc/README.md#purpose)
   - [`core`](toc/README.md#toc-core-engine-contract)
     - [`toc_core_engine_pipeline`](toc/README.md#replaceable-three-stage-pipeline-processing)
       - [`extraction`](toc/README.md#stage-1-contract-toc-extraction)
         - [`toc_extraction_engine_yolo_alto`](toc/README.md#engine-yolo--alto-toc_extraction_engine_yolo_alto)
         - [`toc_extraction_engine_vlm_prompts`](toc/README.md#engine-vision-language-model-toc_extraction_engine_vlm_prompts)
         - [`toc_extraction_engine_vlm_windowed`](toc/README.md#engine-windowed-vlm-toc_extraction_engine_vlm_windowed)
       - [`destination`](toc/README.md#stage-2-contract-toc-destination)
         - [`toc_destination_engine_yolo_alto`](toc/README.md#engine-yolo--alto-toc_destination_engine_yolo_alto)
         - [`toc_destination_engine_vlm_article_opening`](toc/README.md#engine-article-opening-vlm-toc_destination_engine_vlm_article_opening)
         - [`toc_destination_engine_vlm_chapter_opening`](toc/README.md#engine-chapter-opening-vlm-toc_destination_engine_vlm_chapter_opening)
       - [`alignment`](toc/README.md#stage-3-contract-toc-alignment)
         - [`toc_alignment_engine_fuzzy`](toc/README.md#engine-fuzzy-alignment-toc_alignment_engine_fuzzy)
   - [`bind`](toc/README.md#available-bind-implementation)
     - [`toc_bind_engine_base`](toc/README.md#engine-base-toc_bind_engine_base)
     - [`toc_bind_engine_article`](toc/README.md#engine-article-toc_bind_engine_article)

## Supplied annotations

Text readings use value objects with `text`, `confidence`, `lang` and `id`.
The classifier fields `pageType`, `side`, `startsDocument`, `language`, `form` and
`articleGenre` use the same object shape with a typed `text` value. Document starts
are booleans, not strings. Classifier values generate an ID when none is supplied;
extracted text values still require one. Older classifier value/confidence arrays
are accepted as input, but JSON output uses objects.

Every value supports an optional `annotated` boolean. Missing flags are omitted
from output; null and false do not protect a value. Only explicit `true` marks an
externally supplied value that the supported binder must preserve, regardless of
confidence. It does not imply human verification. For example:

```json
{
  "pageNumber": {
    "text": "55 [58]", "confidence": 1.0,
    "id": "11111111-1111-4111-8111-111111111111", "annotated": true
  },
  "pageType": {"text": "titlePage", "confidence": 1.0, "annotated": true}
}
```

### Sources

Every value can name who produced it in `source`: the id of an entry in
`MetakatIO.sources`. A source has a `type` (the PREMIS agentType: `software`,
`person`, `organization`, `hardware`), a `role`, a `name`, and optionally a
`version`, the `engine` it ran, and an `identifier` (where in the source the
values come from):

| `role` | Who | Values |
|---|---|---|
| `application` | A MetaKat run, with the engine it ran | Read or classified by it |
| `catalogue` | A catalogue, e.g. ProArc; `identifier` is the record's pid | Imported from the record, `annotated`, no `confidence` |
| `annotator` | A person | Set or corrected by hand |

MetaKat is a source like any other. `process_batch` gives every value its run
created the run's source: `MetakatIO.application` with `MetakatIO.engine`.
`application` is the MetaKat that wrote the file, and its version is the
release of the image that ran, such as `1.0.0`, or `local` for any other run
([version policy](worker/docapi/docker/README.md)).
Values supplied with the batch keep theirs, so a value read in an earlier run
still names that run. A value without a `source` has an unknown producer, as
in a MetaKat JSON written before sources existed. An `annotated` one was still
checked by someone: the MODS provenance records it as annotated (`annotate`)
by an unnamed annotator, never as read by MetaKat, and `process_batch` warns
how many there are. Name the annotator in `sources` and point each value to it
to say who. `confidence` is how sure the source is of the value, and is null
when it gives none.

```json
{
  "sources": {
    "5f0c9a52-…": {"id": "5f0c9a52-…", "type": "software", "role": "catalogue", "name": "ProArc",
                   "identifier": "uuid:96b516ac-4214-4830-9983-506622a9e864"},
    "a1e3b6c0-…": {"id": "a1e3b6c0-…", "type": "software", "role": "application", "name": "MetaKat",
                   "version": "1.0.0", "engine": {"name": "monograph", "version": "v1.9.0"}}
  },
  "elements": [{"type": "volume", "title": [
    {"text": "Problém alkoholové výroby a abstinence", "confidence": null, "id": "…",
     "annotated": true, "source": "5f0c9a52-…"},
    {"text": "PROBLEM ALKOHOLOVÉ VÝROBY A ABSTINENCE.", "confidence": 0.93, "id": "…",
     "source": "a1e3b6c0-…"}
  ]}]
}
```

Pass a supplied MetaKatIO document to the CLI with
`--metakat-json /data/batch/supplied-metakat.json`; the JSON object above illustrates
fields inside a page element, not a complete input document.

Annotation enforcement is currently implemented only for page numbers and page
types. Their binders skip the core when every relevant page value is annotated.
Otherwise the core still sees the whole processable scan, and binding preserves
annotated values while updating other pages. Skipping an all-annotated page-type
batch also skips optional side/document-start inference. Other stages and fields
will receive annotation handling separately.

## Pipeline invocation

`process_batch.py` is configured by one complete YAML or JSON engine pipeline.
Input/output paths remain separate command-line arguments.

```bash
python -m metakat.process_batch \
  --batch-dir /data/batch \
  --engine-config /engines/pipeline.yaml \
  --engine-config-override /jobs/override.json \
  --engine-config-set component:core:option 0.5 \
  --output-metakat-json /data/result/metakat.json
```

`--engine-config` is required. `--engine-config-override` is optional, and
`--engine-config-set PATH VALUE` may be repeated. `--set` remains an alias
for `--engine-config-set`.

For stages that use [shared OCR](common/README.md#shared-ocr-configuration),
pass its configuration file with `--ocr-engine-config /engines/ocr/config.json`.
Use `--ocr-engine-config-override` to merge a YAML or JSON override and
`--ocr-engine-config-set PATH VALUE` for individual assignments, such as
`--ocr-engine-config-set batch_size 4`.

Use `--device` (or the `METAKAT_DEVICE` environment variable) to choose the
execution device for in-process engines (`auto`, `cpu`, `cuda`, or
`cuda:<index>`; see [runtime device selection](common/README.md#runtime-device-selection)).

For both assignment flags, use colons between mapping keys. Values are parsed
as JSON when possible and kept as strings otherwise.

Both configurations resolve relative paths from their own base configuration
directory and apply the same precedence, from lowest to highest.

1. The base configuration
2. The override file
3. Assignments in command-line order

Mappings are merged recursively. A leaf replaces the corresponding leaf,
lists are replaced as complete values, and new keys are allowed. Replacing a
mapping with a non-mapping or the reverse is an error.

## Pipeline configuration

The pipeline configuration is a mapping of pipeline components. Each enabled
component contains both a `core` and `bind` mapping, and each of those mappings
selects an engine through `name`. Omitting a component disables it; providing
only one half is an error.

Engine-specific options belong beside `name` in the relevant mapping. Their
meaning and accepted values are defined by that engine and are documented in
the corresponding package, not in this pipeline-level overview.

Anything the pipeline does not support is an error, raised before any page is
processed: a component other than `page_number`, `page_type`, `biblio` and
`toc`, a key beside `core` and `bind`, an unknown engine, and a setting the
selected engine does not read. Each engine class lists the settings it
accepts in `CONFIG_KEYS`. A misspelt or outdated setting would otherwise be
ignored, and the engine would run with its default.

The engines MetaKat ships are defined in the [engine registry](../engines/README.md),
and their bundles are built from it with the models on Hugging Face.

```yaml
<component>:
  core:
    name: <core-engine-name>
    <core-option>: <value>
  bind:
    name: <bind-engine-name>
    <bind-option>: <value>
```

After all overrides are applied, fields ending in `_path`, `_dir`, `_paths`,
or `_dirs` are resolved centrally. Relative paths use the directory containing
the main pipeline configuration; absolute paths remain absolute. Engines
receive only their nested, prepared mapping and never resolve paths or load a
separate configuration file themselves.

Such a field may also name files in a Hugging Face repository:

```yaml
model_path: hf://BUT-FIT/metakat-page-number-yolo@v1.0.3/last.pt
text_model_dir: hf://BUT-FIT/metakat-page-type@v1.0.4/mmbert
model_dir: hf://BUT-FIT/metakat-chapter-title-page-qwen@v1.0.0    # the whole repository
```

The form is `hf://<owner>/<repo>@<revision>[/<path in the repository>]`.

- **Revision:** required, and a tag or a commit, so the files do not change.
- **Download:** resolving the configuration downloads the files into the Hugging
  Face cache (`HF_HOME`, `HF_HUB_CACHE`) and puts their local path into the
  field. Files already in the cache are not downloaded again, and engines that
  use one model share its copy.
- **A `_dir` field** gets the folder named, with its subfolders, or the whole
  repository.
- **A `_path` field** gets the file named. The folder that holds the file comes
  along, with its subfolders, because a model file often names other files
  beside it, as a PERO OCR configuration names its checkpoint.
- **Mixing:** `hf://` references and local paths can sit in one configuration.
  A configuration whose every path is a reference needs no engine directory.

The Python `process_batch()` boundary similarly accepts only the final
prepared `engine_config`, plus decoded `metakat_data` and `proarc_data`
objects. YAML/JSON loading, merging, assignments, and path resolution belong
outside that function.

Before IO initialization and engine loading, `process_batch()` logs the
complete final pipeline configuration at `INFO`. The logged value is a
separate recursively sanitized view; the configuration passed to engines is
not modified. Values under potential secret keys are replaced with
`<redacted>`. Detection is case-insensitive, recognizes snake case, kebab
case, and camel case, and covers passwords, passphrases, secrets, credentials,
authorization, cookies, connection strings, DSNs, tokens, and API, access,
private, signing, encryption, or SSH keys.

## Interactive PDF metadata

The interactive PDF is a visual, clickable view of what the pipeline found: the
batch images themselves, with the metadata drawn on top of the page it was read
from. It is produced in two interchangeable ways.

During processing, when `output_metakat_pdf` or `--output-metakat-pdf` is given
to `process_batch`, the PDF is written alongside the resulting MetaKat JSON.

Afterwards, `metakat/io/pdf/writer.py` renders an already
processed batch on its own, without running any engine. It takes the same three
input/output arguments, under the same names `process_batch` uses for them, so a
finished batch directory and the MetaKat JSON that batch produced are all that
is needed:

```bash
python -m metakat.io.pdf.writer \
  --batch-dir /data/batch \
  --metakat-json /data/result/metakat.json \
  --output-metakat-pdf /data/result/metakat.pdf
```

`--batch-dir` is the same page batch the pipeline read, and `--metakat-json` is
a MetaKat JSON describing it — typically the `--output-metakat-json` of an
earlier `process_batch` run. All three are required here, because there is
nothing to render without them. Both paths call the same exporter, so rendering
a processed batch produces the PDF that processing would have written.

Rendering needs only the `vis` extra. The exporter reaches the schemas and the
document grouping helper and nothing else, so an install that carries no engine
and no model runtime can still render a batch another machine processed.

### What the render offers

- one PDF page per MetaKat page, in batch order, built from the batch image, so
  every annotation sits over the page region it was detected in;
- a PDF outline of the documents and their internal parts (`chapter` and
  `article`), for navigation;
- a blue frame and a visible `DOCUMENT START` banner on each page whose
  `startsDocument.text` is `true`, plus a `Detected document starts` bookmark
  section for jumping between these pages;
- green frames for title pages and orange frames for TOC pages; when such a page
  also starts a document, its colored frame sits inside the blue document-start
  frame so both signals remain visible in thumbnails;
- clickable rectangles that move between a TOC entry and the chapter or
  article it points to, in both directions, with sticky notes holding the
  complete internal-part metadata (titles, agents, `authorCipher*`,
  `reviewedWork*`, `articleGenre`, page ranges);
- sticky notes carrying the recognized page number, page type, and
  bibliographic values;
- an always-visible page-type name near the top-right corner,
  below the document-start banner, with its detail note immediately to the right;
  missing types show `NONE`;
- an always-visible page number on a white background in the
  bottom-right corner of every page, or `NONE` for a missing/empty number;
  this uses the final page-number value (including brackets for inferred numbers)
  and needs no detection geometry;
- a bounding box drawn over every detection the pipeline recorded.

Document-start markers are ordinary PDF page content, so they remain visible
without opening notes or enabling annotations, including in rendered sidebar
thumbnails. PDF does not provide a portable way to set a separate thumbnail
highlight or background color in Ubuntu's document viewer. The blue frame serves
as the thumbnail marker; the viewer's outline/bookmarks sidebar provides direct
navigation. Missing or false start flags are not marked, and document grouping
alone does not create a detected-start marker. Page dimensions and detection
coordinates stay unchanged.

The PDF is written atomically, through a temporary file in the destination
directory, so an interrupted render leaves no partial output in place.

### Page size

Every page of the interactive PDF is drawn 1200 points high, with its own aspect ratio, whatever the pixel size
or resolution of the scan, so a mixed scan does not jump between huge and tiny pages. The metadata panel to the
right of the page is sized from the page with a font of at least 9 points, so its text stays readable. Use
`--pdf-page-height` (`process_batch`) or `--page-height` (standalone) to choose another height, or 0 for the
size each scan has on its own; Python callers pass `page_height=` (None for the native size).

### Optional image downscaling

For a smaller interactive PDF, add `--pdf-downscale` to `metakat.process_batch`.
The standalone renderer exposes the same feature as `--downscale`:

```bash
python -m metakat.io.pdf.writer \
  --batch-dir /data/batch --metakat-json /data/result/metakat.json \
  --output-metakat-pdf /data/result/compact.pdf --downscale
```

This mode inspects all mapped detection boxes and their text, estimating line
height for multiline readings. Available ALTO/PAGE XML contributes text-line
geometry in original image coordinates; punctuation glyphs are not mistaken for
full text lines. The reduction keeps estimated text at least 16 pixels high and
aims for a 2400-pixel long edge. Small text overrides this soft target, including
retaining full resolution. Pages without usable text evidence use a conservative
3000-pixel long-edge target. Images are never enlarged.

The standalone options `--min-text-pixels` and `--max-image-dimension` tune those
thresholds. Pipeline equivalents are `--pdf-min-text-pixels` and
`--pdf-max-image-dimension`; Python callers can use
`create_interactive_pdf(..., downscale=True, min_text_pixels=16,
max_image_dimension=2400)` or the corresponding `pdf_*` arguments to
`process_batch()`. Defaults leave downscaling disabled.

Only embedded image resolution changes. Physical PDF page dimensions, outlines,
links, vector boxes and notes keep their existing positions; source images and
MetaKatIO geometry are untouched. Reduced images use high-quality JPEG (quality
90), or lossless PNG for bitonal sources after antialiased reduction. Transparency
is flattened onto white. A re-encoding that would be larger than its source is
skipped, and EXIF-oriented images retain their original encoding. Downscale mode
also compresses and deduplicates PDF objects. Readability is a geometry-based
heuristic, not an OCR-quality guarantee; increase the text-height threshold for
small print or difficult scans. A PDF that is already compact may not shrink.

### Outline

The internal-part outline (`chapter` and `article`) uses compact labels in
this order:

```text
part number | TOC title | page number
```

Missing values are omitted. The title is the first one available of the TOC
title, the destination title, the reviewed-work title (TOC, then destination
page; for an untitled review) and the printed designation ("Kapitola 3.").

An entry the TOC classifies as a section heading (`entryKindTocPage` is
`heading`) is labelled `[heading] …`. A heading without a resolved start page
still gets a bookmark: it points to the first resolved page of its
descendants, else to its TOC page, else to the document. Any other entry
without a resolved start page is left out of the outline, and its children
move up a level.

Above the internal parts the outline follows the bibliographic hierarchy, top
level first. Each lowest-level document is nested under the units above it, and
its chapters or articles under it:

```text
periodical | title
  volume | number | year
    issue | number | date | title
      chapters and articles
```

A multipart monograph nests its parts (`part | number | name | title`) under
`multipart | title`. A scan of monographs lists `monograph | title` per
document, and a single document with nothing above it lists only its internal
parts.
Missing values are omitted, so an unnamed unit shows only its kind. The units
above a document are bookmarked at the first page of their first document, and
a document at its representative page.

### Links

The clickable rectangle over a detected TOC entry carries the complete
description of the chapter or article - its TOC-page and opening-page fields,
including agents, ciphers, reviewed works and genre - and opens the resolved
destination page. The entry always has a visible sticky note with that
description, even when no destination page was resolved. When the destination
page has geometry for the part's title, or else its reviewed-work title or part
number, that rectangle carries the same description, links back to the TOC
entry, and has a visible sticky note too.

### Annotations

The PDF also adds visible sticky notes for:

- a detected physical page number, beside its detection geometry;
- every bibliographic detection, beside its detection geometry;
- the complete bibliographic information for each issue or volume, in the
  upper-left corner of the first page classified as `titlePage`;
- each page type, in the upper-right corner of the page.

Every detection with a resolvable page and bounding box is additionally outlined
by a translucent red rectangle, which shows the geometry the values were read
from even where no note is attached.

Geometry-specific annotations are omitted when their detection-to-page or
bounding-box mapping is unavailable. Sticky-note contents are standard PDF
text annotations; their popup presentation depends on the PDF viewer.

## DocAPI worker

`metakat/worker/docapi/metakat_worker.py` runs MetaKat as a long-lived worker
against a DocAPI server. It polls for a job, downloads the engine files the job
names, runs the pipeline over the job's pages, and uploads the result. It then
polls again; it does not exit after a job.

The worker can also run in Docker with a selected NVIDIA GPU, persistent job
and engine storage, and credentials mounted as files. See
[the container setup](worker/docapi/docker/README.md) and the wiki's
[deployment guide](https://github.com/DCGM/MetaKat/wiki/Deploying-the-worker).
Worker image releases use the package version and are independent of engine
package versions.

Running it on the host needs the `worker` installation tier and a worker key issued by the
DocAPI server:

```bash
pip install -e ".[worker]"
```

That tier is the complete set: every engine a job may select, the interactive
PDF exporter, and the DocAPI client layer. A base installation is not enough —
a worker would accept a job and then fail to process it. Should a job select an
engine whose dependencies are missing anyway, the pipeline reports it before
reading any page, naming the missing module and the extra that supplies it.

A job must carry ALTO files alongside its images; the worker fails the job
otherwise. Images whose extension is outside `ALLOWED_IMAGE_EXTENSIONS` are
rejected in the same way.

### Configuration

Every setting is read from an environment variable and can also be given on the
command line, in which case the command line wins. Directories and logging
handlers are set up after the arguments are applied, so an option changes what
is actually created and installed rather than only what is recorded.

The settings are DocAPI's worker settings (`doc_worker.config.Config`, described
in DocAPI's
[`doc_worker/.env_example`](https://github.com/DCGM/DocAPI/blob/main/doc_worker/.env_example))
with MetaKat's own added in `metakat/worker/docapi/config.py`. DocAPI's settings
cover the worker's mail: `MAIL_*`, the `ALIVE_MAIL_*` reports, the
`OUTAGE_*` mail when DocAPI cannot be reached, `WORKER_IDENTITY` and the
`ERROR_*` texts. They are checked at startup: an invalid value, or mail that is
only half set up, stops the worker with an error.

| Variable | Flag | Default | Meaning |
| --- | --- | --- | --- |
| `API_URL` | `--api-url` | `https://metakat.smart.lib.cas.cz` | DocAPI server to poll |
| `WORKER_KEY_FILE` | | none | file holding the key issued by the server (preferred) |
| `WORKER_KEY` | `--api-key` | none | the key itself, instead of `WORKER_KEY_FILE` |
| `BASE_DIR` | `--base-dir` | `./metakat_worker_data` | parent of the directories below |
| `JOBS_DIR` | `--jobs-dir` | `$BASE_DIR/jobs` | per-job working data |
| `ENGINES_DIR` | `--engines-dir` | `$BASE_DIR/engines` | downloaded engine files |
| `LOGGING_DIR` | `--logging-dir` | `$BASE_DIR/logs` | `worker.log`, rotated at UTC midnight |
| `POLLING_INTERVAL` | `--polling-interval` | `5` | seconds between job requests |
| `STORE_METAKAT_PDF` | `--store-metakat-pdf` | `false` | also write the interactive PDF |
| `CLEANUP_JOB_DIR` | `--cleanup-job-dir` | `false` | delete the job directory once uploaded |
| `CLEANUP_OLD_ENGINES` | `--cleanup-old-engines` | `false` | delete superseded engine versions |
| `ALLOWED_IMAGE_EXTENSIONS` | `--allowed-image-extensions` | `.jpg,.jpeg,.png,.tif,.tiff` | comma-separated |
| `METAKAT_DEVICE` | `--device` | `auto` | execution device (`auto`, `cpu`, `cuda`, `cuda:<index>`) |
| `LOGGING_CONSOLE_LEVEL` | `--log-level` | `INFO` | console verbosity |
| `LOGGING_FILE_LEVEL` | `--log-file-level` | `INFO` | `worker.log` verbosity |

One of `WORKER_KEY_FILE` and `WORKER_KEY` is required; the file keeps the key
out of the environment and the command line. The worker keeps a job history
only when `JOB_HISTORY_PATH` is set. The logging settings (`LOGGING_*`) are MetaKat's own and apply to
the process log; each job's `worker.log` is written by DocAPI's wrapper. The three directories are created
at startup if missing.

Each of the three boolean settings has both forms, so the environment sets the
baseline and the command line overrides it in either direction:
`--store-metakat-pdf` and `--no-store-metakat-pdf`, `--cleanup-job-dir` and
`--no-cleanup-job-dir`, `--cleanup-old-engines` and `--no-cleanup-old-engines`.
An option that is not given leaves the environment value alone, which for the
non-boolean settings means a legitimate `0` is honoured rather than mistaken for
an absent argument.

### Vision-language models

Two more groups of settings are read by the VLM engines themselves rather
than by the worker, so they apply to a standalone `process_batch` too:

- **API keys.** An engine names the key it uses with `api_key_env`. A worker
  that has `OPENROUTER_API_KEY` lets jobs use its key without carrying it; the
  worker image reads it from the file `OPENROUTER_API_KEY_FILE` names
  ([docker README](worker/docapi/docker/README.md)).
- **Local models.** `VLLM_EXECUTABLE`, `VLLM_GPU_MEMORY_UTILIZATION`,
  `VLLM_STARTUP_TIMEOUT`, `VLLM_CUDA_VISIBLE_DEVICES`, `VLLM_PORT` and
  `VLLM_GPU_WAIT_TIMEOUT` say how this machine runs vLLM for an engine whose model is local
  ([details](common/vlm/README.md#local-models)).

A job's engine configuration override may choose or replace an API model, but
one that sets up a local model (a `vllm_server` key anywhere) fails the job before
processing: a local model is part of the engine, and its settings start a
process on the worker.

### Running it

A worker is deployed as the released worker image, with
`compose.worker.yml` and the settings of `worker.env.example`
([docker README](worker/docapi/docker/README.md)). Compose mounts the worker
key as a secret file, so it is never in the environment or on a command line.

Outside the image, with MetaKat and its two submodule dependencies installed
into the environment:

```bash
WORKER_KEY_FILE=.docapi_worker_key BASE_DIR=/data/metakat_worker STORE_METAKAT_PDF=true \
  python -m metakat.worker.docapi.metakat_worker
```

### Submitting a job

`submit_job` sends a batch directory to a MetaKat DocAPI server as one job and,
with `--result-dir`, waits for it and unpacks the result there:

```bash
export DOCAPI_URL=https://metakat.smart.lib.cas.cz
python -m metakat.worker.docapi.submit_job BATCH_DIR --engine monograph \
  --api-key-file ~/.config/metakat/docapi_key --result-dir RESULT_DIR
```

The batch holds the page images and their ALTO files, side by side or in
`images/` and `alto/`. A `metakat.json` and a ProArc `packageInfo.json` in it,
and the file `--engine-config-override` names, go with the job as its metadata.
The key comes from `--api-key-file` or `DOCAPI_API_KEY`, never from the command
line. Without `--engine`, the server's default engine runs.

### Results

For each job the worker writes `metakat.json` into the job's result directory,
which is uploaded as `result.zip`. With `STORE_METAKAT_PDF` enabled it also
writes `result.pdf` beside that archive, built as described in
[Interactive PDF metadata](#interactive-pdf-metadata).

Enabling `CLEANUP_JOB_DIR` together with `STORE_METAKAT_PDF` is contradictory:
the PDF is written into the directory that is then deleted after upload. The
worker logs a warning at startup rather than refusing to run.

### Worker metadata envelope

The DocAPI worker treats `job.engine_definition` as the base pipeline mapping.
When `meta_file` is present, it must be a JSON object. Each of these three keys
is optional and either an object or null:

```json
{
  "metakat_json": null,
  "proarc_json": null,
  "engine_config_override": null
}
```

An absent key and an explicitly null one mean the same thing: nothing is passed
to the pipeline for it. Every key that is present and non-null is passed on. A
key outside the three is an error.

A meta file carrying **none** of the three keys is read as a plain ProArc JSON
and used as `proarc_json`, which is how the file was supplied before the
envelope existed. The two shapes are unambiguous: a ProArc JSON identifies
itself with its own required `type` and `objects` keys and never has an
envelope key. The one exception is an empty object, which stays an empty
envelope — a ProArc JSON always carries its required keys, so `{}` cannot be
one. The fallback only chooses the container; what the document then has to be
is covered by [Reading ProArc input](#reading-proarc-input).

The worker merges `engine_config_override` into `job.engine_definition`, then
resolves paths against the downloaded engine directory. Any relative path,
absolute path, or symlink that resolves outside that directory raises
`ValueError`, causing the job to finish in the error state. The worker does
not support command-line-style configuration assignments.

`hf://` references in the engine definition are downloaded into the worker's
Hugging Face cache instead (in the image, `/data/huggingface`).

- **An engine without files:** if DocAPI holds an engine without files, the
  worker has no engine directory, and every path in the definition must be an
  `hf://` reference.
- **Overrides:** an override may not add `hf://` references, just as it may not
  set up a local model, because the engine decides which files the worker
  downloads.

## Reading ProArc input

A ProArc package (`packageInfo.json`) is read into `MetakatIO` before any
engine runs, whether it comes from the worker meta file or from
`--proarc-json`. `init_io` does it in two steps:

1. `metakat/io/mods/inputs/proarc.py` turns the package into MODS records.
   Each record has its element type, hierarchy and parent, worked out from the
   package `type`, each object's `model` and the order of the objects.
2. `metakat/io/mods/reader.py` reads each record into a `MetakatTitle`,
   `MetakatVolume` or `MetakatIssue`. The element's `id` is the object's `pid`,
   and every value is `annotated`.

| `type` | `model` | Element | `hierarchy` |
|---|---|---|---|
| `monograph` | `volume`, no `title` in the package | `MetakatVolume` | `monograph` |
| `monograph` | `title` | `MetakatTitle` | `multipart` |
| `monograph` | `volume`, under a `title` | `MetakatVolume` | `multipart` |
| `periodical` | `title` | `MetakatTitle` | `periodical` |
| `periodical` | `volume` | `MetakatVolume` | `periodical` |
| `periodical` | `unit` (an issue) | `MetakatIssue` | - |

The objects are taken to be in the order of the scan. Each object goes under
the nearest object before it one level up. A level that is supplied is taken
to be complete ([#36](https://github.com/DCGM/MetaKat/issues/36) tracks the
confirmation).

The biblio binders keep these elements: their ids, their parents, and as many
units on a supplied level as were supplied. See
[Supplied structure](biblio/README.md#supplied-structure). The MODS export
writes each field's annotated values and keeps what MetaKat read for that
field in provenance.

Reading is best effort and never stops a batch. A package that cannot be read
is left out, and the batch runs as if none had been supplied:

| Input | Outcome |
|---|---|
| Not an object, `type` not `monograph` or `periodical`, `objects` not a list of objects | Warning; no package |
| Any `pid` carries no valid UUID, or one `pid` is listed twice | Warning; no package |
| Any `model` unknown for the package type, such as ProArc's own names (`periodicalitem`) or `unit` in a monograph | Warning; no package |
| An object's `metadata` is not a string | Warning; no package |
| An object's MODS cannot be parsed | Warning; the element is kept with its identity and no values |
| An element the MetaKat JSON already has, by id | Warning; the MetaKat JSON's is kept |
