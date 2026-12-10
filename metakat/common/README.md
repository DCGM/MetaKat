# Common MetaKat components

`metakat.common.models` owns the general internal representations shared by
otherwise independent MetaKat processing packages:

- `BoundingBox` is MetaKat's axis-aligned rectangle model;
- `PageDimensions` represents a validated positive page canvas;
- `DetectionEvidence` associates detected text and confidence with a MetaKat
  bounding box and source page key.

These models are independent from similarly shaped objects in lower-level
libraries. Engines explicitly copy library geometry into MetaKat models when
data crosses that boundary.

## Page geometry

MetaKat gives every box in pixels of the page image (`MetakatBBoxCoordinates`).
A box taken from ALTO words is in ALTO coordinates, which differ from image
pixels when the ALTO was made from a scan of another resolution or uses
physical units. `metakat.common.page_geometry` converts between them:

- `AltoToImage.for_page(image, alto)` takes the page's image and ALTO page
  `PageDimensions` and scales each axis by image size / ALTO size; with either
  size missing it copies boxes unchanged. `box(geometry)` returns a MetaKat
  `BoundingBox` from anything with `x`, `y`, `width` and `height`, rounded to
  six decimals so a conversion there and back is exact;
- `read_image_dimensions(path)` reads an image's size from its header, `None`
  with a warning when it cannot;
- `alto_page_dimensions(alto_page)` gives a parsed ALTO page's `WIDTH` and
  `HEIGHT`, `None` when it has none.

Every engine that gives out a box found in the ALTO converts it with the page's
`AltoToImage`: the biblio VLM engines (prompts, local monograph and periodical),
the TOC extraction VLM engines, the article- and chapter-opening destinations,
the page-number ALTO recovery, and `EngineYOLOALTO`, whose boxes the aligner
scales to the ALTO to find their words. An engine takes the image's size from
what it already has rather than opening the image again: the binder's page
dimensions, the detector's result, or `VLMImage.original_dimensions` of the
image it sent to the model.

## Runtime device selection

`metakat.common.device` centralizes execution-device selection for all
in-process MetaKat engines so engine archives stay portable across CPU-only and
multi-GPU hosts.

| Engine group | Runtime control | Optional per-engine config key |
| --- | --- | --- |
| **Shared OCR** (`LineOCREngine`) | `METAKAT_DEVICE` / `--device` (default `auto`) | `device` (omit in portable archives) |
| **YOLO** (page-number, biblio, TOC) | `METAKAT_DEVICE` / `--device` (default `auto`) | `device` (legacy `yolo_device` also accepted; omit in portable archives) |
| **Page-type** (`context`, `vit`) | `METAKAT_DEVICE` / `--device` (default `auto`) | `device` (omit in portable archives) |
| **Local vLLM** (including fine-tuned VLMs) | `VLLM_CUDA_VISIBLE_DEVICES` (or inherited `CUDA_VISIBLE_DEVICES`) | *(none — configured only via host environment)* |

Supported values for `METAKAT_DEVICE`, `--device`, and optional `device`
overrides are:

- `auto` (default): uses the first visible CUDA GPU (`cuda:0`) when CUDA is
  available to the process, and falls back to `cpu` otherwise.
- `cpu`: forces CPU execution.
- `cuda`: requires at least one visible CUDA GPU and selects `cuda:0`.
- `cuda:<index>`: requires a visible CUDA GPU at zero-based `<index>`
  (indexed within the devices exposed by `CUDA_VISIBLE_DEVICES` or container
  `GPU_ID`).

An explicit `cuda` or `cuda:<index>` request fails with a clear `RuntimeError`
when CUDA is unavailable or `<index>` is out of range for the process.

Precedence for in-process engines (highest to lowest):

1. Explicit per-engine override (Python caller argument, or an optional
   `device` key in an engine config for a tailored per-model setup; legacy
   `yolo_device` is also accepted by YOLO configs). Standard engine archives
   omit `device` so the MetaKat process controls all in-process models
   uniformly.
2. Active `runtime_device_scope(...)`, set by `process_batch --device ...` (or
   `process_batch(..., device=...)`) and `metakat_worker --device ...`.
3. `METAKAT_DEVICE` environment variable.
4. Default `auto`.

Local vLLM engines (including fine-tuned VLM models configured via
`vlm.vllm_server`) run in a separate `vllm serve` subprocess and never specify a
device in their engine configs. Their GPU assignment is controlled exclusively
by `VLLM_CUDA_VISIBLE_DEVICES` (or inherited `CUDA_VISIBLE_DEVICES` when unset;
see [common/vlm/README.md](vlm/README.md#local-models)).

## Line OCR

`metakat.common.engines.ocr.LineOCREngine` reads pre-cropped lines using
exported PERO OCR CTC or Transformer models. Install MetaKat's
`inference` extra and supply the model's `ocr_engine.json` and corresponding
TorchScript checkpoint. The checkpoint path in the JSON is relative to the
JSON file. As in PERO, CPU uses the file with `.cpu` appended to that path,
and CUDA uses the checkpoint named in the JSON.

```python
from metakat.common.engines.ocr import LineOCREngine

ocr = LineOCREngine("models/ocr_engine.json", backend="ctc", device="auto")
texts = ocr.recognize_lines(crops)
```

Each crop is a nonempty uint8 BGR image containing one line. The engine
resizes it to the model's line height, preserving aspect ratio, and returns
one greedy transcription per crop in input order. Crop geometry and text
interpretation belong to the caller. Crops that exceed the model's
`max_line_width` after resizing raise an error. If the JSON omits the limit,
the engine accepts widths up to 3776 pixels. To use a Transformer model,
specify `backend="transformer"` and supply an exported checkpoint.

### Shared OCR configuration

Publish the shared OCR from the [engine registry](../../engines/README.md#the-shared-ocr)
(`python -m metakat.engine_registry build <OCR model name>@<tag> --output-dir DIR --upload ...`)
in DocAPI as `ocr`, with `active=true`, `public=false`, and `default=false`.
The worker checks DocAPI at startup and before running a job.

- **Without files (the registry's default):** the engine's definition is its
  `config.json`. Its `model_config_path` is an `hf://` reference
  ([engine configuration](../README.md)), so the worker downloads the model into
  its Hugging Face cache. Workers can read engine definitions from DocAPI 1.7.0
  on.
- **With a ZIP** (`--bundle-models`, or one made by hand): the worker uses the
  most recently uploaded archive among active private versions. It caches the
  extracted files by engine ID and upload timestamp, so subsequent jobs pick up
  a re-upload.
- **Both active:** an OCR engine with a ZIP is used before one without files.

The ZIP root contains a `config.json` such as:

```json
{
  "backend": "transformer",
  "model_config_path": "model/ocr_engine.json",
  "batch_size": 8
}
```

Include the PERO model JSON and the checkpoint files for the target devices at
the indicated paths (the configured checkpoint name for CUDA, and `<name>.cpu`
for CPU). Shipping both variants allows one archive to run on both CUDA and
CPU-only hosts.

By default, `config.json` omits `device` so the runtime device is chosen by the
MetaKat process (`METAKAT_DEVICE` or `--device`). An optional `device` key
(`auto`, `cpu`, `cuda`, or `cuda:<index>`) may be supplied only for tailored
per-engine overrides (for example via `--ocr-engine-config-set device cpu`). If
the checkpoint variant for the resolved device is missing, loading fails with an
error naming both the selected device and the expected file path.

MetaKat stages can call
`metakat.common.engines.ocr.load_ocr()` to load a recognizer
using the current pipeline's OCR configuration. Recognizers follow
the stage lifecycle so GPU memory can be released before the next stage.
For standalone runs, pass the OCR configuration file with
`--ocr-engine-config`. Python callers pass a prepared OCR configuration
mapping as `ocr_engine_config` and its directory as `ocr_engine_dir`.
