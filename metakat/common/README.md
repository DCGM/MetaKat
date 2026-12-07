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

## Line OCR

`metakat.common.engines.ocr.LineOCREngine` reads pre-cropped lines using
exported PERO OCR CTC or Transformer models. Install MetaKat's
`inference` extra and supply the model's `ocr_engine.json` and corresponding
TorchScript checkpoint. The checkpoint path in the JSON is relative to the
JSON file. As in PERO, CPU uses the file with `.cpu` appended to that path,
and CUDA uses the checkpoint named in the JSON.

```python
from metakat.common.engines.ocr import LineOCREngine

ocr = LineOCREngine("models/ocr_engine.json", backend="ctc", device="cpu")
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

Publish the shared OCR ZIP in DocAPI as `ocr`, with `active=true`,
`public=false`, and `default=false`. The worker checks DocAPI at startup and
before running a job. It uses the most recently uploaded archive among active
private versions. It caches the extracted files by engine ID and upload
timestamp, so subsequent jobs pick up a re-upload.

The ZIP root contains a `config.json` such as:

```json
{
  "backend": "transformer",
  "model_config_path": "model/ocr_engine.json",
  "device": "cuda:0",
  "batch_size": 8
}
```

Include the PERO model JSON and its checkpoint at the indicated paths.

MetaKat stages can call
`metakat.common.engines.ocr.load_ocr()` to load a recognizer
using the current pipeline's OCR configuration. Recognizers follow
the stage lifecycle so GPU memory can be released before the next stage.
For standalone runs, pass the OCR configuration file with
`--ocr-engine-config`. Python callers pass a prepared OCR configuration
mapping as `ocr_engine_config` and its directory as `ocr_engine_dir`.
