# Context classification in engine v1.8.0

Tracked in [MetaKat #20](https://github.com/DCGM/MetaKat/issues/20).

The replacement model is r25 W512 without auxiliary start/end heads, selected
at update 18,750. It retains all three main outputs: page type, side and
adjacent-page document boundary. It accepts page numbers and complete document
start/end metadata when available. It uses the same fine-tuned DINO and mmBERT
weights already bundled in v1.7, with the newer OCR-line text preprocessing and
180-dimensional statistics view.

## Selection

The full native development evaluation covers 193 streams / 431,396 pages,
including 3,758 human page-type labels. With deployment W512 / overlap 64,
scan endpoints supplied and document borders withheld:

| Page numbers | Page-type weighted F1 | Page-type macro F1 | Side weighted F1 | Border F1 |
|---|---:|---:|---:|---:|
| Withheld | 91.62% | 74.46% | 88.90% | 91.52% |
| Supplied | 91.82% | 73.44% | 95.02% | 91.99% |

These are native-feature development scores, not a measured improvement on
production traffic. Development selected this checkpoint. The page-type/side
results are close to the strongest preceding auxiliary-input-capable models;
there is no universal winner across every metric. R25 additionally reserves the
expanded issue and multipart panels from training. On these held-out panels,
border F1 is 81.9% multipart / 90.3% issues without page numbers, and
82.2% / 91.3% with page numbers. Later sampling and loss-weighting experiments
did not establish an improvement.

Source checkpoint SHA256:
`bae9f5a772cbc1c5e45cc8491db626446761b328365815d308e68f118ac2d278`.

The portable export contains tensors and primitive metadata only. Its v5 contract
specifies `ocr_lines`, 4,000 characters, 8,192 tokens, FP16 normalized main
features, the complete statistics group definitions and feature order. It loads
strictly without auxiliary head weights. Existing v4 packages retain their old
147-dimensional view, text behavior and auxiliary heads.

## Package construction

Build after committing and validating the runtime changes:

```bash
python -m metakat.tools.build_context_engines \
  --root /mnt/kolosus/data/metakat_worker/src_engines \
  --checkpoint /path/to/exported/context.pt \
  --source-checkpoint-sha256 bae9f5a772cbc1c5e45cc8491db626446761b328365815d308e68f118ac2d278 \
  --engines monograph periodical chapter \
    monograph.openai.gpt-6-luna.medium periodical.openai.gpt-6-luna.medium \
    chapter.openai.gpt-6-luna.medium
```

The builder creates new v1.8.0 directories, ZIPs, engine descriptors and provenance
receipts. It replaces the context checkpoint and its preprocessing configuration,
keeps other pipeline stages unchanged, checks resource confinement and dependency
availability, and verifies every ZIP member's full SHA256 and CRC. It only reads
the explicitly named source bundles; it does not search the data disk. Existing
destinations cause an immediate failure. It sends no inference requests and does
not register engines with DocAPI or restart workers.

Deploy the updated MetaKat runtime alongside the new ZIPs: old workers cannot
load v5 artifacts. V1.7 ZIPs continue to work with the updated runtime. Actual
ALTO/PAGE XML exports can have different geometry/confidence information, so
identical normalized text alone does not guarantee identical statistics.

## Validation

- The complete MetaKat suite passed: 1,307 tests.
- The training exporter suite passed: 12 tests, including no auxiliary heads,
  strict weights and rejection of unsupported architectures.
- Eight real-checkpoint comparisons matched the training model on fixed
  features: 1, 17, 512 and 1,024 pages, with and without document metadata.
  This includes overlapping windows, a short tail and missing modalities.
- 64 synthetic vectors exercised all 3,324 raw statistics dimensions; their
  180-feature grouped/normalized views matched exactly.
- 389 public pages (16 issues, 160 multipart, 213 unrelated monographs) passed
  OCR-line input, mmBERT vector and final normalized FP16 feature comparisons
  against the training implementation, and produced finite predictions for
  all three tasks. The image comparison uses identical raw encoder outputs;
  DINO preprocessing has separate regression tests.
- The original r16 v4 export still passed eight comparisons against its saved
  reference outputs, including every auxiliary head.
- A full local monograph pipeline processed 160 pages from images and ALTO
  without supplied labels, detected page numbers, validated the output JSON
  and exported 161 MODS records (page and document records).
- A separate direct comparison to the original public `ocr_lines` training
  LMDB covered 24 pages: mean cosine 0.999975, minimum 0.999674. This used CPU
  FP32 against stored BF16/FP16 embeddings after the local GPU became occupied;
  it is a numerical agreement check, not bitwise native-vector parity.

These are local implementation and inference checks. They do not measure VLM
extraction quality or constitute an API/production-worker deployment test.

## Prepared packages

All six successors are in `/mnt/kolosus/data/metakat_worker/src_engines/`:

- `monograph.v1.8.0.zip`
- `periodical.v1.8.0.zip`
- `chapter.v1.8.0.zip`
- `monograph.openai.gpt-6-luna.medium.v1.8.0.zip`
- `periodical.openai.gpt-6-luna.medium.v1.8.0.zip`
- `chapter.openai.gpt-6-luna.medium.v1.8.0.zip`

Each has a matching `.engine.json` descriptor and `.preparation.json` receipt
with the archive checksum, all member checksums and runtime commit. The shared
`context-v1.8.0-release.json` summarizes validation and all six archives.
The VLM stages retain their existing settings; building and checking the
packages sent zero paid requests. Existing v1.7.0 files were not overwritten.
