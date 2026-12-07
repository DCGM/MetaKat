# Article processing (v1.8.0)

The `article` engine runs the periodical page-number, page-type, and bibliographic stages. It then processes the TOC of each issue and writes `article` records to MetaKat JSON and MODS. The issue owns the scans, and article records refer to their resolved scan ranges.

The TOC work uses the existing `chapter` pipeline slot. Its page analysis selects the TOC scans, the extraction stage reads the entries, and the existing fuzzy aligner links them to issue scans using physical numbers and opening-page title proposals. The article binder keeps TOC readings separate from destination readings and records their page provenance. For an untitled review, alignment uses the first reviewed work title. The export keeps that title in the reviewed-work metadata.

- `article` reads the TOC with the chapter YOLO/ALTO extractor. On journal layouts it can split a byline into a separate entry or read parallel-language listings separately.
- `article.luna` reads the entire selected TOC block in one request using `openai/gpt-6-luna` at medium reasoning effort through OpenRouter. Its journal prompt covers bylines, sections, reviews, and parallel titles.
- Both use the merged Qwen3.5-0.8B line24 + OCR checkpoint 550 for opening-page proposals. MetaKat's local vLLM launcher serves it while the destination stage runs. Each candidate scan uses the training-style ALTO text followed by a line24 image. The model generates the native JSON response, including an empty item list when it proposes no opening. The checkpoint evaluation's separately calibrated binary gate is not used by this engine.

## Build and run in development

Use the unpacked periodical and chapter v1.8.0 engine packages and the merged 16-bit export of checkpoint 550. The builder copies the weights once and writes both CLI configurations and both DocAPI definitions into the output directory.

```bash
python -m metakat.article.package \
  --periodical /path/to/periodical.v1.8.0 \
  --chapter /path/to/chapter.v1.8.0 \
  --checkpoint /path/to/checkpoint-550.merged_16bit \
  --output /path/to/article.v1.8.0

VLLM_EXECUTABLE=/path/to/vllm python -m metakat.process_batch \
  --batch-dir /path/to/issue \
  --engine-config /path/to/article.v1.8.0/engine_config.json \
  --engine-name article --engine-version v1.8.0 \
  --output-metakat-json /path/to/result.json \
  --output-mods-dir /path/to/mods
```

For Luna, use `engine_config.luna.json`, engine name `article.luna`, and the worker's `OPENROUTER_API_KEY`. It submits one attempt per TOC. A refusal, token limit, or deterministic request error blocks further paid requests for that model and run. Two other failures also block the run. The state survives retry and is shared by workers using the same guard directory. DocAPI workers can point `METAKAT_OPENROUTER_GUARDS_DIR` at shared storage. By default they use `.openrouter-guards` below the jobs directory. Local CLI runs keep the state in the batch directory. A blocked run requires a diagnosis before its guard is reset.

The local vLLM requirements and settings are described in [the VLM client documentation](../common/vlm/README.md).
