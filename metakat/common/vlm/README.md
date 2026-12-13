# Vision-language model client

`metakat.common.vlm` asks a vision-language model for JSON. It is the shared
part of every engine that reads pages with a model, so such an engine only
brings its prompts, its JSON schema and the mapping of the reply to its
result. The first are the biblio cores
[`biblio_core_engine_vlm_prompts_monograph` and `biblio_core_engine_vlm_prompts_periodical`](../../biblio/README.md#engine-vision-language-model-biblio_core_engine_vlm_prompts_monograph-biblio_core_engine_vlm_prompts_periodical).

It needs the `[vlm]` extra (`pip install -e ".[vlm]"`), which the worker
extra includes.

## Endpoints

The client uses the `openai` SDK against any OpenAI-compatible endpoint:

| Provider | `api_url` |
|---|---|
| OpenAI | `https://api.openai.com/v1` |
| OpenRouter - also Anthropic, Google, Qwen, Mistral, Meta and others | `https://openrouter.ai/api/v1` |
| vLLM or another local server | e.g. `http://localhost:8000/v1` |

## Configuration

`VLMConfig.from_config()` reads the engine's `vlm` mapping; an unknown key is
an error.

| Key | Default | Meaning |
|---|---|---|
| `api_url` | required | The endpoint. |
| `model` | required | The model name as the endpoint knows it, e.g. `qwen/qwen3-vl-8b-instruct`. |
| `api_key` | - | The key itself. |
| `api_key_env` | - | The name of an environment variable holding the key, so it can stay with the worker instead of travelling in the job. One of the two is required. |
| `api` | `completions` | `completions` (Chat Completions, which every compatible endpoint serves) or `responses` (OpenAI's Responses API). |
| `response_format` | `schema` | How the model is asked for JSON, see below. |
| `max_attempts` | `3` | How many times an invalid reply is asked for again. |
| `timeout` | `300` | Seconds per request. |
| `max_tokens`, `temperature`, `reasoning_effort`, `verbosity`, `service_tier` | - | Passed to the endpoint when set. `reasoning_effort` is also sent as OpenRouter's `reasoning.effort`. |
| `zdr` | `false` | OpenRouter only: route the request only to Zero Data Retention endpoints (`provider.zdr`); a model without one fails instead of falling back. |
| `image_detail` | - | OpenAI's image `detail` (`low`, `high`, `auto`). |
| `image_preprocessing` | `{}` | How large images are sent, see below. |
| `pricing` | - | What the endpoint charges per million tokens, for one that does not return the cost, see below. |
| `prompt_cache` | - | `explicit` caches the leading system/developer prompts, `off` caches nothing, unset leaves the endpoint's default; see below. |
| `vllm_server` | - | Local vLLM server configuration (`model_dir`, `served_model_name`, `vllm_args`), mutually exclusive with `api_url`, `model`, `api_key`, and `api_key_env`; see below. |
| `extra_body` | - | Optional object merged into the request's `extra_body` (e.g. vLLM sampling or structured-output parameters). |

Keys are kept out of the logs: the pipeline configuration is logged with
`api_key` and similar keys redacted, and `VLMConfig`'s repr omits the key.

## Asking for JSON

Models differ in how they can be held to JSON, and asking a model for
something it does not support fails the request, so `response_format` is set
per model:

| `response_format` | Request | For |
|---|---|---|
| `schema` | Structured output: the reply is constrained to the schema (`strict`). | Models and providers that support JSON schema output - most current ones. |
| `json` | JSON mode: the reply is constrained to some JSON object. | Models that accept JSON mode but not a schema. |
| `raw` | Nothing; the prompt alone asks for JSON. | Models that accept neither. |

Every reply is checked the same way, whatever the mode: a Markdown code fence
around it is removed, it must parse as JSON, must contain no lone Unicode
surrogates, and must validate against the schema. A reply that fails any of
these - or comes without any content, as some providers report errors - is
asked for again, up to `max_attempts` times, since smaller models do not
return valid JSON every time; then `VLMResponseError` is raised. An error from
the endpoint itself - a wrong key, an unknown model, an unsupported option -
is a configuration error and is raised at once, not retried. Connection
errors, rate limits and server errors are retried by the `openai` SDK itself
before they surface.

## Prompts and images

`load_prompts()` reads prompt templates with their roles (`system`,
`developer`, `user`) and `render_prompts()` fills their `{{ variables }}` with
Jinja; a variable a template uses but is not given is an error.

Every template may also insert the shared prompts in `prompts/` by name:
`{{ ocr_rules }}` is how to read the OCR given with the page images - that
the images decide, how the OCR is laid out and where it errs - so that every
VLM engine treats the OCR alike. It holds nothing about what an engine
extracts or how it writes the values, punctuation included: those rules
differ by task and field and stay in the engines' own prompts, as do an
engine's own remarks on its OCR (the periodical's cut body text, a TOC's
column of page numbers). `prompt_sources()` lists the prompt files with the
shared ones each inserts, for the reports. With Chat
Completions a `developer` prompt is sent as `system`. Images are attached to
the last prompt as data URLs: JPEG, PNG and WebP as they are, anything else
(TIFF, JPEG 2000) re-encoded as JPEG, and any image scaled down as
`image_preprocessing` sets.

## Image size

Every VLM engine sends its images through one resizer
(`image_preprocessing.py`), set by the `image_preprocessing` section of the
`vlm` config. An image is only ever scaled down, keeping its aspect ratio, and
re-encoded as JPEG when it is.

| Key | Default | Meaning |
|---|---|---|
| `max_pixels` | `12000000` | Width x height at most. Always applies: it cannot be `null`, so sending more takes stating a larger number. The default keeps huge archive scans from reaching the model as they are; a broadsheet newspaper page fits at about 190 dpi, which keeps the smallest text of every page in the test batches at 20 px or more. Endpoints reject far larger images anyway (OpenAI: 30000 32 px patches per image, about 30.7M pixels). |
| `max_w`, `max_h` | - | Width and height at most. |
| `text_height` | - | Pixels the smallest text on the page is scaled down to, measured in its ALTO. |
| `min_pixels` | - | How far `text_height` may scale a page down: a guard for text the OCR missed. Never scales up. |

The maxes win over `min_pixels`. The smallest text is the lowest line, each
line measured as the median height of its words (its own box when they have
none). Only lines with at least three letters or digits and, when the ALTO
gives confidences, a mean word confidence of at least 0.5 count: PERO OCR
reads cloth covers, paper texture and blank paper as low-confidence lines,
and specks as one or two characters. A page without such a line is scaled by
the maxes only.

### Line-height resizing for fine-tuned models (`line24`)

The fine-tuned local Qwen3.5 models were trained on images scaled so that
body text is 24 px high, and they expect the same scaling at inference. The
engines that run them — [`toc_extraction_engine_vlm_windowed`](../../toc/README.md#engine-windowed-vlm-toc_extraction_engine_vlm_windowed),
[`toc_destination_engine_vlm_article_opening`](../../toc/README.md#engine-article-opening-vlm-toc_destination_engine_vlm_article_opening),
and [`toc_destination_engine_vlm_chapter_opening`](../../toc/README.md#engine-chapter-opening-vlm-toc_destination_engine_vlm_chapter_opening) —
therefore do not use the `image_preprocessing` resizer above but other helpers in the same module:

- `weighted_median_line_height` and `body_text_height` measure the *body*
  text, not the smallest: the median height of the ALTO text lines, each
  weighted by its character count, over lines with at least three characters.
  Unlike the resizer above, they apply no confidence filter, matching the
  training preprocessing.
- `line_height_target_size` scales the image so that the body text is
  `target_line_px` (24) high. The area floor (`min_pixels=393216`) applies when
  the source has at least that many pixels. The estimated visual-token budget
  (`max_image_tokens=2500`, 32 px per axis) can reduce the size further.
  The local whole-page and TOC engines use downsample-only sizing.
- `resize_to_line_height` applies that size to a PIL image with LANCZOS
  resampling.

A page without measurable body text is scaled by the width and token limits
only.

## Cost and reports

Every call is reported (`report.py`): each attempt, an invalid reply included
since it is paid too, with the endpoint's generation id, the model and
provider that served it, its tokens and its cost. The engines add the pages
they sent, with each image's size before and after `image_preprocessing`,
their name and the prompt and schema files with their sha256, the shared
prompts a prompt inserts included. The bind
engines write the reports to the MetakatIO as `vlm_processing_reports`, one
per call, with the ids of the elements it concerned: the pages sent and the
unit their reading went into (the issue or volume of biblio title pages, the
document of chapter TOC pages). A call is reported once however many elements
it concerned, so the reports sum to what a batch cost. A run without a VLM
has none, and the field is left out.

Tokens are read from the usage fields both OpenAI APIs define (input, cached
input, output, reasoning); an endpoint that leaves one out leaves it unknown.
The cost is, in this order:

- the endpoint's, when it returns one: OpenRouter's `usage.cost`, in US
  dollars (`source: provider`);
- computed from the tokens and `pricing` (`source: config`):

  | Key | Default | Meaning |
  |---|---|---|
  | `input`, `output` | required | Price per million input and output tokens; reasoning tokens are output. |
  | `cached_input` | `input` | Price per million input tokens read from the prompt cache. |
  | `currency` | `USD` | |

- nothing for a model served locally (`source: local`);
- otherwise unknown: no amount, not 0. A sum with an unknown part is unknown
  too, so a total never understates.

### Prompt caching

An engine's system prompt is the same in every request - the rules, the
schema's explanation - and its user prompt holds what differs: the page
data and the images. OpenAI models (GPT-5.6 and later, directly or through
OpenRouter) look a cached prefix up only at boundaries - message ends and
marked blocks - and charge a cache write 1.25 times the input price, a read
0.1 times. By default they also write the last message, page data and
images included, which no later request reads.

`prompt_cache: explicit` marks the end of the leading system/developer
prompts as the only breakpoint (`prompt_cache_breakpoint`, with
`prompt_cache_options.mode: explicit`): the shared part is written once and
read by the requests that follow within its lifetime (at least 30 minutes),
and the rest is billed at the plain input price. A `prompt_cache_key`
derived from the model, the shared prompts and the schema keeps an engine's
requests on one provider endpoint (OpenRouter's sticky routing) and so in one
cache. `off` writes and reads nothing. The reports show the effect:
`cache_write` on the first request, `cached_input` on the next ones.

A request the endpoint rejects fails the job as before; the attempts made
before it are only logged. The prompt paths are written relative to the
metakat package (`origin: metakat`, an engine's own prompt) or to the engine's
directory (`origin: engine`, a configured one).

## Local models

`local_server.serve(LocalModelConfig)` runs a model with vLLM for the duration
of a `with` block and yields its OpenAI-compatible URL, so a local model is
called with the same client as an API one. The model's part - `model_dir`,
`served_model_name`, `vllm_args` - comes with the engine; the machine's part
from the environment:

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_EXECUTABLE` | `vllm` | The `vllm` command, typically from vLLM's own environment (it pins its own torch, so it does not live in MetaKat's). Its directory is put first on `PATH`, as activating that environment would, since vLLM runs tools installed beside it such as `ninja`. |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.85` | The fraction of the GPU's memory vLLM reserves. |
| `VLLM_STARTUP_TIMEOUT` | `900` | Seconds to wait until the server answers `/health`. |
| `VLLM_CUDA_VISIBLE_DEVICES` | - | The GPU(s) to run on; unset leaves `CUDA_VISIBLE_DEVICES` as it is. |
| `VLLM_PORT` | `18100` | The port of 127.0.0.1 vLLM listens on. Two workers on one host network need two ports. |
| `VLLM_GPU_WAIT_TIMEOUT` | `600` | Seconds to wait for the GPU to have room for vLLM's share before starting it; `0` does not wait. |

Before starting vLLM, the server waits until the GPU it runs on (the first
of `CUDA_VISIBLE_DEVICES`) has vLLM's share free, and 0.5 GiB more, read
through NVML; after `VLLM_GPU_WAIT_TIMEOUT` it fails, naming how much was free.
A port that something else listens on fails at once. vLLM sizes its cache
from how much GPU memory became used while it loaded the model, so another
process on a shared GPU that takes or releases memory meanwhile spoils the
start (vLLM's memory-profiling errors, or CUDA out of memory); such a start is
tried again after 15 s and 30 s, up to three times in all. Any other failure
is reported at once.

The server runs as a process group of its own on `VLLM_PORT` of 127.0.0.1;
on leaving the block, normally or by an error, the whole group is terminated
and all its GPU memory returns to the system. A server that exits while
starting raises with the end of its log. `vllm_args` may not set what the
server sets itself: `--host`, `--port`, `--gpu-memory-utilization`,
`--served-model-name`, `--api-key`.

A local model is part of an engine and its settings start a process, so the
worker rejects a job override that sets a `vllm_server` key anywhere
(`local_model_locations`).

## Adding a VLM engine to another stage

1. Put the prompt templates and the JSON schema next to the engine, shaped
   like that stage's core result, and list them in `pyproject.toml`'s
   package data. A system prompt given OCR inserts `{{ ocr_rules }}`.
2. Build a `VLMClient` from the engine's `vlm` config - inside
   `local_server.serve()` for a local model, entered in `process()` so the
   model holds the GPU only while the stage runs - render the prompts per
   page and call `request()`, whose reply carries the report of the call;
   the report names the prompt files, `prompt_refs(prompt_sources(...))`.
3. Map the reply onto the stage's core result; locate values in the ALTO with
   the text aligner as the biblio engine does when the result needs boxes.
   `BiblioCoreEngineVLMPromptsBase` shows the split: everything but the mapping in a
   base class, the mapping of one output schema per subclass.
4. Register the engine with `requires` including `openai`, `jsonschema` and
   `jinja2`, and `extra='vlm'`.
5. Test it with a fake client: `VLMClient(config, client=...)` takes any
   object with `chat.completions.create` (or `responses.create`); the
   `fake_vllm` fixture in the root `conftest.py` stands in for a vLLM server.
