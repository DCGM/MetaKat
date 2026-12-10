# Engine registry

Every MetaKat engine version is defined here, with its models on Hugging Face.
Nothing in a bundle is made by hand: an engine version is its entry here, and
the models it names at their tags.

By default the build names each model file on Hugging Face by an `hf://`
reference, pinned to the commit of the model's tag
([engine configuration](../metakat/README.md)), and DocAPI gets the engine
without files. Workers download the models into their own Hugging Face cache,
and each model is stored once, however many engines use it.

`--bundle-models` builds a bundle with the models in it and uploads its ZIP, as
before. Workers that cannot resolve `hf://` references (MetaKat 1.2.0 and
older) need such an engine.

```
engines/
  models.yaml                      the models: Hugging Face repo, tag, files, sha256
  stages/<stage>/<name>.yaml       one stage's config, shared by the engines using it
  <engine>/<version>.yaml          one engine version: its stages, or the shared OCR's config
  <engine>/<version>.lock.json     what that version resolves to, written once
```

## Models

`models.yaml` names each model `<repo name>@<tag>`, e.g.
`metakat-page-number-yolo@v1.0.3`, and lists every file of the repo that goes
into a bundle with its sha256. A model always names a tag, never `main`. A file
may get a plainer name in the bundle than it has in the repo; `from` names the
file in the repo:

```yaml
metakat-page-number-yolo@v1.0.3:
  repo: BUT-FIT/metakat-page-number-yolo
  revision: v1.0.3
  files:
    LICENSE: 0d96a4ff...
    model.pt:
      from: last.pt
      sha256: 3c482e...
```

In a bundle built with `--bundle-models` the model's files are in
`models/<repo name>/`. A file of the model is used, not copied, by each engine
that needs it, and the bundle holds it once.

Without `--bundle-models` the definition names each file by its name in the
repo, so a `from` rename does not apply. A stage that names a whole folder (a
`_dir` setting) holding a renamed file can only be built with
`--bundle-models`.

## Stages

A stage file holds the `core` and `bind` of one pipeline stage, as
`engine_config.yaml` holds them. It is named after the model it runs, or the
service for a remote model. A file a stage needs is written as a reference,
`model:<repo name>@<tag>/<path in the model>`, or `model:<repo name>@<tag>`
for the model's directory, never as a path:

```yaml
core:
  name: page_type_core_engine_context
  checkpoint_path: model:metakat-page-type@v1.0.4/context.pt
  text_model_dir: model:metakat-page-type@v1.0.4/mmbert
```

`served_model_name` of a local vision-language model is left out: it defaults
to the model's directory name, which is the repo name.

## Engine versions

```yaml
name: chapter.openai.gpt-6-luna.medium
version: v1.9.0
description: |
  ...shown to the user, as DocAPI registers it...
stages:
  page_number: page_number/metakat-page-number-yolo-v1.0.3
  page_type: page_type/metakat-page-type-v1.0.4
  biblio:
    stage: biblio/openai-gpt-6-luna-medium-monograph
    override:            # merged into the stage's config
      core:
        vlm:
          max_attempts: 1
  toc: toc/openai-gpt-6-luna-medium
```

Whether a version is active or the default is the deployment's decision, made
in DocAPI, not here.

## The shared OCR

The OCR the stages read text lines with is not part of a pipeline engine: DocAPI
serves it to the workers as its own private engine, `ocr`, and a worker takes
the most recently uploaded active version
([shared OCR](../metakat/common/README.md#shared-ocr-configuration)). It is
registered here under the name and tag of its model, with `ocr`, the config
the worker reads, in place of `stages`; its descriptor gives DocAPI the name
`ocr` and the version `<model name>@<tag>`:

```yaml
name: pero-ocr-eu-cz-print-newspapers
version: v1.0.0
description: ...
ocr:
  backend: ctc
  model_config_path: model:pero-ocr-eu-cz-print-newspapers@v1.0.0/ocr_engine.json
  batch_size: 8
```

Its definition is the `config.json` the worker reads, instead of
`engine_config.json` and `engine_config.yaml`. Built with the models on
Hugging Face, the OCR is created in DocAPI without files, and the worker reads
its definition from DocAPI (1.7.0 and newer). A pero-ocr model brings its
checkpoint twice, for the GPU and as `<name>.cpu` for the CPU; leave `device`
out, the worker chooses it.

## Locks: a released version never changes

`<version>.lock.json` is what the version resolves to: the definition with
every reference replaced by its path in the bundle, and every model file with
its sha256. The definition with `hf://` references is made from the lock at
build time. It is written once, by `lock`, and the build builds only a version
that still resolves to its lock. A test checks every version against its lock,
so editing a stage file or a model a released version uses fails: register a
new version and a new stage file instead. A change of the config alone, the
description included, is a new version too.

Another test checks every version against the runtime the way `process_batch`
does before it runs: every stage and engine exists, and no config has a
setting its engine does not support.

## Commands

The build and the upload need the `registry` extra (`pip install -e ".[registry]"`).

```bash
python -m metakat.engine_registry list
python -m metakat.engine_registry lock <engine> <version>       # or --all
python -m metakat.engine_registry build <engine>[@<version>] ... --output-dir DIR \
    [--zip] [--cache-dir HF_CACHE] [--bundle-models [--link]] \
    [--upload --docapi-url URL [--docapi-api-key-file FILE] [--activate] [--cleanup] [--keep-going]]
python -m metakat.engine_registry build --all --output-dir DIR ...
```

An engine named without a version is built at its latest version
(`monograph`, `chapter.vlm@v1.9.0`); `--all` builds the latest version of every
engine. A bundle already in `DIR` is skipped, so a run can be repeated after a
failure. Models shared by several engines are downloaded once with one
`--cache-dir`.

`build` looks up the commit each model's tag names and checks every file's
sha256 at that commit.

- **Without `--bundle-models`:** a file in Git LFS (every large one) is
  checked against the sha256 the Hub reports for it, and only the small files
  are downloaded.
- **With `--bundle-models`:** every file is downloaded.

It writes to `DIR`:

- `<engine>.<version>/`: `engine_config.json` and `engine_config.yaml`, with
  `models/` when built with `--bundle-models`;
- `<engine>.<version>.engine.json`: the descriptor DocAPI registers (name,
  version, description, definition);
- `<engine>.<version>.build.json`: where each file came from (repo, tag,
  commit, file in the repo, sha256), whether the models are in the bundle, the
  MetaKat commit and the lock's sha256;
- with `--zip`, `<engine>.<version>.zip`: the bundle's contents, as workers
  download them.

With `--bundle-models`, `--link` hard-links the files from the Hugging Face
cache instead of copying them, when both are on one file system.

### Uploading to DocAPI

`--upload` publishes each bundle right after it is built, one engine at a
time, so a run of many engines needs the space of one:

1. a version DocAPI already has is skipped before anything is downloaded
   (with `--bundle-models`, only once its files are uploaded). One it has with
   another description or definition stops the run, because a released
   version never changes.
   - A version uploaded before with its models in the bundle has a definition
     with bundle paths, so it cannot be published again with `hf://`
     references. Build it with `--bundle-models`, or register a new version.
2. the bundle is built, and zipped with `--bundle-models`;
3. the version is created in DocAPI from the descriptor, inactive and not
   default: activating a version deactivates the other versions of its name,
   which is a deployment's decision (`--activate` does it). Pipeline engines
   are created public, the shared OCR private;
4. with `--bundle-models`, the ZIP is uploaded, streamed from disk; without it
   the engine stays without files, and its definition is all DocAPI holds;
5. with `--cleanup`, the bundle and its ZIP are deleted; the `.engine.json`
   and `.build.json` records stay.

When an engine fails:

- a lookup, the upload or the activation is retried twice, 10 and 30 s
  apart, after a lost connection, a timeout or a server error (5xx); a client
  error (4xx, e.g. a wrong key) fails at once;
- the run stops (`--keep-going` goes on with the other engines) and ends with
  what was done, what failed and why, and what was not started;
- with `--cleanup` the failed engine's bundle and ZIP are deleted too: the
  next run builds it again from the cache in seconds;
- a version created in DocAPI before its upload failed stays there, inactive
  and without files: DocAPI cannot delete an engine, and the next run uploads
  its files.

Run the same command again: it does only what is missing.

The DocAPI URL is `--docapi-url` or `DOCAPI_URL`; the management API key is
read from `--docapi-api-key-file` or `DOCAPI_API_KEY`, never given on the
command line. With `--link` the bundle holds no copies, so an engine takes the
space of its ZIP on top of the Hugging Face cache; the cache keeps every model
once, and is not cleaned.

```bash
DOCAPI_API_KEY=... python -m metakat.engine_registry build --all --output-dir DIR \
    --upload --docapi-url https://... --cleanup                    # models from Hugging Face
DOCAPI_API_KEY=... python -m metakat.engine_registry build --all --output-dir DIR \
    --cache-dir HF_CACHE --bundle-models --link --upload --docapi-url https://... --cleanup
```

## Adding an engine version

1. Add any new model to `models.yaml` (its files and their sha256 as on Hugging Face at the tag).
2. Add a stage file for a stage that is new or changed; leave the existing ones as they are.
3. Add `<engine>/<version>.yaml`.
4. `python -m metakat.engine_registry lock <engine> <version>`, run the tests, commit both files.
5. `python -m metakat.engine_registry build <engine>@<version> --output-dir ... --upload --docapi-url ...`.
