# Engine registry

Every MetaKat engine version is defined here, and its bundle is built from
here with models downloaded from Hugging Face. Nothing in a bundle is made by
hand: an engine version is its entry here, and the models it names at their tags.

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

In a bundle the model's files are in `models/<repo name>/`. A file of the
model is used, not copied, by each engine that needs it, and the bundle holds
it once.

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

Its bundle holds `config.json`, where the worker looks for it, instead of
`engine_config.json` and `engine_config.yaml`. A pero-ocr model brings its
checkpoint twice, for the GPU and as `<name>.cpu` for the CPU; leave `device`
out, the worker chooses it.

## Locks: a released version keeps its files

`<version>.lock.json` is what the version resolves to: the definition with
every reference replaced by its path in the bundle, and every model file with
its sha256. It is written by `lock`, and the build builds only a version that
still resolves to its lock. A test checks every version against its lock.

A released version never gets other files: a changed model or file needs a new
version, which needs a new build and upload. Its config, the description and
the definition, may change: a worker runs the definition DocAPI holds, not the
config in the bundle, so a config change is applied in DocAPI without new
files. `lock` refuses it; `update` relocks it and patches DocAPI (below). The
shared OCR is the exception: a worker reads its config from its archive, so a
changed OCR config is a new build and upload.

Another test checks every version against the runtime the way `process_batch`
does before it runs: every stage and engine exists, and no config has a
setting its engine does not support.

## Commands

The build and the upload need the `registry` extra (`pip install -e ".[registry]"`).

```bash
python -m metakat.engine_registry list
python -m metakat.engine_registry lock <engine> <version>       # or --all
python -m metakat.engine_registry build <engine>[@<version>] ... --output-dir DIR \
    [--zip] [--cache-dir HF_CACHE] [--link] \
    [--upload --docapi-url URL [--docapi-api-key-file FILE] [--activate] [--cleanup]]
python -m metakat.engine_registry build --all --output-dir DIR ...
python -m metakat.engine_registry update [<engine>[@<version>] ...] --docapi-url URL [--docapi-api-key-file FILE]
```

An engine named without a version is built at its latest version
(`monograph`, `chapter.vlm@v1.9.0`); `--all` builds the latest version of every
engine. A bundle already in `DIR` is skipped, so a run can be repeated after a
failure. Models shared by several engines are downloaded once with one
`--cache-dir`.

`build` downloads each model at the commit its tag names, checks every file's
sha256, and writes to `DIR`:

- `<engine>.<version>/`: `engine_config.json`, `engine_config.yaml` and `models/`;
- `<engine>.<version>.engine.json`: the descriptor DocAPI registers (name,
  version, description, definition);
- `<engine>.<version>.build.json`: where each file came from (repo, tag,
  commit, file in the repo, sha256), the MetaKat commit and the lock's sha256;
- with `--zip`, `<engine>.<version>.zip`: the bundle's contents, as workers
  download them.

`--link` hard-links the files from the Hugging Face cache instead of copying
them, when both are on one file system.

### Uploading to DocAPI

`--upload` publishes each bundle right after it is built, one engine at a
time, so a run of many engines needs the space of one:

1. a version DocAPI already has with its files is skipped before anything is
   downloaded; one it has with another description or definition stops the
   run (that is `update`'s job);
2. the bundle is built and zipped;
3. the version is created in DocAPI from the descriptor, inactive and not
   default: activating a version deactivates the other versions of its name,
   which is a deployment's decision (`--activate` does it). Pipeline engines
   are created public, the shared OCR private;
4. the ZIP is uploaded, streamed from disk;
5. with `--cleanup`, the bundle and its ZIP are deleted; the `.engine.json`
   and `.build.json` records stay.

The DocAPI URL is `--docapi-url` or `DOCAPI_URL`; the management API key is
read from `--docapi-api-key-file` or `DOCAPI_API_KEY`, never given on the
command line. With `--link` the bundle holds no copies, so an engine takes the
space of its ZIP on top of the Hugging Face cache; the cache keeps every model
once, and is not cleaned.

```bash
DOCAPI_API_KEY=... python -m metakat.engine_registry build --all --output-dir DIR \
    --cache-dir HF_CACHE --link --upload --docapi-url https://... --cleanup
```

### Updating a config in DocAPI

`update` applies config changes to the versions DocAPI has: for each version
it relocks a changed description or definition (the files must be the
locked ones) and patches the fields DocAPI holds differently. Without engines
it checks every registered version; an engine named without a version is its
latest version. A version DocAPI does not have is skipped.

```bash
DOCAPI_API_KEY=... python -m metakat.engine_registry update --docapi-url https://...
DOCAPI_API_KEY=... python -m metakat.engine_registry update chapter.vlm@v1.9.0 --docapi-url https://...
```

Commit the relocked `.lock.json` files with the change.

## Adding an engine version

1. Add any new model to `models.yaml` (its files and their sha256 as on Hugging Face at the tag).
2. Add a stage file for a stage that is new or changed; leave the existing ones as they are.
3. Add `<engine>/<version>.yaml`.
4. `python -m metakat.engine_registry lock <engine> <version>`, run the tests, commit both files.
5. `python -m metakat.engine_registry build <engine>@<version> --output-dir ... --upload --docapi-url ...`.
