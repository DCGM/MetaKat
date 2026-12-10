import os
import json
import functools
import socket
import subprocess
import tempfile
import shutil
import time
import zipfile
from dataclasses import replace
from pathlib import Path
import logging.config

from metakat.worker.docapi.config import Config, LoggingConfig

import argparse
from typing import Optional

from doc_worker.doc_worker_wrapper import DocWorkerWrapper, WorkerResponse
from doc_api.api.schemas.base_objects import Job
import doc_api

import metakat

from metakat.process_batch import process_batch
from metakat.version import metakat_version
from metakat.common.device import DEFAULT_DEVICE_SPEC, normalize_device_spec
from metakat.common.engines.ocr import validate_ocr_config
from metakat.engine_config import (
    hf_reference_locations,
    load_prepared_engine_config,
    prepare_engine_config,
    require_config_mapping,
)
from metakat.toc.engines.core.toc_extraction.openrouter_guard import paid_toc_run
from metakat.common.vlm.local_server import local_model_locations
from metakat.worker.docapi.job_summary import render_log, render_text, summarize_job


logger = logging.getLogger(__name__)

# The keys of the job's metadata file, each passed to the pipeline (see
# MetakatWorker._load_metadata_envelope).
METADATA_KEYS = ("metakat_json", "proarc_json", "engine_config_override")
SHARED_OCR_ENGINE_NAME = "ocr"
SHARED_OCR_CONFIG_FILENAME = "config.json"


class MetakatWorker(DocWorkerWrapper):
    # MetaKat's processing settings, with Config's defaults; from_config() passes
    # Config's ALLOWED_IMAGE_EXTENSIONS, STORE_METAKAT_PDF and STORE_MODS_OVERVIEW.
    allowed_image_extensions = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff"})
    store_metakat_pdf = False
    store_mods_overview = False
    metakat_device = DEFAULT_DEVICE_SPEC

    def __init__(self, *args, allowed_image_extensions=None, store_metakat_pdf: bool = False,
                 store_mods_overview: bool = False, metakat_device: str = DEFAULT_DEVICE_SPEC,
                 **kwargs):
        super().__init__(*args, **kwargs)
        if allowed_image_extensions is not None:
            self.allowed_image_extensions = frozenset(allowed_image_extensions)
        self.store_metakat_pdf = store_metakat_pdf
        self.store_mods_overview = store_mods_overview
        self.metakat_device = normalize_device_spec(metakat_device)

    def start(self) -> None:
        self._sync_shared_ocr()
        super().start()

    def _sync_shared_ocr(self) -> tuple[dict, Path | None] | None:
        """The shared OCR's prepared configuration and its directory, or None without one.

        The shared OCR is the newest active private DocAPI engine named `ocr`.
        One with files is installed from its archive (a directory per upload);
        its paths resolve within that directory. One without files is used from
        its definition, which DocAPI 1.7.0 and newer give workers on request; its
        model paths must be `hf://` references, and the directory is None.
        Engines with files are preferred, so an older archive engine stays in
        use until it is deactivated.
        """
        try:
            engines = self._shared_ocr_engines()
            if engines is None:
                return None
            with_files = [engine for engine in engines if engine.files_updated is not None]
            if with_files:
                engine = max(with_files, key=lambda engine: (engine.files_updated, engine.id))
                return self._install_shared_ocr_archive(engine)
            with_definition = [engine for engine in engines if engine.definition]
            if not with_definition:
                if engines:
                    logger.warning("The shared OCR has neither files nor a definition the worker can read; "
                                   "a definition needs DocAPI 1.7.0 or newer")
                return None
            if len(with_definition) > 1:
                logger.warning("%d shared OCR engines without files are active; using the last version, %s",
                               len(with_definition), with_definition[-1].version)
            # DocAPI lists engines by version, naturally sorted.
            engine = with_definition[-1]
            config = prepare_engine_config(
                require_config_mapping(engine.definition, "Shared OCR definition"),
                base_dir=None,
                require_within_base=True,
            )
            validate_ocr_config(config, None, device=self.metakat_device)
            logger.info("Shared OCR %s from its definition is ready", engine.version)
            return config, None
        except Exception:
            logger.warning("Could not prepare shared OCR", exc_info=True)
            return None

    def _shared_ocr_engines(self) -> list | None:
        """The active private `ocr` engines, with their definitions where DocAPI gives them."""
        route = f"/v1/engines?name={SHARED_OCR_ENGINE_NAME}&public=false"
        response = self.adapter.get_engines(route=f"{route}&show_definition=true")
        if response.status == 403:
            # DocAPI before 1.7.0 gives workers no definitions.
            response = self.adapter.get_engines(route=route)
        if not response.is_success:
            logger.warning("Could not look up shared OCR in DocAPI (HTTP %s)", response.status)
            return None
        return [engine for engine in response.data
                if engine.name == SHARED_OCR_ENGINE_NAME and not engine.public and engine.id is not None]

    def _install_shared_ocr_archive(self, engine) -> tuple[dict, Path] | None:
        """Install the archive of the shared OCR `engine` unless installed; its prepared config and directory."""
        cache = Path(self.engines_dir) / "shared-ocr"
        timestamp = engine.files_updated.strftime("%Y%m%dT%H%M%S.%f%z")
        engine_dir = cache / f"{engine.id}.{timestamp}"
        config_path = engine_dir / SHARED_OCR_CONFIG_FILENAME
        if not config_path.is_file():
            cache.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache) as staging:
                archive = Path(staging) / "engine.zip"
                response = self.adapter.get_engine_files_stream(engine.id, archive)
                if not response.is_success:
                    logger.warning("Could not download shared OCR from DocAPI (HTTP %s)", response.status)
                    return None

                unpacked = Path(staging) / "engine"
                with zipfile.ZipFile(archive) as source:
                    source.extractall(unpacked)
                staged_config, staged_dir = load_prepared_engine_config(
                    unpacked / SHARED_OCR_CONFIG_FILENAME,
                    require_within_base=True,
                )
                validate_ocr_config(
                    staged_config,
                    staged_dir,
                    device=self.metakat_device,
                    require_within_base=True,
                )
                try:
                    unpacked.rename(engine_dir)
                except OSError:
                    if not config_path.is_file():
                        raise
            logger.info("Shared OCR %s archive from %s is ready", engine.version, engine.files_updated)
        return load_prepared_engine_config(config_path, require_within_base=True)

    def process_job(self, job: Job, images_dir: str, result_dir: str, alto_dir: Optional[str] = None,
                    page_xml_dir: Optional[str] = None, meta_file: Optional[str] = None,
                    engine_dir: Optional[str] = None) -> WorkerResponse:
        """Run MetaKat on the job, then add the job summary to the response as its final logs.

        The wrapper sends everything logged meanwhile into the job's worker.log.
        """
        started = time.monotonic()
        response = self._run_metakat(job, images_dir, result_dir, alto_dir, page_xml_dir, meta_file, engine_dir)
        return self._add_summary(job, response, job_dir=str(Path(result_dir).parent),
                                 duration_s=time.monotonic() - started)

    def _run_metakat(self,
                    job: Job,
                    images_dir: str,
                    result_dir: str,
                    alto_dir: Optional[str] = None,
                    page_xml_dir: Optional[str] = None,
                    meta_file: Optional[str] = None,
                    engine_dir: Optional[str] = None) -> WorkerResponse:
        """Run MetaKat's pipeline (process_batch) on the job's images and ALTO, writing the result into result_dir.

        Args:
            job: The job object containing job metadata
            images_dir: Directory path containing the downloaded images
            result_dir: Directory path where processing results should be saved
            alto_dir: Optional directory path containing ALTO XML files
            page_xml_dir: Optional directory path containing PAGE XML files
            meta_file: Optional path to the metadata JSON envelope, or to a
                plain ProArc JSON, which is accepted as proarc_json
            engine_dir: Optional directory path containing engine files
            
        Returns:
            WorkerResponse indicating success or failure
        """
        try:
            if alto_dir is None:
                logger.error("ALTO files are required")
                return WorkerResponse.fail(final_log="ALTO files are required",
                                           final_log_user="ALTO files are required for this engine.")
            
            # Create temporary directory with symlinks to images and ALTO files
            tmp_batch_dir = tempfile.mkdtemp(prefix="metakat_batch_")
            
            try:
                logger.info(f"Creating temporary batch directory: {tmp_batch_dir}")

                ordered_images = sorted(job.images, key=lambda img: img.order)
                ordered_image_filenames = [img.name for img in ordered_images]

                # Create symlinks for image files
                images_path = Path(images_dir)
                for image_file in images_path.iterdir():
                    if image_file.name not in ordered_image_filenames:
                        return WorkerResponse.fail(final_log=f"Image file not listed in job images: {image_file.name}",
                                                   final_log_user="An input image is not listed in the job definition.")
                    ext = image_file.suffix.lower()
                    if ext not in self.allowed_image_extensions:
                        return WorkerResponse.fail(final_log=f"Image file with unsupported extension found: {image_file.name}, "
                                                   f"allowed extensions are: {', '.join(sorted(self.allowed_image_extensions))}",
                                                   final_log_user="An input image has an unsupported extension.")
                    if image_file.is_file():
                        symlink_path = Path(tmp_batch_dir) / image_file.name
                        symlink_path.symlink_to(image_file.resolve())
                
                # Create symlinks for ALTO files
                alto_path = Path(alto_dir)
                for alto_file in alto_path.iterdir():
                    if alto_file.is_file():
                        symlink_path = Path(tmp_batch_dir) / alto_file.name
                        symlink_path.symlink_to(alto_file.resolve())

                metadata = self._load_metadata_envelope(meta_file)
                # A job may choose or replace an API model, but a local model
                # is part of the engine: its settings start a process here.
                local_models = local_model_locations(metadata["engine_config_override"])
                if local_models:
                    raise ValueError(
                        "A job's engine configuration override must not set up a local model: "
                        + ", ".join(local_models)
                    )
                # Nor may it name model files to download: the engine's own
                # definition decides what the worker fetches.
                hf_references = hf_reference_locations(metadata["engine_config_override"])
                if hf_references:
                    raise ValueError(
                        "A job's engine configuration override must not name hf:// model files: "
                        + ", ".join(hf_references)
                    )
                # An engine without files (engine_dir None) has hf:// references
                # for all its model files; any other path in it is an error.
                engine_config = prepare_engine_config(
                    require_config_mapping(
                        job.engine_definition,
                        "Job engine definition",
                    ),
                    override=metadata["engine_config_override"],
                    base_dir=engine_dir,
                    require_within_base=True,
                )
                shared_ocr = self._sync_shared_ocr()
                ocr_engine_config, ocr_engine_dir = shared_ocr if shared_ocr is not None else (None, None)

                # Job attempts have different temporary directories. The OpenRouter
                # guard belongs to the job ID and survives job-directory cleanup.
                guard_dir = Path(os.environ.get("METAKAT_OPENROUTER_GUARDS_DIR")
                                 or Path(result_dir).parent.parent / ".openrouter-guards")
                with paid_toc_run(guard_dir / f"{job.id}.article-toc.json"):
                    process_batch(
                        batch_dir=tmp_batch_dir,
                        engine_config=engine_config,
                        engine_dir=engine_dir,
                        engine_name=job.engine_name,
                        engine_version=job.engine_version,
                        ocr_engine_config=ocr_engine_config,
                        ocr_engine_dir=ocr_engine_dir,
                        device=self.metakat_device,
                        metakat_data=metadata["metakat_json"],
                        proarc_data=metadata["proarc_json"],
                        ordered_image_filenames=ordered_image_filenames,
                        allowed_image_extensions=set(self.allowed_image_extensions),
                        output_metakat_json=os.path.join(result_dir, "metakat.json"),
                        output_metakat_pdf=(
                            os.path.join(Path(result_dir).parent, "result.pdf")
                            if self.store_metakat_pdf
                            else None
                        ),
                        output_mods_dir=os.path.join(result_dir, "mods"),
                        # For inspection only, so kept beside result.zip like the
                        # PDF rather than uploaded with the result.
                        output_mods_overview=(
                            os.path.join(Path(result_dir).parent, "metakat.mods.txt")
                            if self.store_mods_overview
                            else None
                        ),
                    )

                return WorkerResponse.ok()
            
            finally:
                # Clean up temporary directory
                if os.path.exists(tmp_batch_dir):
                    logger.info(f"Cleaning up temporary batch directory: {tmp_batch_dir}")
                    shutil.rmtree(tmp_batch_dir)
            
        except Exception as e:
            logger.exception("MetakatWorker processing failed")
            return WorkerResponse.error(final_log="MetakatWorker processing failed",
                                        final_log_user="Processing failed. Please try again later.", exception=e)

    def _add_summary(self, job: Job, response: WorkerResponse,
                     job_dir: str, duration_s: float) -> WorkerResponse:
        """Add the job summary to the response as its final logs, which the wrapper sends to DocAPI.

        The summary is built from the job, the response, the job's directory (its
        input, result and meta.json) and the engine definition. final_log gets the
        full summary, for admins; final_log_user gets the summary without the error
        details, followed by the response's own message for the user. The status is
        kept. The summary also goes to the worker log. If the summary cannot be
        built, the response is returned unchanged, so a broken summary never changes
        the outcome.
        """
        try:
            metadata = None
            meta_file = Path(job_dir) / "meta.json"
            if meta_file.is_file():
                try:
                    metadata = self._load_metadata_envelope(str(meta_file))
                except Exception:
                    logger.warning("Job metadata could not be read for the job summary", exc_info=True)
            definition = job.engine_definition if isinstance(job.engine_definition, dict) else {}
            # The wrapper adds diagnostics from exception/error_adapter_response.
            # Summarize the message here so those details appear only once.
            summary = summarize_job(
                job, replace(response, exception=None, error_adapter_response=None), duration_s,
                job_dir=Path(job_dir),
                has_toc_stage="toc" in definition,
                worker=worker_description(),
                metadata=metadata,
            )
            logger.info(render_log(summary))
            user_report = render_text(summary, with_error=False)
            if response.final_log_user:
                user_report += "\n" + response.final_log_user
            return replace(response, final_log=render_text(summary), final_log_user=user_report)
        except Exception:
            # A broken summary must not change the processing outcome.
            logger.exception("Could not prepare the final job summary")
            return response

    @staticmethod
    def _load_metadata_envelope(meta_file: Optional[str]) -> dict:
        """The job's metadata file as {key: object or None} for each of METADATA_KEYS.

        The file is the JSON uploaded with PUT /v1/jobs/{job_id}/files/metadata:

        - no file: every key is None;
        - an envelope, an object with some of METADATA_KEYS: each value must be an
          object or null, and an absent key means null. Any other key fails the job,
          so a misspelt one is not silently ignored;
        - a plain ProArc record, the format before the envelope: it is passed on as
          proarc_json (see _is_plain_proarc).

        Anything else, e.g. a JSON array, fails the job.
        """
        if meta_file is None:
            return dict.fromkeys(METADATA_KEYS)
        with open(meta_file, "r", encoding="utf-8") as source:
            value = json.load(source)
        if not isinstance(value, dict):
            raise ValueError("Job metadata must be a JSON object")
        if MetakatWorker._is_plain_proarc(value):
            logger.info("Job metadata has none of the envelope keys; "
                        "processing the whole document as a plain ProArc JSON")
            return {**dict.fromkeys(METADATA_KEYS), "proarc_json": value}
        unknown = value.keys() - set(METADATA_KEYS)
        if unknown:
            raise ValueError(f"Unknown job metadata key(s): {', '.join(sorted(unknown))}; "
                             f"expected {', '.join(METADATA_KEYS)}")
        envelope = {key: value.get(key) for key in METADATA_KEYS}
        for key, item in envelope.items():
            if item is not None and not isinstance(item, dict):
                raise ValueError(f"Job metadata {key!r} must be an object or null")
        return envelope

    @staticmethod
    def _is_plain_proarc(value: dict) -> bool:
        """Whether the metadata is a plain ProArc record rather than an envelope.

        A ProArc packageInfo.json has its own keys ("type", "objects") and none of
        METADATA_KEYS, while an envelope has at least one of them. {} is an empty
        envelope, as a ProArc record is never empty.
        """
        return bool(value) and not value.keys() & set(METADATA_KEYS)


@functools.lru_cache(maxsize=None)
def worker_description() -> str:
    """The MetaKat version and commit, the DocAPI commit and the host the worker runs on,
    read once, when the worker starts."""
    def commit(directory: Path) -> str:
        try:
            run = functools.partial(subprocess.run, cwd=directory, capture_output=True, text=True, timeout=10)
            head = run(["git", "rev-parse", "--short", "HEAD"]).stdout.strip()
            dirty = run(["git", "status", "--porcelain", "--untracked-files=no"]).stdout.strip()
            return (head + ("+dirty" if dirty else "")) if head else "unknown"
        except (OSError, subprocess.SubprocessError):
            return "unknown"

    return (f"metakat {metakat_version()} ({os.environ.get('APP_GIT_COMMIT') or commit(Path(metakat.__file__).parent)}), "
            f"docapi {os.environ.get('DOCAPI_GIT_COMMIT') or commit(Path(doc_api.__file__).parent)}, "
            f"{socket.gethostname()}")


def _extension_set(value: str) -> set:
    """Parse a comma-separated extension list the way the environment variable is."""
    extensions = {item.strip() for item in value.split(",") if item.strip()}
    if not extensions:
        raise argparse.ArgumentTypeError("expected at least one extension")
    return extensions


def _setting_text(value) -> str:
    """A command-line value as Config reads it from the environment."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (set, frozenset)):
        return ",".join(sorted(value))
    return str(value)


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        "--api-url",
        help="Base URL of the DocAPI server"
    )
    parser.add_argument(
        "--api-key",
        help="API worker key for authentication; prefer WORKER_KEY_FILE, which keeps the key off the command line"
    )
    
    # Directory arguments
    parser.add_argument(
        "--base-dir",
        help="Base directory for jobs and engines (creates subdirectories)"
    )
    parser.add_argument(
        "--jobs-dir",
        help="Directory for job data (overrides base-dir/jobs)"
    )
    parser.add_argument(
        "--engines-dir",
        help="Directory for engine files (overrides base-dir/engines)"
    )
    
    # Worker configuration
    parser.add_argument(
        "--polling-interval",
        type=float,
        help="Time in seconds to wait between job requests"
    )
    parser.add_argument(
        "--cleanup-job-dir",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Remove job directory after successful processing"
    )
    parser.add_argument(
        "--cleanup-old-engines",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Remove old engine versions when downloading new ones"
    )
    parser.add_argument(
        "--store-metakat-pdf",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Store an interactive result.pdf beside result.zip"
    )
    parser.add_argument(
        "--store-mods-overview",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Store metakat.mods.txt, every MODS record in one file, beside result.zip"
    )
    parser.add_argument(
        "--allowed-image-extensions",
        type=_extension_set,
        metavar="EXT[,EXT...]",
        help="Comma-separated image extensions a job may contain"
    )
    parser.add_argument(
        "--device",
        help="Execution device for in-process engines: auto, cpu, cuda, or cuda:<index> "
             "(default: METAKAT_DEVICE, or auto)"
    )

    
    # Logging configuration
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console logging level (default: LOGGING_CONSOLE_LEVEL, or INFO)"
    )
    parser.add_argument(
        "--log-file-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level for worker.log (default: LOGGING_FILE_LEVEL, or INFO)"
    )
    parser.add_argument(
        "--logging-dir",
        help="Directory for worker.log (overrides base-dir/logs)"
    )
    
    args = parser.parse_args()

    # An option overrides the environment when it was supplied, which is not the
    # same question as whether its value is truthy: 0 is a legitimate polling
    # interval and would be discarded by `or`. Config takes them as text, as in
    # the environment, and checks them with the rest.
    overrides = {}
    for argument_name, setting in (
        ("api_url", "API_URL"),
        ("base_dir", "BASE_DIR"),
        ("jobs_dir", "JOBS_DIR"),
        ("engines_dir", "ENGINES_DIR"),
        ("polling_interval", "POLLING_INTERVAL"),
        ("cleanup_job_dir", "CLEANUP_JOB_DIR"),
        ("cleanup_old_engines", "CLEANUP_OLD_ENGINES"),
        ("store_metakat_pdf", "STORE_METAKAT_PDF"),
        ("store_mods_overview", "STORE_MODS_OVERVIEW"),
        ("allowed_image_extensions", "ALLOWED_IMAGE_EXTENSIONS"),
        ("device", "METAKAT_DEVICE"),
        ("log_level", "LOGGING_CONSOLE_LEVEL"),
        ("log_file_level", "LOGGING_FILE_LEVEL"),
        ("logging_dir", "LOGGING_DIR"),
    ):
        value = getattr(args, argument_name)
        if value is not None:
            overrides[setting] = _setting_text(value)
    if args.api_key is not None:
        # A key given here replaces a key file from the environment as well.
        overrides.update(WORKER_KEY=args.api_key, WORKER_KEY_FILE="")
    logging_overrides = {name: overrides.pop(name)
                         for name in ("LOGGING_DIR", "LOGGING_CONSOLE_LEVEL", "LOGGING_FILE_LEVEL")
                         if name in overrides}
    try:
        config = Config(overrides)
        logging_config = LoggingConfig(config.BASE_DIR, logging_overrides)
    except ValueError as error:
        parser.error(str(error))

    # Directories and logging are set up from the final settings.
    config.create_dirs()
    logging_config.create_dirs()
    logging.config.dictConfig(logging_config.LOGGING_CONFIG)

    if config.STORE_METAKAT_PDF and config.CLEANUP_JOB_DIR:
        logger.warning(
            "STORE_METAKAT_PDF and CLEANUP_JOB_DIR are both enabled; "
            "the locally stored result.pdf will be removed after upload"
        )
    if config.STORE_MODS_OVERVIEW and config.CLEANUP_JOB_DIR:
        logger.warning(
            "STORE_MODS_OVERVIEW and CLEANUP_JOB_DIR are both enabled; "
            "the locally stored metakat.mods.txt will be removed after upload"
        )

    worker = MetakatWorker.from_config(config)

    logger.info(f"Starting MetakatWorker connecting to {config.API_URL}")
    logger.info(f"Worker: {worker_description()}")
    logger.info(f"API timeouts: connect {config.API_CONNECT_TIMEOUT_SECONDS:g} s, "
                f"read {config.API_READ_TIMEOUT_SECONDS:g} s")
    logger.info(f"Base directory: {config.BASE_DIR}")
    logger.info(f"Jobs directory: {config.JOBS_DIR or os.path.join(config.BASE_DIR, 'jobs')}")
    logger.info(f"Engines directory: {config.ENGINES_DIR or os.path.join(config.BASE_DIR, 'engines')}")
    logger.info(f"Log directory: {logging_config.LOGGING_DIR}")
    logger.info(f"Job history: {config.JOB_HISTORY_PATH or 'off'}")
    logger.info(f"Store MetaKat PDF: {config.STORE_METAKAT_PDF}")
    logger.info(f"Store MODS overview: {config.STORE_MODS_OVERVIEW}")
    logger.info(f"Device: {config.METAKAT_DEVICE}")
    if config.MAIL_SERVER:
        logger.info(f"Mail: {config.MAIL_SENDER_MAIL} via {config.MAIL_SERVER}:{config.MAIL_PORT} "
                    f"({config.MAIL_SECURITY}), receivers: {', '.join(config.MAIL_RECEIVER_MAILS)}")
        logger.info(f"Mail limits: {config.MAIL_SEND_RECEIVER_LIMIT} per subject and receiver per "
                    f"{config.MAIL_SEND_RECEIVER_WINDOW_SECONDS:g} s, {config.MAIL_SEND_SERVER_LIMIT} in total per "
                    f"{config.MAIL_SEND_SERVER_WINDOW_SECONDS:g} s (0 = no limit)")
        logger.info(f"ALIVE mail: {'at startup and ' if config.ALIVE_MAIL_STARTUP else ''}"
                    f"every {config.ALIVE_MAIL_INTERVAL_SECONDS:g} s (0 = none); "
                    f"DocAPI outage mail after {config.OUTAGE_GRACE_SECONDS:g} s idle, "
                    f"reminders every {config.OUTAGE_MAIL_INTERVAL_SECONDS:g} s")
    else:
        logger.info("Mail: not set up (MAIL_SERVER), the worker sends no mail")

    worker.start()


if __name__ == "__main__":
    main()
