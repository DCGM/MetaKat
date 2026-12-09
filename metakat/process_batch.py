import argparse
import json
import logging
import os.path
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Tuple, List, Optional, Set
from uuid import uuid4, UUID
import xml.etree.ElementTree as ET

from natsort import natsorted
from PIL import Image

from metakat.toc.engines.bind.definitions import load_toc_bind_engine
from metakat.page_number.engines.bind.definitions import (
    load_page_number_bind_engine,
)
from metakat.page_type.engines.bind.definitions import load_page_type_bind_engine
from metakat.biblio.engines.bind.definitions import load_biblio_bind_engine
from metakat.biblio.engines.core.definitions import check_biblio_core_engine
from metakat.toc.engines.core.definitions import check_toc_core_engine
from metakat.page_number.engines.core.definitions import (
    check_page_number_core_engine,
)
from metakat.page_type.engines.core.definitions import check_page_type_core_engine
from metakat.engine_config import (
    load_prepared_engine_config,
    require_config_mapping,
)
from metakat.common.vlm.report import describe_cost, localize_prompt_paths, total_cost
from metakat.io_parsers.parser_proarc_json import parse_proarc_json
from metakat.logging_utils import redacted_for_logging

from metakat.schemas.base_objects import (
    MetakatEngine,
    MetakatIO,
    MetakatPage,
    MetakatPageDimensions,
    ProarcIO,
)
from metakat.io_exporters.mods_exporter import export_mods
from metakat.tools.create_interactive_pdf import DEFAULT_PAGE_HEIGHT, create_interactive_pdf

from metakat.common.device import runtime_device_scope
from metakat.common.engines.ocr import shared_ocr_scope

logger = logging.getLogger(__name__)

def _stages():
    """The pipeline's stages in the order they run: category, bind engine loader, bind engine method.

    The page-number engine runs twice. The first pass supports the page-type stage with the plain numbers
    it can establish; the final pass numbers the pages again by the documents the page-type stage found and
    supersedes the first. A stage absent from the configuration is skipped.
    """
    return (
        ("page_number", load_page_number_bind_engine, "process"),
        ("page_type", load_page_type_bind_engine, "process"),
        ("page_number", load_page_number_bind_engine, "process_final"),
        ("biblio", load_biblio_bind_engine, "process"),
        ("toc", load_toc_bind_engine, "process"),
    )


def release_gpu_memory() -> None:
    """Return the GPU memory of released engines to the system.

    Collecting garbage frees the models nothing references any more; PyTorch
    then still keeps their memory reserved for itself, so its cache is
    emptied too. Torch is only touched when something already imported it and
    initialised CUDA, so a pipeline without GPU engines never imports it.
    """
    import gc
    import sys

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        logger.info("GPU memory reserved by PyTorch after release: %.0f MiB",
                    torch.cuda.memory_reserved() / 2**20)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--batch-dir', type=str, required=True)

    engine_group = parser.add_argument_group('Main engine')
    engine_group.add_argument(
        '--engine-config',
        type=Path,
        required=True,
        help='Path to the complete YAML or JSON engine configuration',
    )
    engine_group.add_argument(
        '--engine-config-override',
        type=Path,
        help='Optional YAML or JSON configuration override',
    )
    engine_group.add_argument(
        '--engine-config-set', '--set',
        dest='engine_config_assignments',
        nargs=2,
        action='append',
        metavar=('PATH', 'VALUE'),
        help='Override a colon-delimited main engine config path; repeatable',
    )
    engine_group.add_argument('--engine-name', type=str, help='Engine name to record in the MetaKat JSON')
    engine_group.add_argument('--engine-version', type=str, help='Engine version to record with --engine-name')

    ocr_group = parser.add_argument_group('Shared OCR engine')
    ocr_group.add_argument(
        '--ocr-engine-config',
        type=Path,
        help='Path to the optional YAML or JSON shared OCR engine configuration',
    )
    ocr_group.add_argument(
        '--ocr-engine-config-override',
        type=Path,
        help='Optional YAML or JSON override for --ocr-engine-config',
    )
    ocr_group.add_argument(
        '--ocr-engine-config-set',
        dest='ocr_engine_config_assignments',
        nargs=2,
        action='append',
        metavar=('PATH', 'VALUE'),
        help='Override a colon-delimited OCR engine config path; repeatable',
    )

    parser.add_argument('--metakat-json', type=str)
    parser.add_argument('--proarc-json', type=str,
                        help='ProArc JSON; not supported yet, so ignored with a warning')
    parser.add_argument('--allowed-image-extensions', type=str, nargs='*', default=['.jpg', '.jpeg', '.png', '.tif', '.tiff'])

    parser.add_argument('--output-metakat-json', type=str, help='Path to output Metakat JSON file')
    parser.add_argument('--output-metakat-pdf', type=str, help='Path to output interactive MetaKat PDF file')
    parser.add_argument('--pdf-downscale', action='store_true', help='Reduce PDF raster resolution while retaining readable detected text')
    parser.add_argument('--pdf-min-text-pixels', type=float, default=16.)
    parser.add_argument('--pdf-max-image-dimension', type=int, default=2400)
    parser.add_argument('--pdf-page-height', type=float, default=DEFAULT_PAGE_HEIGHT,
                        help='Height of every PDF page in points, so mixed scans look uniform; 0 keeps the size of each scan')
    parser.add_argument('--output-mods-dir', type=str, help='Directory for one MODS record per unit and page')
    parser.add_argument('--output-mods-overview', type=str,
                        help='Text file with every MODS record in MetaKat JSON order, for inspection')

    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Execution device for in-process engines: auto, cpu, cuda, or cuda:<index> (default: METAKAT_DEVICE or auto)',
    )
    parser.add_argument('--logging-level', default=logging.INFO)

    args = parser.parse_args()
    if args.ocr_engine_config is None:
        if args.ocr_engine_config_override is not None:
            parser.error('--ocr-engine-config-override requires --ocr-engine-config')
        if args.ocr_engine_config_assignments is not None:
            parser.error('--ocr-engine-config-set requires --ocr-engine-config')
    return args


def main():
    args = parse_args()

    log_formatter = logging.Formatter('%(asctime)s - PROCESS BATCH - %(levelname)s - %(message)s')
    log_formatter.converter = time.gmtime
    handler = logging.StreamHandler()
    handler.setFormatter(log_formatter)
    logger = logging.getLogger()
    logger.handlers = []
    logger.addHandler(handler)
    logger.setLevel(args.logging_level)

    engine_config, engine_dir = load_prepared_engine_config(
        args.engine_config,
        override_path=args.engine_config_override,
        assignments=args.engine_config_assignments,
    )
    ocr_engine_config, ocr_engine_dir = None, None
    if args.ocr_engine_config is not None:
        ocr_engine_config, ocr_engine_dir = load_prepared_engine_config(
            args.ocr_engine_config,
            override_path=args.ocr_engine_config_override,
            assignments=args.ocr_engine_config_assignments,
        )

    process_batch(
        batch_dir=args.batch_dir,
        engine_config=engine_config,
        engine_dir=engine_dir,
        engine_name=args.engine_name,
        engine_version=args.engine_version,
        ocr_engine_config=ocr_engine_config,
        ocr_engine_dir=ocr_engine_dir,
        device=args.device,
        metakat_data=_load_json_file(args.metakat_json),
        proarc_data=_load_json_file(args.proarc_json),
        allowed_image_extensions=set(args.allowed_image_extensions),
        output_metakat_json=args.output_metakat_json,
        output_metakat_pdf=args.output_metakat_pdf,
        pdf_downscale=args.pdf_downscale,
        pdf_min_text_pixels=args.pdf_min_text_pixels,
        pdf_max_image_dimension=args.pdf_max_image_dimension,
        pdf_page_height=args.pdf_page_height or None,
        output_mods_dir=args.output_mods_dir,
        output_mods_overview=args.output_mods_overview,
    )


def process_batch(
    batch_dir: str,
    engine_config: Mapping[str, Any],
    engine_dir: Optional[str | Path] = None,
    engine_name: Optional[str] = None,
    engine_version: Optional[str] = None,
    ocr_engine_config: Mapping[str, Any] | None = None,
    ocr_engine_dir: str | Path | None = None,
    device: Optional[str] = None,
    metakat_data: Optional[Mapping[str, Any]] = None,
    proarc_data: Optional[Mapping[str, Any]] = None,
    ordered_image_filenames: Optional[List] = None,
    allowed_image_extensions: Optional[Set] = None,
    output_metakat_json: Optional[str] = None,
    output_metakat_pdf: Optional[str] = None,
    pdf_downscale: bool = False,
    pdf_min_text_pixels: float = 16.,
    pdf_max_image_dimension: int = 2400,
    pdf_page_height: Optional[float] = DEFAULT_PAGE_HEIGHT,
    output_mods_dir: Optional[str] = None,
    output_mods_overview: Optional[str] = None,
) -> MetakatIO:
    """
    Process a batch directory and return the processed MetakatIO object.
    
    Args:
        batch_dir: Path to the batch directory
        engine_config: Final merged and path-resolved pipeline configuration
        engine_dir: Base directory of the pipeline configuration. VLM reports
            show prompt paths relative to this directory when possible.
        engine_name: Optional engine name recorded in MetakatIO.engine
        engine_version: Version of the engine, recorded with engine_name
        ocr_engine_config: Prepared OCR configuration shared by the enabled stages
        ocr_engine_dir: Directory containing the OCR configuration and its files
        device: Optional runtime device override (auto, cpu, cuda, or cuda:<index>);
            defaults to METAKAT_DEVICE or auto
        metakat_data: Decoded input MetaKat JSON object
        proarc_data: Decoded input ProARC JSON object; not supported yet, so
            dropped with a warning
        ordered_image_filenames: List of ordered image filenames in batch_dir (defaults to natsorted image files)
        allowed_image_extensions: Set of allowed image file extensions
        output_metakat_json: Path to output Metakat JSON file
        output_metakat_pdf: Path to output interactive MetaKat PDF file
        pdf_downscale: Reduce embedded images using text geometry (default False)
        pdf_min_text_pixels: Minimum estimated text height in downscaled images
        pdf_max_image_dimension: Soft long-edge target; readability takes precedence
        pdf_page_height: Height of every PDF page in points, so mixed scans look uniform (None: native size)
        output_mods_dir: Directory for one MODS 3.8 record per unit and page,
            each named by its uuid
        output_mods_overview: Text file with every MODS record in the order of
            the MetaKat JSON's elements, for reading side by side with it;
            written only together with output_mods_dir

    Returns:
        Processed MetakatIO object
    """
    if allowed_image_extensions is None:
        allowed_image_extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}
    pipeline_config = require_config_mapping(
        engine_config,
        "Pipeline engine config",
    )
    logger.info(
        "Starting MetaKat processing with engine pipeline configuration:\n%s",
        redacted_for_logging(pipeline_config),
    )

    _preflight_engine_requirements(pipeline_config)

    if proarc_data is not None:
        # The ProArc integration is not supported yet and will be implemented
        # separately: a given ProArc JSON is dropped, and the batch is
        # processed as if none had been given.
        logger.warning("ProArc JSON given, but the ProArc integration is not supported yet: "
                       "ignoring it and processing the batch without it")
        proarc_data = None

    metakat_io, proarc_io = init_io(
        batch_dir=batch_dir,
        metakat_data=metakat_data,
        proarc_data=proarc_data,
        ordered_image_filenames=ordered_image_filenames,
        allowed_image_extensions=allowed_image_extensions
    )
    if engine_name is not None:
        metakat_io.engine = MetakatEngine(name=engine_name, version=engine_version)

    with runtime_device_scope(device), shared_ocr_scope(ocr_engine_config, ocr_engine_dir):
        for category, load_bind_engine, method in _stages():
            stage = _engine_pair(pipeline_config, category)
            if stage is None:
                continue
            # A stage's engines exist only while it runs: loaded here, released
            # right after, so the GPU memory they took is free for the next stage
            # - including for a separate process such as a local vLLM server.
            bind_engine_obj = load_bind_engine(stage["bind"], stage["core"])
            try:
                metakat_io = getattr(bind_engine_obj, method)(
                    batch_dir=batch_dir,
                    metakat_io=metakat_io,
                    proarc_io=proarc_io,
                )
            finally:
                del bind_engine_obj
                release_gpu_memory()

    if metakat_io.vlm_processing_reports:
        reports = metakat_io.vlm_processing_reports
        localize_prompt_paths(reports, engine_dir)
        logger.info("VLM calls: %d, %d failed, %s", len(reports),
                    sum(report.status == "failed" for report in reports),
                    describe_cost(total_cost([report.cost for report in reports])))

    logger.info("")
    MetakatIO.model_validate_json(json.dumps(metakat_io.model_dump(mode="json")))
    logger.info("MetakatIO has been successfully validated")

    if output_metakat_pdf is not None:
        pdf_options = dict(page_height=pdf_page_height)
        if pdf_downscale:
            pdf_options.update(downscale=True, min_text_pixels=pdf_min_text_pixels,
                               max_image_dimension=pdf_max_image_dimension)
        create_interactive_pdf(
            batch_dir,
            metakat_io,
            output_metakat_pdf,
            **pdf_options,
        )

    if output_metakat_json is not None:
        with open(output_metakat_json, 'w') as f:
            json.dump(metakat_io.model_dump(mode="json"), f, indent=4, ensure_ascii=False)
        logger.info(f"MetakatIO saved to {output_metakat_json}")

    if output_mods_dir is not None:
        export_mods(metakat_io, output_mods_dir, overview_path=output_mods_overview)
    
    return metakat_io


def init_io(batch_dir: str,
            metakat_data: Optional[Mapping[str, Any]] = None,
            proarc_data: Optional[Mapping[str, Any]] = None,
            batch_id: UUID = uuid4(),
            ordered_image_filenames: Optional[List] = None,
            allowed_image_extensions: Optional[Set] = None) -> Tuple[MetakatIO, Optional[ProarcIO]]:
    if allowed_image_extensions is None:
        allowed_image_extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}
    if metakat_data is not None:
        metakat_io = MetakatIO.model_validate(metakat_data)
    else:
        metakat_io = MetakatIO(batch_id=batch_id)

    if proarc_data is not None:
        # parse_proarc_json is the gate for every ProArc input: validating
        # into ProarcIO directly would skip the pid-to-id derivation and the
        # MODS parsing that ProarcIO consumers expect. It reads best effort
        # and returns None when nothing usable came out, so the engines are
        # never handed a package that offers nothing.
        proarc_io = parse_proarc_json(proarc_data)
    else:
        proarc_io = None

    if metakat_io.page_to_image_mapping is None:
        metakat_io.page_to_image_mapping = {}
    if metakat_io.page_to_alto_mapping is None:
        metakat_io.page_to_alto_mapping = {}
    if metakat_io.page_to_xml_mapping is None:
        metakat_io.page_to_xml_mapping = {}

    metakat_pages_by_id = {
        element.id: element
        for element in metakat_io.elements
        if isinstance(element, MetakatPage)
    }

    if ordered_image_filenames is None:
        ordered_image_filenames = []
        for file_name in natsorted(os.listdir(batch_dir)):
            name, ext = os.path.splitext(file_name)
            ext = ext.lower()
            if ext in allowed_image_extensions:
                ordered_image_filenames.append(file_name)

    batch_index = 0
    for image_name in ordered_image_filenames:
        name, ext = os.path.splitext(image_name)
        image_path = os.path.join(batch_dir, image_name)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file {image_name} not found in batch directory {batch_dir}")
        if image_name in metakat_io.page_to_image_mapping.values():
            logger.debug(f"Image {image_name} already in MetaKatIO")
            page_id = next(pid for pid, img in metakat_io.page_to_image_mapping.items() if img == image_name)
            metakat_page = metakat_pages_by_id.get(page_id)
            if metakat_page is None:
                raise ValueError(
                    "MetaKat image mapping refers to a missing page: "
                    f"{page_id} -> {image_name}"
                )
        else:
            page_id = uuid4()
            # pageIndex is the position within the page's issue or volume,
            # set once a binder attaches the page to one.
            metakat_page = MetakatPage(id=page_id,
                                       batch_id=metakat_io.batch_id,
                                       batch_index=batch_index)
            metakat_io.elements.append(metakat_page)
            metakat_pages_by_id[page_id] = metakat_page
            metakat_io.page_to_image_mapping[page_id] = image_name
        metakat_page.imageDim = load_image_dimensions(image_path)
        metakat_page.altoDim = None
        batch_index += 1
        xml_name = f'{name}.xml'
        xml_path = os.path.join(batch_dir, xml_name)
        if os.path.exists(xml_path):
            xml_format = detect_xml_format(xml_path)
            if xml_format == 'INVALID_XML':
                logger.warning(f"Invalid XML format for {xml_name}, skipping")
                continue
            if xml_format == 'ALTO':
                metakat_page.altoDim = load_alto_dimensions(
                    xml_path,
                )
                warn_about_dimension_mismatch(metakat_page, image_name)
                if xml_name in metakat_io.page_to_alto_mapping.values():
                    logger.debug(f"ALTO {xml_name} already in MetaKatIO")
                    continue
                metakat_io.page_to_alto_mapping[page_id] = xml_name
            elif xml_format == 'PAGE':
                if xml_name in metakat_io.page_to_xml_mapping.values():
                    logger.debug(f"PAGE {xml_name} already in MetaKatIO")
                    continue
                metakat_io.page_to_xml_mapping[page_id] = xml_name
            else:
                logger.warning(f"Unknown XML format for {xml_name}, skipping")
                continue

    return metakat_io, proarc_io


def _preflight_engine_requirements(pipeline_config: Mapping[str, Any]) -> None:
    """Fail before any processing when an enabled engine cannot be loaded.

    Engine implementations are imported lazily, so a component whose optional
    dependencies are absent would otherwise only fail once the pipeline reached
    it, discarding the work of every component before it. Checking every enabled
    component up front keeps that failure immediate.

    Checking every enabled component up front also catches a misspelled engine
    name before any inference runs, instead of when the pipeline reaches it.
    """
    checks = (
        ("page_number", check_page_number_core_engine),
        ("page_type", check_page_type_core_engine),
        ("biblio", check_biblio_core_engine),
        ("toc", check_toc_core_engine),
    )
    for category, check in checks:
        component = _engine_pair(pipeline_config, category)
        if component is not None:
            check(component["core"])

    # Only the biblio stage attaches pages to issues and volumes. TOC entries
    # are found per issue or volume, so without it they would have none.
    if (
        _engine_pair(pipeline_config, "toc") is not None
        and _engine_pair(pipeline_config, "biblio") is None
    ):
        raise ValueError(
            "Pipeline toc engine requires the biblio engine, which is the "
            "only stage that attaches pages to issues and volumes"
        )


def _engine_pair(
    pipeline_config: Mapping[str, Any],
    category: str,
) -> Optional[dict[str, Any]]:
    value = pipeline_config.get(category)
    if value is None:
        return None
    category_config = require_config_mapping(
        value,
        f"Pipeline {category} config",
    )
    core = category_config.get("core")
    bind = category_config.get("bind")
    if core is None and bind is None:
        return None
    if core is None or bind is None:
        raise ValueError(
            f"Pipeline {category} config must provide both 'core' and 'bind'"
        )
    return {
        "core": require_config_mapping(core, f"Pipeline {category}.core config"),
        "bind": require_config_mapping(bind, f"Pipeline {category}.bind config"),
    }


def _load_json_file(path: Optional[str]) -> Optional[dict[str, Any]]:
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def load_image_dimensions(
    image_path: str,
) -> Optional[MetakatPageDimensions]:
    try:
        with Image.open(image_path) as image:
            width, height = image.size
        return MetakatPageDimensions(width=width, height=height)
    except (OSError, ValueError) as error:
        logger.warning(
            "Unable to read image dimensions from %s: %s",
            image_path,
            error,
        )
        return None


def load_alto_dimensions(
    alto_path: str,
) -> Optional[MetakatPageDimensions]:
    try:
        tree = ET.parse(alto_path)
        page_element = next(
            (
                element
                for element in tree.getroot().iter()
                if element.tag.rsplit("}", 1)[-1] == "Page"
            ),
            None,
        )
        if page_element is None:
            logger.warning(
                "ALTO Page element is missing from %s",
                alto_path,
            )
            return None
        width = page_element.attrib.get("WIDTH")
        height = page_element.attrib.get("HEIGHT")
        if width is None or height is None:
            logger.warning(
                "ALTO page dimensions are missing from %s",
                alto_path,
            )
            return None
        return MetakatPageDimensions(
            width=float(width),
            height=float(height),
        )
    except (ET.ParseError, OSError, ValueError) as error:
        logger.warning(
            "Unable to read ALTO dimensions from %s: %s",
            alto_path,
            error,
        )
        return None


def warn_about_dimension_mismatch(
    page: MetakatPage,
    image_name: str,
) -> None:
    if page.imageDim is None or page.altoDim is None:
        return
    if page.imageDim == page.altoDim:
        return
    logger.warning(
        "Image and ALTO dimensions differ for page %s: image=%sx%s, "
        "ALTO=%sx%s",
        image_name,
        page.imageDim.width,
        page.imageDim.height,
        page.altoDim.width,
        page.altoDim.height,
    )


def detect_xml_format(xml_path: str) -> str:
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        tag = root.tag
        ns = tag.split('}')[0].strip('{') if '}' in tag else ''

        if root.tag.endswith('alto') or 'alto' in ns.lower():
            return 'ALTO'
        elif root.tag.endswith('PcGts') or 'primaresearch.org/PAGE' in ns:
            return 'PAGE'
        else:
            return 'UNKNOWN'
    except ET.ParseError:
        return 'INVALID_XML'


if __name__ == '__main__':
    main()
