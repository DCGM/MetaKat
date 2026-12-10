"""Reading a batch directory into MetakatIO: one page per image, in the job
order, with the image's and its ALTO's dimensions and the mapping of each page
to its image, ALTO or PAGE XML file.

A MetaKat JSON supplied with the job is the starting point: its pages are
matched to the images through page_to_image_mapping, and the images it does
not cover get new pages. A ProArc package supplied with the job adds its
titles, volumes and issues, read from their MODS (metakat/io/mods), which the
biblio binders then keep with their ids.
"""
import logging
import os
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from typing import Any, List, Optional, Set
from uuid import UUID, uuid4

from natsort import natsorted
from PIL import Image

from metakat.io.metakat_json import load_metakat_io
from metakat.io.mods.inputs.proarc import read_proarc_package
from metakat.io.mods.reader import read_mods_records
from metakat.schemas.base_objects import (
    MetakatIO,
    MetakatPage,
    MetakatPageDimensions,
)

logger = logging.getLogger(__name__)


def init_io(batch_dir: str,
            metakat_data: Optional[Mapping[str, Any]] = None,
            proarc_data: Optional[Any] = None,
            batch_id: UUID = uuid4(),
            ordered_image_filenames: Optional[List] = None,
            allowed_image_extensions: Optional[Set] = None) -> MetakatIO:
    if allowed_image_extensions is None:
        allowed_image_extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}
    if metakat_data is not None:
        metakat_io = load_metakat_io(metakat_data)
    else:
        metakat_io = MetakatIO(batch_id=batch_id)
    if proarc_data is not None:
        _add_catalogue(metakat_io, proarc_data)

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

    return metakat_io



def _add_catalogue(metakat_io: MetakatIO, proarc_data: Any) -> None:
    """Put the titles, volumes and issues of a ProArc package before the elements of `metakat_io`.

    Best effort: a package that cannot be read adds nothing, and the batch runs
    as if none had been supplied. An element the MetaKat JSON already has, by
    id, is the MetaKat JSON's: the package's is left out."""
    records = read_proarc_package(proarc_data)
    if records is None:
        return
    present = {element.id for element in metakat_io.elements}
    elements = []
    for record, element in zip(records, read_mods_records(records)):
        if element.id in present:
            logger.warning("The MetaKat JSON already has %s %s; leaving out the ProArc package's",
                           element.type, element.id)
            continue
        elements.append(element)
        if record.source is not None:
            metakat_io.sources = {**(metakat_io.sources or {}), record.source.id: record.source}
    logger.info("ProArc package read: %s", ", ".join(f"{element.type} {element.id}" for element in elements))
    metakat_io.elements = [*elements, *metakat_io.elements]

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
        "ALTO=%sx%s; detection boxes are scaled to the ALTO to read its words",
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
