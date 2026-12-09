from pathlib import Path

from PIL import Image

from metakat.io.batch import init_io
from uuid import uuid4

from metakat.schemas.base_objects import MetakatIO, MetakatPage, MetakatPageDimensions, MetakatVolume


def _write_alto(path: Path, width: int, height: int) -> None:
    path.write_text(
        f'''<alto xmlns="http://www.loc.gov/standards/alto/ns-v2#">
  <Layout>
    <Page ID="page" WIDTH="{width}" HEIGHT="{height}"/>
  </Layout>
</alto>
''',
        encoding="utf-8",
    )


def test_init_io_loads_image_and_alto_dimensions(tmp_path):
    Image.new("RGB", (320, 480)).save(tmp_path / "page.jpg")
    _write_alto(tmp_path / "page.xml", 320, 480)

    metakat_io = init_io(
        str(tmp_path),
        ordered_image_filenames=["page.jpg"],
    )

    page = next(
        element
        for element in metakat_io.elements
        if isinstance(element, MetakatPage)
    )
    assert page.imageDim == MetakatPageDimensions(width=320, height=480)
    assert page.altoDim == MetakatPageDimensions(width=320, height=480)
    serialized_page = page.model_dump(mode="json")
    assert serialized_page["imageDim"] == {"width": 320.0, "height": 480.0}
    assert serialized_page["altoDim"] == {"width": 320.0, "height": 480.0}


def test_init_io_refreshes_dimensions_on_existing_pages(tmp_path):
    Image.new("RGB", (640, 960)).save(tmp_path / "page.jpg")
    _write_alto(tmp_path / "page.xml", 640, 960)

    initial = init_io(
        str(tmp_path),
        ordered_image_filenames=["page.jpg"],
    )
    page = next(
        element
        for element in initial.elements
        if isinstance(element, MetakatPage)
    )
    page_id = page.id
    page.imageDim = MetakatPageDimensions(width=1, height=1)
    page.altoDim = MetakatPageDimensions(width=1, height=1)
    input_json = tmp_path / "input.json"
    input_json.write_text(initial.model_dump_json(), encoding="utf-8")

    refreshed = init_io(
        str(tmp_path),
        metakat_data=initial.model_dump(mode="json"),
        ordered_image_filenames=["page.jpg"],
    )

    refreshed_page = next(
        element
        for element in refreshed.elements
        if isinstance(element, MetakatPage)
    )
    assert refreshed_page.id == page_id
    assert refreshed_page.imageDim == MetakatPageDimensions(width=640, height=960)
    assert refreshed_page.altoDim == MetakatPageDimensions(width=640, height=960)


_TITLE = ('<mods:mods xmlns:mods="http://www.loc.gov/mods/v3"><mods:titleInfo><mods:title>Kytice</mods:title>'
          '</mods:titleInfo></mods:mods>')


def _package(*pids):
    return {"type": "monograph", "objects": [{"pid": f"uuid:{pid}", "model": "volume", "metadata": _TITLE}
                                             for pid in pids]}


def test_init_io_puts_a_proarc_package_first_with_its_ids_and_sources(tmp_path):
    Image.new("RGB", (32, 48)).save(tmp_path / "page.jpg")
    first, second = uuid4(), uuid4()

    metakat_io = init_io(str(tmp_path), proarc_data=_package(first, second), ordered_image_filenames=["page.jpg"])

    volumes = [element for element in metakat_io.elements if isinstance(element, MetakatVolume)]
    assert [volume.id for volume in volumes] == [first, second]
    assert isinstance(metakat_io.elements[2], MetakatPage)
    [title] = volumes[0].title
    source = metakat_io.sources[title.source]
    assert (title.text, title.annotated, title.confidence) == ("Kytice", True, None)
    assert (source.role, source.name, source.identifier) == ("catalogue", "ProArc", f"uuid:{first}")


def test_init_io_keeps_the_metakat_jsons_element_over_the_packages(tmp_path, caplog):
    Image.new("RGB", (32, 48)).save(tmp_path / "page.jpg")
    known = MetakatVolume(id=uuid4(), hierarchy="monograph")
    metakat_data = MetakatIO(batch_id=uuid4(), elements=[known]).model_dump(mode="json")

    metakat_io = init_io(str(tmp_path), metakat_data=metakat_data, proarc_data=_package(known.id, uuid4()),
                         ordered_image_filenames=["page.jpg"])

    volumes = [element for element in metakat_io.elements if isinstance(element, MetakatVolume)]
    assert [volume.id for volume in volumes].count(known.id) == 1 and len(volumes) == 2
    assert next(v for v in volumes if v.id == known.id).title is None
    assert len(metakat_io.sources) == 1 and "already has" in caplog.text


def test_init_io_runs_without_a_package_it_cannot_read(tmp_path):
    Image.new("RGB", (32, 48)).save(tmp_path / "page.jpg")

    metakat_io = init_io(str(tmp_path), proarc_data={"type": "monograph", "objects": [{"pid": "x"}]},
                         ordered_image_filenames=["page.jpg"])

    assert [type(element) for element in metakat_io.elements] == [MetakatPage]
    assert metakat_io.sources is None
