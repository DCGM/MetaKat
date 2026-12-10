"""Check that an image's outputs record the version it was built as. Runs inside the image:

    docker run --rm -i --network none IMAGE python - VERSION < check_outputs.py

No models and no network: a run of the pipeline without stages on a generated
page gives the MetaKat JSON, which names the MetaKat that wrote it; a value
credited to that run gives a MODS record whose provenance names it as the
value's source. Both must report VERSION.
"""
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import uuid4

from PIL import Image

from metakat.io.mods.writer import PROVENANCE_NS, export_mods
from metakat.process_batch import process_batch
from metakat.schemas.base_objects import (
    HierarchyType, MetakatApplication, MetakatIO, MetakatPage, MetakatVolume, Value, credit_run,
)
from metakat.version import metakat_version


def main(expected: str) -> None:
    assert metakat_version() == expected, f"APP_VERSION gives {metakat_version()!r}, expected {expected!r}"
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)

        # The MetaKat JSON of a run.
        batch = directory / "batch"
        batch.mkdir()
        Image.new("RGB", (200, 300), "white").save(batch / "page_0001.jpg")
        output = directory / "metakat.json"
        process_batch(batch_dir=str(batch), engine_config={}, output_metakat_json=str(output))
        recorded = json.loads(output.read_text(encoding="utf-8"))["application"]
        assert recorded == {"name": "MetaKat", "version": expected}, f"MetaKat JSON application: {recorded}"

        # The MODS provenance of a value the run produced.
        page = MetakatPage(id=uuid4(), batch_id=uuid4(), batch_index=0, pageIndex=1)
        volume = MetakatVolume(id=uuid4(), hierarchy=HierarchyType.MONOGRAPH,
                               title=[Value(text="Title", confidence=0.9, id=uuid4())])
        page.parent_id = volume.id
        metakat_io = MetakatIO(batch_id=page.batch_id, application=MetakatApplication(), elements=[volume, page])
        assert credit_run(metakat_io) == 1
        export_mods(metakat_io, directory / "mods")
        record = ET.parse(directory / "mods" / f"{volume.id}.xml")
        sources = [source.attrib for source in record.iter(f"{{{PROVENANCE_NS}}}source")
                   if source.get("role") == "application"]
        assert sources and all(source.get("name") == "MetaKat" and source.get("version") == expected
                               for source in sources), f"MODS provenance sources: {sources}"
    print(f"Outputs record MetaKat {expected}: MetaKat JSON and MODS provenance")


if __name__ == "__main__":
    main(sys.argv[1])
