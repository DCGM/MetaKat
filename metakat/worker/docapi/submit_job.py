"""Submit a batch to a MetaKat DocAPI server as one job, and optionally wait for its result.

    python -m metakat.worker.docapi.submit_job BATCH_DIR [--result-dir DIR] [--engine NAME]

BATCH_DIR holds the page images and their ALTO files, either side by side or in
images/ and alto/. A metakat.json (a MetaKat JSON to continue from) and a
packageInfo.json (a ProArc record) in BATCH_DIR, and an --engine-config-override
file, go with the job as its metadata, the envelope the worker reads
(metakat_worker.METADATA_KEYS). The API key is read from --api-key-file or
DOCAPI_API_KEY, never from the command line.
"""
import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

ALTO_SUFFIXES = (".xml", ".alto")


def batch_dirs(batch_dir: Path) -> tuple[Path, Optional[Path]]:
    """The images directory and the ALTO directory (None without ALTO files) of a batch."""
    images = batch_dir / "images" if (batch_dir / "images").is_dir() else batch_dir
    alto = batch_dir / "alto" if (batch_dir / "alto").is_dir() else batch_dir
    has_alto = any(path.suffix.lower() in ALTO_SUFFIXES for path in alto.iterdir() if path.is_file())
    return images, alto if has_alto else None


def metadata(batch_dir: Path, engine_config_override: Optional[Path] = None) -> Optional[dict]:
    """The job's metadata envelope, or None when the batch has nothing to send."""
    envelope = {}
    for key, path in (("metakat_json", batch_dir / "metakat.json"),
                      ("proarc_json", batch_dir / "packageInfo.json"),
                      ("engine_config_override", engine_config_override)):
        if path is not None and path.is_file():
            envelope[key] = json.loads(path.read_text(encoding="utf-8"))
        elif path is not None and key == "engine_config_override":
            raise FileNotFoundError(f"Engine configuration override not found: {path}")
    return envelope or None


def read_key(key_file: Optional[Path]) -> str:
    key = key_file.read_text(encoding="utf-8").strip() if key_file else os.environ.get("DOCAPI_API_KEY", "").strip()
    if not key:
        raise ValueError("No API key: give --api-key-file or set DOCAPI_API_KEY")
    return key


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("batch_dir", type=Path, help="Page images and ALTO files, flat or in images/ and alto/")
    parser.add_argument("--result-dir", type=Path,
                        help="Wait for the job and download its result here; without it, only submit")
    parser.add_argument("--engine", help="The engine to run (default: the server's default engine)")
    parser.add_argument("--engine-config-override", type=Path,
                        help="A JSON file with changes to the engine's configuration for this job")
    parser.add_argument("--api-url", default=os.environ.get("DOCAPI_URL"),
                        help="The DocAPI server, e.g. https://metakat.smart.lib.cas.cz (default: DOCAPI_URL)")
    parser.add_argument("--api-key-file", type=Path, help="A file holding your DocAPI API key (default: DOCAPI_API_KEY)")
    parser.add_argument("--polling-interval", type=float, default=5.0, help="Seconds between result checks")
    args = parser.parse_args(argv)
    if not args.api_url:
        parser.error("give --api-url or set DOCAPI_URL")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from doc_api.connector import Connector
    from doc_client.dummy_client import DummyClient

    try:
        images, alto = batch_dirs(args.batch_dir)
        envelope = metadata(args.batch_dir, args.engine_config_override)
        client = DummyClient(api_url=args.api_url, connector=Connector(api_key=read_key(args.api_key_file)),
                             polling_interval=args.polling_interval)
    except (OSError, ValueError) as error:
        print(f"submit_job: {error}", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as directory:
        meta_file = None
        if envelope is not None:
            meta_file = Path(directory) / "meta.json"
            meta_file.write_text(json.dumps(envelope), encoding="utf-8")
        job = client.run_job_pipeline(
            images_dir=str(images), result_dir=str(args.result_dir) if args.result_dir else None,
            alto_dir=str(alto) if alto else None, page_xml_dir=None,
            meta_file=str(meta_file) if meta_file else None, engine_name=args.engine)
    if not job:
        return 1
    print(job.id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
