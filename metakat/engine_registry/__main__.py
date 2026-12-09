"""Command line of the engine registry.

    python -m metakat.engine_registry list
    python -m metakat.engine_registry lock <name> <version> | --all
    python -m metakat.engine_registry update [<name>[@<version>] ...] --docapi-url URL [--docapi-api-key-file FILE]
    python -m metakat.engine_registry build <name>[@<version>] ... | --all --output-dir DIR [--zip] [--cache-dir DIR] [--link]
        [--upload --docapi-url URL [--docapi-api-key-file FILE] [--activate] [--cleanup]]

A build target without a version is the engine's latest version; --all is the
latest version of every engine. A bundle already in DIR is not built again.

--upload publishes each bundle to DocAPI right after it is built, one engine at
a time: created inactive (--activate activates it), its ZIP uploaded. A version
DocAPI has with its files is skipped before anything is downloaded. --cleanup
then deletes the bundle and its ZIP, so only one engine is on disk at a time.
The management key is read from --docapi-api-key-file or DOCAPI_API_KEY.

update applies a config change that keeps a version's files: it relocks the
version's description and definition and patches them in DocAPI, which is
what a worker runs. NAME is the engine's latest version, as for build; without
engines it checks every registered version. One DocAPI does not have is skipped.

See engines/README.md.
"""
import argparse
import logging
import sys
from pathlib import Path

import os
import shutil

from metakat.engine_registry.build import BuildError, build, checked, lock, zip_bundle
from metakat.engine_registry.docapi import UPLOADED, DocAPI, PublishError, publish, read_api_key, update
from metakat.engine_registry.registry import Registry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m metakat.engine_registry", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List every registered engine version and whether it is locked")
    lock_parser = commands.add_parser("lock", help="Lock an engine version: record what it resolves to")
    lock_parser.add_argument("name", nargs="?")
    lock_parser.add_argument("version", nargs="?")
    lock_parser.add_argument("--all", action="store_true", help="Lock every version not locked yet")
    update_parser = commands.add_parser("update", help="Apply config changes to the versions DocAPI has")
    update_parser.add_argument("targets", nargs="*", metavar="NAME[@VERSION]",
                               help="An engine, at its latest version unless one is given "
                                    "(default: every version of every engine)")
    _docapi_arguments(update_parser)
    build_parser = commands.add_parser("build", help="Build engine bundles from Hugging Face")
    build_parser.add_argument("targets", nargs="*", metavar="NAME[@VERSION]",
                              help="An engine, at its latest version unless one is given")
    build_parser.add_argument("--all", action="store_true", help="The latest version of every engine")
    build_parser.add_argument("--output-dir", type=Path, required=True)
    build_parser.add_argument("--zip", action="store_true", help="Also write <name>.<version>.zip")
    build_parser.add_argument("--cache-dir", type=Path, help="Hugging Face cache directory")
    build_parser.add_argument("--link", action="store_true",
                              help="Hard-link files from the cache instead of copying them, when possible")
    build_parser.add_argument("--upload", action="store_true",
                              help="Publish each bundle to DocAPI after building it (implies --zip)")
    _docapi_arguments(build_parser)
    build_parser.add_argument("--activate", action="store_true",
                              help="Activate each uploaded version, which deactivates the other versions of its name")
    build_parser.add_argument("--cleanup", action="store_true",
                              help="Delete each bundle and its ZIP once uploaded (needs --upload)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    registry = Registry()
    try:
        if args.command == "list":
            for name, version in registry.versions():
                print(f"{name} {version}{'' if registry.read_lock(name, version) else ' (not locked)'}")
        elif args.command == "lock":
            if args.all == bool(args.name):
                parser.error("lock takes either <name> <version> or --all")
            targets = registry.versions() if args.all else [(args.name, args.version)]
            for name, version in targets:
                print(lock(registry, name, version))
        elif args.command == "update":
            docapi = DocAPI(args.docapi_url, read_api_key(args.docapi_api_key_file))
            for name, version in update_targets(registry, args.targets):
                lock(registry, name, version, update_config=True)
                print(f"{name} {version}: {update(docapi, checked(registry, name, version))}")
        else:
            if args.all == bool(args.targets):
                parser.error("build takes either engines (NAME or NAME@VERSION) or --all")
            if (args.cleanup or args.activate) and not args.upload:
                parser.error("--cleanup and --activate need --upload")
            docapi = DocAPI(args.docapi_url, read_api_key(args.docapi_api_key_file)) if args.upload else None
            for name, version in build_targets(registry, args.targets, args.all):
                print(f"{name} {version}: {process(registry, name, version, args, docapi)}")
    except (BuildError, PublishError, ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _docapi_arguments(parser) -> None:
    parser.add_argument("--docapi-url", default=os.environ.get("DOCAPI_URL"),
                        help="The DocAPI instance, e.g. https://metakat.smart.lib.cas.cz (default: DOCAPI_URL)")
    parser.add_argument("--docapi-api-key-file", type=Path,
                        help="A file holding the DocAPI management API key (default: DOCAPI_API_KEY)")


def update_targets(registry: Registry, targets) -> list:
    """(name, version) to update: the targets as build takes them (NAME is its latest
    version), or every registered version without targets."""
    return build_targets(registry, targets, False) if targets else registry.versions()


def process(registry: Registry, name: str, version: str, args, docapi=None) -> str:
    """Build `name version` (unless built), and with `docapi` upload it and, with
    args.cleanup, delete it again. Returns what was done."""
    output_dir = args.output_dir
    bundle = output_dir / f"{name}.{version}"
    archive = output_dir / f"{name}.{version}.zip"
    if docapi is not None:
        resolved = checked(registry, name, version)
        if docapi.state(resolved.descriptor()) == UPLOADED and not args.activate:
            return "already in DocAPI with its files, skipped"
    done = []
    if bundle.exists():
        done.append(f"already built in {output_dir}")
        if (args.zip or docapi is not None) and not archive.exists():
            zip_bundle(bundle, archive)
    else:
        build(name, version, output_dir, registry=registry, cache_dir=args.cache_dir,
              make_zip=args.zip or docapi is not None, link=args.link)
        done.append(f"built in {bundle}")
    if docapi is not None:
        done.append(publish(docapi, resolved, archive, activate=args.activate))
        if args.cleanup:
            shutil.rmtree(bundle)
            archive.unlink()
            done.append("bundle and ZIP deleted")
    return "; ".join(done)


def build_targets(registry: Registry, targets, build_all: bool) -> list:
    """(name, version) of each target: NAME is its latest version, NAME@VERSION that one."""
    if build_all:
        targets = sorted({name for name, _ in registry.versions()})
    resolved = []
    for target in targets:
        name, _, version = target.partition("@")
        version = version or registry.latest(name)
        if (name, version) not in registry.versions():
            raise ValueError(f"{name} {version} is not registered")
        if (name, version) not in resolved:
            resolved.append((name, version))
    return resolved


if __name__ == "__main__":
    sys.exit(main())
