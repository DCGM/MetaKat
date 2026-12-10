"""Command line of the engine registry.

    python -m metakat.engine_registry list
    python -m metakat.engine_registry lock <name> <version> | --all
    python -m metakat.engine_registry build <name>[@<version>] ... | --all --output-dir DIR [--zip] [--cache-dir DIR] [--link]
        [--upload --docapi-url URL [--docapi-api-key-file FILE] [--activate] [--cleanup]]

A build target without a version is the engine's latest version; --all is the
latest version of every engine. A bundle already in DIR is not built again.

--upload publishes each bundle to DocAPI right after it is built, one engine at
a time: created inactive (--activate activates it), its ZIP uploaded. A version
DocAPI has with its files is skipped before anything is downloaded. --cleanup
then deletes the bundle and its ZIP, so only one engine is on disk at a time;
also when the engine fails, as it is built again quickly from the cache.

The run stops at the first engine that fails (--keep-going goes on with the
others) and ends with what was done, what failed and what was not started.
A run can be repeated: it does only what is missing.
The management key is read from --docapi-api-key-file or DOCAPI_API_KEY.

See engines/README.md.
"""
import argparse
import logging
import sys
from pathlib import Path

import os
import shutil

from metakat.engine_registry.build import BuildError, build, checked, lock, zip_bundle
from metakat.engine_registry.docapi import UPLOADED, DocAPI, PublishError, publish, read_api_key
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
                              help="Delete each bundle and its ZIP once uploaded, or when it fails (needs --upload)")
    build_parser.add_argument("--keep-going", action="store_true",
                              help="Go on with the other engines after one fails")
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
        else:
            if args.all == bool(args.targets):
                parser.error("build takes either engines (NAME or NAME@VERSION) or --all")
            if (args.cleanup or args.activate) and not args.upload:
                parser.error("--cleanup and --activate need --upload")
            docapi = DocAPI(args.docapi_url, read_api_key(args.docapi_api_key_file)) if args.upload else None
            return build_all(registry, build_targets(registry, args.targets, args.all), args, docapi)
    except (BuildError, PublishError, ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _docapi_arguments(parser) -> None:
    parser.add_argument("--docapi-url", default=os.environ.get("DOCAPI_URL"),
                        help="The DocAPI instance, e.g. https://metakat.smart.lib.cas.cz (default: DOCAPI_URL)")
    parser.add_argument("--docapi-api-key-file", type=Path,
                        help="A file holding the DocAPI management API key (default: DOCAPI_API_KEY)")


FAILURES = (BuildError, PublishError, ValueError, OSError)


def build_all(registry: Registry, targets, args, docapi=None) -> int:
    """Process each target; stop at the first failure unless args.keep_going. Prints a summary
    when more than one engine was asked for or one failed; returns the exit code."""
    done, failed = [], []
    for index, (name, version) in enumerate(targets):
        try:
            result = process(registry, name, version, args, docapi)
        except FAILURES as error:
            failed.append((name, version, error))
            print(f"{name} {version}: FAILED: {error}", file=sys.stderr)
            if not args.keep_going:
                not_started = targets[index + 1:]
                break
            continue
        done.append((name, version))
        print(f"{name} {version}: {result}")
    else:
        not_started = []
    if len(targets) > 1 or failed:
        print(f"\n{len(done)} done, {len(failed)} failed, {len(not_started)} not started")
        for name, version, error in failed:
            print(f"  failed: {name} {version}: {error}")
        for name, version in not_started:
            print(f"  not started: {name} {version}")
        if failed:
            print("Run the same command again: it does only what is missing.")
    return 1 if failed else 0


def process(registry: Registry, name: str, version: str, args, docapi=None) -> str:
    """Build `name version` (unless built), and with `docapi` upload it and, with
    args.cleanup, delete it again. Returns what was done."""
    output_dir = args.output_dir
    bundle = output_dir / f"{name}.{version}"
    archive = output_dir / f"{name}.{version}.zip"
    if docapi is not None:
        resolved = checked(registry, name, version)
        descriptor = resolved.descriptor()
        if docapi.state(descriptor) == UPLOADED:
            # Never built again: activating it needs nothing from the bundle.
            done = "already in DocAPI with its files, not built"
            if args.activate:
                activated = docapi.activate(descriptor["name"], descriptor["version"])
                done += "; activated" if activated else "; already active"
            return done
    done = []
    try:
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
    except BaseException:
        if args.cleanup:
            # A failed engine must not keep its gigabytes either: the next run builds it again.
            _remove(output_dir, name, version)
        raise
    if args.cleanup:
        _remove(output_dir, name, version)
        done.append("bundle and ZIP deleted")
    return "; ".join(done)


def _remove(output_dir: Path, name: str, version: str) -> None:
    """Delete the bundle of `name version`, its ZIP and an unfinished build; keep the records."""
    for directory in (output_dir / f"{name}.{version}", output_dir / f".{name}.{version}.partial"):
        shutil.rmtree(directory, ignore_errors=True)
    (output_dir / f"{name}.{version}.zip").unlink(missing_ok=True)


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
