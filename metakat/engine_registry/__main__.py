"""Command line of the engine registry.

    python -m metakat.engine_registry list
    python -m metakat.engine_registry lock <name> <version> | --all
    python -m metakat.engine_registry build <name>[@<version>] ... | --all --output-dir DIR [--zip] [--cache-dir DIR] [--link]

A build target without a version is the engine's latest version; --all is the
latest version of every engine. A bundle already in DIR is skipped.

See engines/README.md.
"""
import argparse
import logging
import sys
from pathlib import Path

from metakat.engine_registry.build import BuildError, build, lock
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
            targets = build_targets(registry, args.targets, args.all)
            for name, version in targets:
                if (args.output_dir / f"{name}.{version}").exists():
                    print(f"{name} {version}: already built in {args.output_dir}, skipped")
                    continue
                print(build(name, version, args.output_dir, registry=registry, cache_dir=args.cache_dir,
                            make_zip=args.zip, link=args.link))
    except (BuildError, ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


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
