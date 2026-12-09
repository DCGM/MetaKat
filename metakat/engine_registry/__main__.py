"""Command line of the engine registry.

    python -m metakat.engine_registry list
    python -m metakat.engine_registry lock <name> <version> | --all
    python -m metakat.engine_registry build <name> <version> --output-dir DIR [--zip] [--cache-dir DIR] [--link]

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
    build_parser = commands.add_parser("build", help="Build an engine bundle from Hugging Face")
    build_parser.add_argument("name")
    build_parser.add_argument("version")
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
            print(build(args.name, args.version, args.output_dir, registry=registry, cache_dir=args.cache_dir,
                        make_zip=args.zip, link=args.link))
    except (BuildError, ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
