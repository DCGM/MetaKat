"""Validate a release tag and print the version it names, for the release workflow.

The tag is the version: `vMAJOR.MINOR.PATCH` names `MAJOR.MINOR.PATCH`, which the
image carries as APP_VERSION and MetaKat records in its outputs
(metakat/version.py). pyproject.toml's version is a placeholder nothing reads.
"""
import re
import sys

TAG = re.compile(r"v((0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*))")


def check_version(tag: str) -> str:
    match = TAG.fullmatch(tag)
    if match is None:
        raise ValueError(f"A release tag is vMAJOR.MINOR.PATCH without leading zeros, not {tag!r}")
    return match.group(1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check_version.py vMAJOR.MINOR.PATCH")
    try:
        print(check_version(sys.argv[1]))
    except ValueError as error:
        sys.exit(str(error))
