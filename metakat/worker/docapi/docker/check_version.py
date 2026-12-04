"""Validate the single package/release version and print it for build scripts."""
from pathlib import Path
import re
import sys
import tomllib


def check_version(project: Path, tag: str | None = None) -> str:
    version = tomllib.loads(project.read_text())["project"]["version"]
    if not re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", version):
        raise ValueError("Package version must be MAJOR.MINOR.PATCH without a prefix")
    if tag is not None and tag != f"v{version}":
        raise ValueError(f"Release tag must match pyproject.toml: v{version}")
    return version


if __name__ == "__main__":
    try:
        print(check_version(Path("pyproject.toml"), sys.argv[1] if len(sys.argv) > 1 else None))
    except ValueError as error:
        sys.exit(str(error))
