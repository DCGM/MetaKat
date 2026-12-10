"""The MetaKat version: the release tag of the image that runs, or `local`.

A release image is built from a `vMAJOR.MINOR.PATCH` tag, and the build sets
APP_VERSION to `MAJOR.MINOR.PATCH` (metakat/worker/docapi/docker). Anything
else - a local build, a run from a checkout - is `local`. The version
identifies released code; outputs never carry a commit hash.
"""
import os

LOCAL = "local"


def metakat_version() -> str:
    """APP_VERSION when it is set and not empty, otherwise `local`."""
    return os.environ.get("APP_VERSION", "").strip() or LOCAL
