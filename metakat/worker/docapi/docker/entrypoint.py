"""Read an optional inference secret, then replace this process with the worker."""
import os
from pathlib import Path
import sys


def main():
    if sys.argv[1:] == ["--version"]:
        from metakat.version import metakat_version

        print(f"metakat {metakat_version()} "
              f"({os.environ.get('APP_GIT_COMMIT', 'unknown')}), "
              f"docapi {os.environ.get('DOCAPI_GIT_COMMIT', 'unknown')}")
        return
    key_file = os.environ.get("OPENROUTER_API_KEY_FILE")
    if key_file:
        if os.environ.get("OPENROUTER_API_KEY"):
            sys.exit("Set OPENROUTER_API_KEY_FILE or OPENROUTER_API_KEY, not both")
        try:
            key = "".join(Path(key_file).read_text().split())
        except OSError:
            sys.exit("Cannot read OPENROUTER_API_KEY_FILE")
        if not key:
            sys.exit("OPENROUTER_API_KEY_FILE is empty")
        os.environ["OPENROUTER_API_KEY"] = key
    if not sys.argv[1:]:
        sys.exit("No command supplied")
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
