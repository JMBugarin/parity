"""The first row of a raw file: time, commit, versions and settings."""

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone


def output(*command):
    return subprocess.check_output(command, text=True).strip()


def header(**settings):
    commit = output("git", "rev-parse", "HEAD")
    if output("git", "status", "--porcelain", "--", ":/", ":(top,exclude)docs"):
        commit += "-dirty"
    return {
        "type": "header",
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": commit,
        "go": output("go", "env", "GOVERSION"),
        "python": platform.python_version(),
        "system": platform.platform(terse=True),
        **settings,
    }


if __name__ == "__main__":
    print(json.dumps(header(**dict(arg.split("=", 1) for arg in sys.argv[1:]))))
