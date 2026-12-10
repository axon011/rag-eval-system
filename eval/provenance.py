"""What every committed result file records about how it was made."""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["rank-bm25", "qdrant-client", "sentence-transformers", "torch", "numpy", "langchain-community"]


def _git(*args: str) -> Optional[str]:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def provenance(command: str, **extra) -> Dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "command": command,
        "git_commit": _git("rev-parse", "HEAD"),
        # Uncommitted changes to tracked files when the run started.
        "git_dirty": bool(dirty) if dirty is not None else None,
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.machine()}",
        "packages": versions,
        **extra,
    }
