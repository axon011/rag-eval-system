"""Download BEIR SciFact into eval/data/ and verify it against a pinned checksum.

The dataset is not committed. SciFact (Wadden et al., 2020) is CC BY-NC 2.0;
the BEIR copy is the one used by the BEIR paper (Thakur et al., 2021).

    python -m eval.download_scifact

Set EVAL_DATA_DIR to put the data somewhere else.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
# sha256 measured on download; the md5 is the one BEIR publishes for this file.
SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
MD5 = "5f7d1de60b170fc8027bb7898e2efca1"
DATASET_VERSION = f"beir-scifact sha256:{SHA256[:12]}"

DATA_DIR = Path(os.getenv("EVAL_DATA_DIR", Path(__file__).parent / "data"))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dataset_dir(data_dir: Path = DATA_DIR) -> Path:
    return data_dir / "scifact"


def ensure_scifact(data_dir: Path = DATA_DIR) -> Path:
    """Return the extracted dataset directory, downloading it if needed."""
    target = dataset_dir(data_dir)
    if (target / "corpus.jsonl").exists() and (target / "qrels" / "test.tsv").exists():
        return target

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "scifact.zip"
    if not zip_path.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, zip_path)

    got = sha256_of(zip_path)
    if got != SHA256:
        zip_path.unlink()
        raise RuntimeError(f"checksum mismatch for scifact.zip: got {got}, want {SHA256}")

    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            # Refuse paths that would escape data_dir.
            if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                raise RuntimeError(f"unsafe path in archive: {name}")
        zf.extractall(data_dir)
    return target


def main() -> int:
    path = ensure_scifact()
    print(f"SciFact ready at {path} ({DATASET_VERSION})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
