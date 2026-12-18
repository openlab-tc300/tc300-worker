"""Model files, checked before they are opened.

The published models are Python pickles: opening a tampered one can run code on the volunteer's computer. So the worker
downloads them itself and opens a file only if its SHA-256 is that of the file we tested with.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

WEIGHTS = {   # model name -> (address, SHA-256)
    "orb-v3-conservative-inf-mpa": (
        "https://orbitalmaterials-public-models.s3.us-west-1.amazonaws.com/forcefields/orb-v3/orb-v3-conservative-inf-mpa-20250404.ckpt",
        "bd1840d1488f3cd01d213970d9618a63f971590ad45e5e83bf5404d4b95d216a"),
    "medium-mpa-0": (
        "https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/mace-mpa-0-medium.model",
        "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638"),
    "medium-0b3": (
        "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b3/mace-mp-0b3-medium.model",
        "2f2be696351ac9e94fbe01cdfb6f017679acdbd2db7645209ef55fec9826b012"),
}
FOLDER = Path.home() / ".cache" / "tc300-worker" / "models"


def _sha(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def checked_weights(name: str, folder: Path | None = None) -> str:
    """Path of the model file; downloaded once, refused if it is not the file we tested with."""
    import requests
    url, want = WEIGHTS[name]
    path = Path(folder or FOLDER) / url.rsplit("/", 1)[1]
    if path.exists():
        if _sha(path) == want:
            return str(path)
        path.unlink()          # damaged or changed: fetch it again
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    print(f"downloading the model {name} (once)", flush=True)
    try:
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        if _sha(tmp) != want:
            raise RuntimeError(f"the downloaded model {name} is not the file we tested with; it was not opened. "
                               "Try again later and tell the maintainers if it keeps happening")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return str(path)
