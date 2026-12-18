"""Local identity file: keeps the worker's anonymous uid + refresh token between runs."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def default_path() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "tc300-worker" / "config.json"


class Config:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else default_path()
        self.data: dict = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def profile(self, name: str) -> dict:
        return self.data.setdefault("profiles", {}).setdefault(name, {})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        if sys.platform != "win32":
            os.chmod(self.path, 0o600)
