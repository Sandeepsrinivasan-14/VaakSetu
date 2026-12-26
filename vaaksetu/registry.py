"""Model registry: versioned model/adapter directories + an `active` pointer.

models/registry.json
models/stt/v001/{adapter/, processor/, metadata.json}
models/tts/ta/v001/{model files, tokenizer files, metadata.json}
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .config import MODELS_DIR

REGISTRY_FILE = MODELS_DIR / "registry.json"


def model_dir(model_key: str, version: str) -> Path:
    if model_key == "stt":
        return MODELS_DIR / "stt" / version
    modality, lang = model_key.split("-", 1)
    return MODELS_DIR / modality / lang / version


class Registry:
    """File-backed registry.  Every handle re-reads the file before it answers or mutates, and
    mutations take a lock file, so a long-lived handle (a training run) and short-lived ones (UI
    clicks, rollbacks) can not overwrite each other's versions with a stale copy."""

    def __init__(self, path: Path = REGISTRY_FILE):
        self.path = Path(path)
        self.data: dict = {}
        self._refresh()

    def _refresh(self) -> None:
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def _save(self) -> None:
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        for attempt in range(50):               # Windows refuses to replace a file another process is reading
            try:
                tmp.replace(self.path)
                return
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.05)

    @contextmanager
    def _locked(self):
        lock = self.path.with_suffix(".lock")
        for attempt in range(600):
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                break
            except FileExistsError:
                try:                            # a crashed writer must not block everyone forever
                    if time.time() - lock.stat().st_mtime > 30:
                        lock.unlink()
                except OSError:
                    pass
                time.sleep(0.05)
        else:
            raise TimeoutError(f"registry is locked: {lock}")
        try:
            self._refresh()
            yield
            self._save()
        finally:
            try:
                lock.unlink()
            except OSError:
                pass

    def _entry(self, key: str) -> dict:
        return self.data.setdefault(key, {"active": "base", "versions": {}})

    def versions(self, key: str) -> dict:
        self._refresh()
        return self._entry(key)["versions"]

    def active(self, key: str) -> str:
        self._refresh()
        return self._entry(key)["active"]

    def next_version(self, key: str) -> str:
        return f"v{len(self.versions(key)) + 1:03d}"

    def register(self, key: str, version: str, meta: dict) -> None:
        meta = {**meta, "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with self._locked():
            self._entry(key)["versions"][version] = meta

    def update(self, key: str, version: str, **fields) -> None:
        with self._locked():
            self._entry(key)["versions"][version].update(fields)

    def promote(self, key: str, version: str) -> None:
        with self._locked():
            if version != "base" and version not in self._entry(key)["versions"]:
                raise KeyError(f"{key}:{version} not registered")
            self._entry(key)["active"] = version

    rollback = promote
