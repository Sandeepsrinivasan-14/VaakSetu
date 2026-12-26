"""Per-language STT base for the app: Tamil can be served by a Tamil-specific Whisper + adapter.

Registry key `stt-ta` (models/stt/ta/vNNN/{adapter, metadata.json}).  It applies only to Tamil audio when the
version asked for is 'active' and `stt-ta` points at a version that is on disk.  An explicit version ('base',
'v008') always means the shared turbo model, and `python scripts/train.py rollback stt-ta base` turns the route
off.  Training, the promotion gates and the evaluation scripts use STTEngine directly and are not affected.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import PeftModel

from ..registry import Registry, model_dir
from .engine import STTEngine

KEY = "stt-ta"


class RoutedSTT:
    def __init__(self):
        self.shared = STTEngine()
        self._tamil: tuple[str, STTEngine] | None = None   # (version, engine)
        self._routing = True
        self._on_gpu = self.shared

    def use(self, version: str | None) -> str:
        self._routing = version in (None, "active")
        return self.shared.use(version)

    def _tamil_version(self) -> str | None:
        version = Registry().active(KEY)
        if version == "base" or not (model_dir(KEY, version) / "adapter" / "adapter_config.json").is_file():
            return None
        return version

    def label(self, lang: str) -> str:
        """Which model answers for `lang` (shown in the UI and stored with corrections)."""
        version = self._tamil_version() if self._routing and lang == "ta" else None
        return f"{KEY} {version}" if version else self.shared.current

    def _activate(self, engine: STTEngine) -> None:
        """4 GB cards cannot hold both models, so the idle one waits in system memory."""
        if engine is self._on_gpu:
            return
        if engine.device == "cuda":
            self._on_gpu.model.to("cpu")
            torch.cuda.empty_cache()
            engine.model.to("cuda")
        self._on_gpu = engine

    def _tamil_engine(self, version: str) -> STTEngine:
        if self._tamil and self._tamil[0] == version:
            return self._tamil[1]
        folder = model_dir(KEY, version)
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        local = meta.get("local_base")          # Path("") counts as a directory, so test for the key first
        base = local if local and Path(local).is_dir() else meta["base_model"]
        if self._on_gpu.device == "cuda":            # make room before loading
            self._on_gpu.model.to("cpu")
            torch.cuda.empty_cache()
        engine = STTEngine(base_model=base)
        # Only one adapter ever runs on this base, so fold it into the weights: decoding is ~2.7x faster.
        engine.model = PeftModel.from_pretrained(engine.model, str(folder / "adapter"), torch_device="cpu").merge_and_unload()
        engine.model.to(engine.device).eval()
        self._tamil, self._on_gpu = (version, engine), engine
        return engine

    def transcribe(self, audios, lang: str, batch_size: int = 16) -> list[str]:
        version = self._tamil_version() if self._routing and lang == "ta" else None
        engine = self._tamil_engine(version) if version else self.shared
        self._activate(engine)
        if engine.device == "cuda":      # a long TTS passage leaves cached blocks; on 4 GB they push decoding into RAM
            torch.cuda.empty_cache()
        return engine.transcribe(audios, lang, min(batch_size, 4) if version else batch_size)
