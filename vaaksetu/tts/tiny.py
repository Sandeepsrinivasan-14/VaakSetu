"""Load Indic Tiny TTS with a direct written-text tokenizer for fine-tuning."""
from __future__ import annotations

import sys
from pathlib import Path

from ..text import nfc


def load_tiny(folder: Path, device: str | None = None, *, direct: bool = True):
    # Each portable checkpoint carries the pinned upstream runtime and its license.
    if not (folder / "indic_tiny_tts" / "__init__.py").is_file():
        raise FileNotFoundError(f"Indic Tiny runtime is missing from {folder}")
    sys.path.insert(0, str(folder))
    try:
        from indic_tiny_tts.infer import TinyTTS
    finally:
        sys.path.pop(0)
    if not direct:
        return TinyTTS(folder, device=device)

    class DirectTinyTTS(TinyTTS):
        def normalize(self, text):
            return " ".join(nfc(text).split())

        def _chunks(self, norm):
            chunks = super()._chunks(norm)
            return chunks or ([norm] if norm else [])

        def _ids(self, chunk):
            slotted = self.config.get("vaaksetu_slots", {})
            vocab = self.tokenizer.id
            ids = []
            for char in chunk:
                ids.extend(slotted.get(char, [vocab.get(f"c:{char}", 1)]))
            if self.tokenizer.add_blank:
                result = [0] * (2 * len(ids) + 1)
                result[1::2] = ids
                return result
            return ids

    return DirectTinyTTS(folder, device=device)
