"""MMS-TTS (VITS) inference for base and fine-tuned versions."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import VitsConfig, VitsModel

from ..config import LANGS, RESULTS_DIR, ROOT, load_config
from ..registry import Registry, model_dir
from ..text import nfc
from . import tokenization_vaaksetu
from .tokenization_vaaksetu import VaakSetuVitsTokenizer


def load_tts(lang: str, version: str = "base", device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    src = LANGS[lang]["mms"] if version == "base" else str(model_dir(f"tts-{lang}", version))
    tok = VaakSetuVitsTokenizer.from_pretrained(src)
    overlay = Path(src) / "overlay.safetensors"
    if version != "base" and overlay.is_file():
        from safetensors.torch import load_file

        base_revision = json.loads((overlay.parent / "base-checkpoint.json").read_text(encoding="utf-8"))["revision"]
        weights = VitsModel.from_pretrained(LANGS[lang]["mms"], revision=base_revision, dtype=torch.float32).state_dict()
        weights.update(load_file(overlay))
        model = VitsModel(VitsConfig.from_pretrained(src))
        model.load_state_dict(weights, strict=True)
    else:
        model = VitsModel.from_pretrained(src)
    return model.to(device).eval(), tok


def save_tts(model, tok, out_dir: Path) -> None:
    """Save weights + tokenizer + the tokenizer class, loadable anywhere with
    VitsModel.from_pretrained / AutoTokenizer.from_pretrained(trust_remote_code=True)."""
    out_dir = Path(out_dir)
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    shutil.copy(tokenization_vaaksetu.__file__, out_dir / "tokenization_vaaksetu.py")
    cfg_path = out_dir / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["char_slots"] = tok.char_slots
    cfg["tokenizer_class"] = "VaakSetuVitsTokenizer"
    cfg["auto_map"] = {"AutoTokenizer": ["tokenization_vaaksetu.VaakSetuVitsTokenizer", None]}
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


class TTSEngine:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cfg = load_config("tts")["inference"]
        self._cache: dict[tuple[str, str], tuple] = {}
        # The Tamil pronunciation adapter is part of the real inference path.  It
        # converts learned written-field pronunciations (dates, codes, currency,
        # symbols) before the acoustic MMS model sees the text.
        self._pronunciation = None
        self._symbol_pronunciation = None
        self._amount_models: dict = {}
        configured = self.cfg.get("pronunciation_checkpoint")
        pronunciation_dir = ROOT / configured if configured else None
        if pronunciation_dir is None or not pronunciation_dir.is_dir():
            pronunciation_dir = RESULTS_DIR / "exp" / "tiny-ta-fleet" / "pronunciation-demo"
        if pronunciation_dir.exists():
            try:
                from .pronunciation import PronunciationModel
                self._pronunciation = PronunciationModel.load(pronunciation_dir, device="cpu")
            except Exception:
                # A missing optional adapter must never prevent ordinary TTS.
                self._pronunciation = None
        symbol_configured = self.cfg.get("symbol_pronunciation_checkpoint")
        # Weights are not stored in git, so a checkout may hold only the folder.
        if symbol_configured and (ROOT / symbol_configured / "pronunciation.safetensors").is_file():
            from .pronunciation import PronunciationModel
            self._symbol_pronunciation = PronunciationModel.load(ROOT / symbol_configured, device="cpu")

    def resolve(self, lang: str, version: str | None) -> str:
        if version in (None, "active"):
            return Registry().active(f"tts-{lang}")
        return version

    def get(self, lang: str, version: str | None = "active"):
        version = self.resolve(lang, version)
        key = (lang, version)
        if key not in self._cache:
            self._cache[key] = load_tts(lang, version, self.device)
        return self._cache[key]

    def _amounts(self, lang: str):
        """The rupee-amount checkpoint for `lang`, loaded on first use; None when not configured."""
        if lang not in self._amount_models:
            configured = self.cfg.get(f"{lang}_amount_pronunciation_checkpoint")
            model = None
            if configured and (ROOT / configured / "pronunciation.safetensors").is_file():
                from .pronunciation import PronunciationModel
                model = PronunciationModel.load(ROOT / configured, device="cpu")
            self._amount_models[lang] = model
        return self._amount_models[lang]

    def drop(self, lang: str | None = None) -> None:
        for k in [k for k in self._cache if lang is None or k[0] == lang]:
            del self._cache[k]
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def prepare_text(self, text: str, lang: str) -> str:
        if lang == "ta":
            # The focused neural checkpoint reads symbols that the acoustic
            # tokenizer cannot represent. Keep the original field model for
            # numbers, codes and Latin words so their readings do not regress.
            if self._symbol_pronunciation is not None:
                text = re.sub(r"\u0b83\u0baa|\+(?!\d)", lambda m: self._symbol_pronunciation.pronounce_field(m.group()), text)
            if self._pronunciation is not None:
                text = self._pronunciation.normalize(text)
            # Latin words can produce a borrowed-sound symbol after conversion.
            if self._symbol_pronunciation is not None:
                text = re.sub(r"\u0b83\u0baa", lambda m: self._symbol_pronunciation.pronounce_field(m.group()), text)
        elif (amounts := self._amounts(lang)) is not None:
            text = amounts.read_amounts(text)
        return nfc(text)

    @torch.inference_mode()
    def synthesize(self, text: str, lang: str, version: str | None = "active",
                   seed: int | None = None) -> tuple[np.ndarray, int]:
        limit = self.cfg.get("max_chars")
        if limit and len(text) > limit:
            raise ValueError(f"text is {len(text)} characters; the limit is {limit}. Split it into shorter passages.")
        chunk_limit = self.cfg.get("chunk_chars", 0)
        if lang == "ta" and chunk_limit and len(text) > chunk_limit:
            chunks = []
            for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
                current = ""
                for word in sentence.split():
                    proposed = f"{current} {word}" if current else word
                    if current and len(proposed) > chunk_limit:
                        chunks.append(current)
                        current = word
                    else:
                        current = proposed
                if current:
                    chunks.append(current)
            if len(chunks) > 1:
                rendered = [self.synthesize(chunk, lang, version, seed) for chunk in chunks]
                sr = rendered[0][1]
                pause = np.zeros(int(0.25 * sr), dtype=np.float32)
                return np.concatenate([piece for i, (wave, _) in enumerate(rendered)
                                       for piece in ((pause,) if i else ()) + (wave,)]), sr
        model, tok = self.get(lang, version)
        model.noise_scale = self.cfg["noise_scale"]
        model.noise_scale_duration = self.cfg["noise_scale_duration"]
        inputs = tok(self.prepare_text(text, lang), return_tensors="pt").to(self.device)
        sr = model.config.sampling_rate
        if inputs["input_ids"].shape[-1] <= 1:          # nothing speakable survived tokenisation
            return np.zeros(int(0.3 * sr), dtype=np.float32), sr
        torch.manual_seed(self.cfg["seed"] if seed is None else seed)
        wav = model(**inputs).waveform[0].float().cpu().numpy()
        return wav, sr
