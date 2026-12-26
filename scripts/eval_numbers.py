"""Held-out number-reading check: round-trip CER (base Whisper judge) of synthetic number sentences
that were never trained on, for each TTS version.

  python scripts/eval_numbers.py ta base,v005,v007
"""
import sys, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import setup_console; setup_console()
from transformers.utils import logging as L; L.set_verbosity_error()
import librosa
from vaaksetu.stt.engine import STTEngine
from vaaksetu.tts.engine import TTSEngine
from vaaksetu.eval.metrics import cer
from vaaksetu.text import norm_for_scoring
from vaaksetu.tts.augment import augment_number_corrections
from vaaksetu.data.store import DataStore
lang = sys.argv[1]; vers = sys.argv[2].split(",")
trained = {r["text"] for r in DataStore().recent(2000)} if hasattr(DataStore(), "recent") else set()
tr = augment_number_corrections(lang, 60, seed=999)
tr = [t for t in tr if t[0] not in trained][:24]
stt = STTEngine(); stt.use("base"); tts = TTSEngine()
def tx(text, ver):
    w, sr = tts.synthesize(text, lang, ver)
    return stt.transcribe([librosa.resample(w, orig_sr=sr, target_sr=16000)], lang)[0]
refs = [norm_for_scoring(tx(s, "base")) for _, s, _ in tr]
for v in vers:
    sc = [cer(r, norm_for_scoring(tx(w, v))) for r, (w, _, _) in zip(refs, tr)]
    print("BIG", lang, v, "n=%d" % len(sc), "CER=%.3f" % (sum(sc)/len(sc)), flush=True)
    tts.drop(lang)
