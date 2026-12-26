# Research harness (not part of the app): train a TTS variant from base with config overrides and score
# held-out number sentences + a general-speech drift check.  Results are in docs/TECHNICAL.md §8c.
"""Number-reading experiment: python exp.py LANG NAME '{"train": {...}, "slots_per_char": 8}' EXTRA_N"""
import sys, json, copy, tempfile, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import setup_console, load_config; setup_console()
from transformers.utils import logging as L; L.set_verbosity_error()
import librosa, soundfile as sf
from vaaksetu.stt.engine import STTEngine
from vaaksetu.tts.engine import TTSEngine, load_tts
from vaaksetu.tts.train import train_tts
from vaaksetu.eval.metrics import cer
from vaaksetu.text import norm_for_scoring
from vaaksetu.tts.augment import augment_number_corrections
from vaaksetu.data.store import DataStore

lang, name, over, extra = sys.argv[1], sys.argv[2], __import__("ast").literal_eval(sys.argv[3]), int(sys.argv[4])
cfg = copy.deepcopy(load_config("tts"))
for k, v in over.items():
    if isinstance(v, dict): cfg[k].update(v)
    else: cfg[k] = v
store, tts = DataStore(), TTSEngine()
to_row = lambda r: {"text": r["text"], "audio_path": str(store.audio_path(r["audio_sha"]))}
corr = [to_row(r) for r in store.samples("tts", lang=lang, role="correction")]
anch = [to_row(r) for r in store.samples("tts", lang=lang, role="anchor")]
tmp = Path(tempfile.mkdtemp(prefix="exp_"))
seen = {r["text"] for r in corr}
if extra:
    for i, (w, s, _) in enumerate(augment_number_corrections(lang, extra, seed=7, rotate=False)):
        if w in seen: continue
        seen.add(w)
        wav, sr = tts.synthesize(s, lang, "base")
        p = tmp / f"x{i}.wav"; sf.write(p, wav, sr); corr.append({"text": w, "audio_path": str(p)})
anch_n = int(sys.argv[5]) if len(sys.argv) > 5 else 0
if anch_n:
    import re
    pool = [r["text"] for r in store.samples("stt", lang=lang) if not re.search(r"\d|[^\w\s.,?!'\-]", r["text"]) and 15 < len(r["text"]) < 160]
    pool += [s for _, s, _ in augment_number_corrections(lang, 400, seed=11, rotate=False)]
    pool = list(dict.fromkeys(pool))
    random.Random(5).shuffle(pool)
    for i, t in enumerate(pool[:anch_n]):
        wav, sr = tts.synthesize(t, lang, "base")
        p = tmp / f"a{i}.wav"; sf.write(p, wav, sr); anch.append({"text": t, "audio_path": str(p)})
tts.drop(lang)
print(f"[{name}] {len(corr)} corrections, {len(anch)} anchors, over={over}", flush=True)
out = Path(tempfile.gettempdir()) / "vs_exp" / f"{lang}_{name}"
stats = train_tts(lang, corr, anch, out, parent_version="base", cfg=cfg, log=lambda m: print(m, flush=True))
print("train_seconds", stats["train_seconds"], flush=True)

# held-out evaluation (seed 999 sentences, none in the training set)
test = [t for t in augment_number_corrections(lang, 80, seed=999) if t[0] not in seen][:24]
stt = STTEngine(); stt.use("base")
def rt(text, ver):
    w, sr = tts.synthesize(text, lang, ver)
    return stt.transcribe([librosa.resample(w, orig_sr=sr, target_sr=16000)], lang)[0]
refs = [norm_for_scoring(rt(s, "base")) for _, s, _ in test]
tts._cache[(lang, "exp")] = load_tts(lang, "base")        # placeholder, replaced below
import torch
from vaaksetu.tts.tokenization_vaaksetu import VaakSetuVitsTokenizer
from transformers import VitsModel
tok = VaakSetuVitsTokenizer.from_pretrained(str(out)); m = VitsModel.from_pretrained(str(out)).to(tts.device).eval()
tts._cache[(lang, "exp")] = (m, tok)
for ver in ("base", "exp"):
    sc = [cer(r, norm_for_scoring(rt(w, ver))) for r, (w, _, _) in zip(refs, test)]
    print(f"RESULT {lang} {name} {ver} CER={sum(sc)/len(sc):.3f}", flush=True)
# a few audible examples for the log
for w, s, _ in test[:4]:
    print("  ", w, "=>", rt(w, "exp"), flush=True)

# general-speech damage check: same sentences, exp vs base round-trip
from vaaksetu.eval.evaluate import tts_eval_items
gen = [it for it in tts_eval_items(lang) if it["set"] == "general"][:20]
grefs = [norm_for_scoring(rt(it["spoken"], "base")) for it in gen]
for ver in ("base", "exp"):
    sc = [cer(r, norm_for_scoring(rt(it["spoken"], ver))) for r, it in zip(grefs, gen)]
    print(f"GENERAL {lang} {name} {ver} CER={sum(sc)/len(sc):.3f}", flush=True)
