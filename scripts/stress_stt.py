"""STT stress test: the same clips under realistic degradations, for several models.

  python scripts/stress_stt.py SETNAME MODEL[,MODEL...] [--langs en,hi,ta] [--conds clean,noise10,...]

SETNAME  seed  = held-out synthetic clips (round1_test, round2_test, general)
         real  = real human read speech (data/real_fleurs, see scripts/fetch_fleurs.py)
MODEL    base | v006 | ...  (project versions)   or   hf:DIR::NAME   (any HF Whisper checkpoint)
Writes results/stress/stt_<SET>_<MODEL>_<COND>_<lang>.json (resumable: finished files are skipped).
Perturbations are applied to the *audio* only; decoding is identical for every model.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import scipy.signal as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, setup_console  # noqa: E402

setup_console()
SR = 16000
OUT = ROOT / "results" / "stress"


def _snr(y, db, rng):
    p = float(np.mean(y ** 2)) + 1e-9
    return y + rng.normal(0, np.sqrt(p / 10 ** (db / 10)), size=y.shape).astype(np.float32)


def _reverb(y, rng):
    n = int(0.45 * SR)  # ~RT60 0.45 s synthetic room
    rir = rng.normal(0, 1, n) * np.exp(-np.arange(n) / (0.09 * SR))
    rir[0] = 1.0
    out = ss.fftconvolve(y, rir / np.abs(rir).sum() * 3)[: len(y)]
    return (out / (np.abs(out).max() + 1e-9) * np.abs(y).max()).astype(np.float32)


def _phone(y):
    sos = ss.butter(4, [300, 3400], btype="band", fs=SR, output="sos")
    y = ss.sosfilt(sos, y)
    y8 = librosa.resample(y, orig_sr=SR, target_sr=8000)       # 8 kHz telephony round trip
    scale = 0.9 / (np.abs(y8).max() + 1e-9)                    # gain control first, as a phone path has: without it a
    q = np.round(np.clip(y8 * scale, -1, 1) * 127) / 127       # quiet recording drowns in 8-bit quantisation noise
    return librosa.resample((q / scale).astype(np.float32), orig_sr=8000, target_sr=SR).astype(np.float32)


def _babble(y, rng, pool):
    # competing speech at ~10 dB SNR: mix of two other clips from the pool
    bg = np.zeros_like(y)
    for _ in range(2):
        o = pool[int(rng.integers(len(pool)))]
        o = np.resize(o, len(y))
        bg += o
    p_s, p_b = np.mean(y ** 2) + 1e-9, np.mean(bg ** 2) + 1e-9
    return (y + bg * np.sqrt(p_s / p_b / 10)).astype(np.float32)


COND = {
    "clean": lambda y, r, p: y,
    "noise20": lambda y, r, p: _snr(y, 20, r),
    "noise10": lambda y, r, p: _snr(y, 10, r),
    "noise5": lambda y, r, p: _snr(y, 5, r),
    "babble10": _babble,
    "slow": lambda y, r, p: librosa.effects.time_stretch(y, rate=0.8),
    "fast": lambda y, r, p: librosa.effects.time_stretch(y, rate=1.25),
    "phone": lambda y, r, p: _phone(y),
    "quiet": lambda y, r, p: y * 0.03,                                   # about -30 dB
    "clipped": lambda y, r, p: np.clip(y * 8, -1, 1).astype(np.float32),  # +18 dB, hard clipped
    "reverb": lambda y, r, p: _reverb(y, r),
    "padded": lambda y, r, p: np.concatenate([np.zeros(3 * SR, np.float32), y, np.zeros(3 * SR, np.float32)]),
}


def load_set(name, lang):
    if name == "seed":
        from vaaksetu.eval.evaluate import load_manifest
        keep = {"round1_test", "round2_test", "round3_test", "general"}
        return [{"id": f'{c["item_id"]}__v{c["voice_idx"]}', "set": c["set"], "category": c["category"], "term": c["term"],
                 "ref": c["text"], "audio": ROOT / c["audio"]} for c in load_manifest() if c["lang"] == lang and c["set"] in keep]
    rows = [json.loads(l) for l in open(ROOT / "data/real_fleurs/manifest.jsonl", encoding="utf-8")]
    return [{"id": f"{lang}{i:03d}", "set": "real", "category": "read-speech", "term": None, "ref": r["raw"] or r["text"],
             "audio": ROOT / r["audio"]} for i, r in enumerate([r for r in rows if r["lang"] == lang])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("models")
    ap.add_argument("--langs", default="en,hi,ta")
    ap.add_argument("--conds", default=",".join(COND))
    a = ap.parse_args()
    import torch
    from transformers.utils import logging as L
    L.set_verbosity_error()
    from vaaksetu.audio import load_audio
    from vaaksetu.stt.engine import STTEngine
    OUT.mkdir(parents=True, exist_ok=True)
    for spec in a.models.split(","):
        if spec.startswith("hf:"):
            rest = spec[3:]
            d, name = rest.rsplit("::", 1)
            eng, ver = STTEngine(base_model=d), "base"
            gc, tk = eng.model.generation_config, eng.processor.tokenizer
            if not getattr(gc, "lang_to_id", None):
                gc.lang_to_id = {f"<|{l}|>": tk.convert_tokens_to_ids(f"<|{l}|>") for l in ("en", "hi", "ta")}
                gc.task_to_id = {t: tk.convert_tokens_to_ids(f"<|{t}|>") for t in ("transcribe", "translate")}
                gc.is_multilingual = True
            gc.no_timestamps_token_id = tk.convert_tokens_to_ids("<|notimestamps|>")
            gc.use_cache = True
        else:
            name, ver, eng = spec, spec, None
        for lang in a.langs.split(","):
            clips = load_set(a.set, lang)
            if not clips:
                continue
            todo = [c for c in a.conds.split(",") if not (OUT / f"stt_{a.set}_{name}_{c}_{lang}.json").exists()]
            if not todo:
                continue
            if eng is None:
                eng = STTEngine()
            eng.use(ver)
            raw = [load_audio(c["audio"]) for c in clips]
            for cond in todo:
                rng = np.random.default_rng(1234)
                audios = [COND[cond](y.copy(), rng, raw) for y in raw]
                t = time.time()
                bs = 4 if cond == "padded" else 8
                hyps = eng.transcribe(audios, lang, batch_size=bs)
                from vaaksetu.text import norm_for_scoring
                rows = [{"item_id": c["id"], "set": c["set"], "lang": lang, "category": c["category"], "term": c["term"],
                         "ref": c["ref"], "hyp": h, "correct": norm_for_scoring(h) == norm_for_scoring(c["ref"])}
                        for c, h in zip(clips, hyps)]
                (OUT / f"stt_{a.set}_{name}_{cond}_{lang}.json").write_text(
                    json.dumps({"model": name, "cond": cond, "lang": lang, "seconds": time.time() - t, "n": len(rows), "rows": rows},
                               ensure_ascii=False), encoding="utf-8")
                print(a.set, name, lang, cond, f"{time.time() - t:.0f}s", flush=True)
            torch.cuda.empty_cache()
        del eng
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
