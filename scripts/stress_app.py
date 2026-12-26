"""End-to-end stress test of the app's real handlers (in-process, real models, throw-away database).

  python scripts/stress_app.py

Imports app/app.py, swaps its DataStore for a temporary one (the real corrections are never touched),
then calls the same functions the UI buttons call with good, awkward and hostile inputs. A case passes
when the outcome is the expected one: a result ("ok") or a clean user-facing gr.Error ("error").
Any other exception, a hang, or a wrong result is a FAIL. Needs the GPU (loads STT + TTS) and
real speech from scripts/fetch_fleurs.py. Writes results/stress/app.json.
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("vaaksetu_app", ROOT / "app" / "app.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
import gradio as gr  # noqa: E402

from vaaksetu.audio import _ffmpeg_exe, load_audio  # noqa: E402
from vaaksetu.data.store import DataStore  # noqa: E402
from vaaksetu.text import norm_for_scoring  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="vaaksetu_stress_"))
A.store = DataStore(TMP / "t.db", TMP / "audio")
RESULTS: list[dict] = []
REAL = [json.loads(l) for l in open(ROOT / "data/real_fleurs/manifest.jsonl", encoding="utf-8")]


def real(lang, i=0):
    return ROOT / [r for r in REAL if r["lang"] == lang][i]["audio"]


def case(name, expect, fn, check=None, timeout=300):
    t = time.time()
    rec = {"case": name, "expect": expect}
    box = {}

    def run():
        try:
            box["out"] = fn()
            box["kind"] = "ok"
        except gr.Error as e:
            box["kind"] = "error"
            box["msg"] = str(e)[:140]
        except BaseException as e:  # noqa: BLE001
            box["kind"] = "crash"
            box["msg"] = f"{type(e).__name__}: {str(e)[:140]}"
            box["tb"] = traceback.format_exc()[-400:]

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        box["kind"], box["msg"] = "hang", f">{timeout}s"
    rec["got"] = box["kind"]
    rec["detail"] = box.get("msg", "")
    ok = box["kind"] == expect
    if ok and expect == "ok" and check is not None:
        try:
            verdict = check(box["out"])
        except Exception as e:  # noqa: BLE001
            verdict = f"check raised {e!r}"
        if verdict is not True:
            ok, rec["detail"] = False, f"wrong result: {verdict}"
    rec["pass"] = ok
    rec["seconds"] = round(time.time() - t, 1)
    RESULTS.append(rec)
    print(("PASS " if ok else "FAIL ") + name, f"[{rec['seconds']}s]", rec["detail"], flush=True)
    return box.get("out")


def wavfile(name, y, sr=16000):
    p = TMP / name
    sf.write(p, y, sr, subtype="FLOAT")      # float WAV so NaN reaches the app instead of being cast to int16
    return str(p)


def convert(src, fmt):
    out = TMP / f"{Path(src).stem}.{fmt}"
    subprocess.run([_ffmpeg_exe(), "-y", "-v", "error", "-i", str(src), str(out)], check=True)
    return str(out)


def cer_ok(lang, i, limit):
    ref = [r for r in REAL if r["lang"] == lang][i]["raw"]
    import jiwer

    def f(out):
        c = jiwer.cer(norm_for_scoring(ref), norm_for_scoring(out[0]) or "x")
        return True if c <= limit else f"CER {c:.2f} > {limit}: {out[0][:80]!r}"
    return f


def main():
    rng = np.random.default_rng(0)
    # ------------------------------------------------------------ STT: real speech, every language
    for lang in ("en", "hi", "ta"):
        case(f"stt real speech {lang}", "ok", lambda l=lang: A.do_transcribe(str(real(l)), l, "active"),
             check=cer_ok(lang, 0, 0.6 if lang == "ta" else 0.35))
    # ------------------------------------------------------------ STT: file formats a browser/phone produces
    src = real("en", 1)
    for fmt in ("mp3", "ogg", "flac", "m4a", "webm", "opus"):
        try:
            f = convert(src, fmt)
        except Exception as e:  # noqa: BLE001
            print("skip", fmt, e)
            continue
        case(f"stt format {fmt}", "ok", lambda f=f: A.do_transcribe(f, "en", "active"), check=cer_ok("en", 1, 0.35))
    y, _ = sf.read(src)
    case("stt 44.1kHz stereo wav", "ok", lambda: A.do_transcribe(
        wavfile("st.wav", np.stack([y, y * 0.5], 1)[::1].astype("float32"), 16000), "en", "active"))
    import librosa
    y44 = librosa.resample(y.astype("float32"), orig_sr=16000, target_sr=44100)
    case("stt 44.1k", "ok", lambda: A.do_transcribe(wavfile("a44.wav", y44, 44100), "en", "active"),
         check=cer_ok("en", 1, 0.35))
    # ------------------------------------------------------------ STT: hostile inputs (must give a clean message)
    case("stt None", "error", lambda: A.do_transcribe(None, "en", "active"))
    case("stt silence 2s", "error", lambda: A.do_transcribe(wavfile("sil.wav", np.zeros(32000, np.float32)), "en", "active"))
    case("stt 0.05s", "error", lambda: A.do_transcribe(wavfile("short.wav", 0.1 * rng.standard_normal(800).astype("float32")), "en", "active"))
    case("stt NaN", "error", lambda: A.do_transcribe(wavfile("nan.wav", np.full(32000, np.nan, np.float32)), "en", "active"))
    bad = TMP / "bad.wav"
    bad.write_bytes(b"this is not audio" * 50)
    case("stt corrupt file", "error", lambda: A.do_transcribe(str(bad), "en", "active"))
    case("stt unknown version", "error", lambda: A.do_transcribe(str(real("en")), "en", "v999"))
    case("stt white noise 5s", "ok", lambda: A.do_transcribe(wavfile("wn.wav", 0.1 * rng.standard_normal(80000).astype("float32")), "en", "active"))
    # wrong language selected for the audio: must still return something, not crash
    case("stt wrong language (en audio, ta selected)", "ok", lambda: A.do_transcribe(str(real("en")), "ta", "active"))
    # long audio: 10 real clips back to back (~100 s) and 4.5 minutes
    ten = np.concatenate([load_audio(real("en", i)) for i in range(10)])
    case(f"stt long {len(ten) / 16000:.0f}s", "ok", lambda: A.do_transcribe(wavfile("long.wav", ten), "en", "active"),
         check=lambda o: True if len(o[0].split()) > 100 else f"only {len(o[0].split())} words")
    nine = np.concatenate([ten] * 3)
    case(f"stt long {len(nine) / 16000:.0f}s", "ok", lambda: A.do_transcribe(wavfile("long2.wav", nine), "en", "active"), timeout=900)
    case("stt >5 minutes", "error", lambda: A.do_transcribe(wavfile("toolong.wav", np.concatenate([nine] * 2)), "en", "active"))
    # ------------------------------------------------------------ TTS
    for lang, text in (("en", "The meeting starts at nine."), ("hi", "बैठक नौ बजे शुरू होगी।"),
                       ("ta", "கூட்டம் ஒன்பது மணிக்கு தொடங்கும்.")):
        for ver in ("active", "base"):
            case(f"tts {lang} {ver}", "ok", lambda l=lang, t=text, v=ver: A.do_speak(t, l, v),
                 check=lambda o: True if o[0][1].size > 8000 and np.isfinite(o[0][1]).all() else "silent/NaN audio")
    case("tts empty", "error", lambda: A.do_speak("", "en", "active"))
    case("tts spaces", "error", lambda: A.do_speak("   ", "en", "active"))
    case("tts unknown version", "error", lambda: A.do_speak("hello", "en", "v999"))
    case("tts emoji only", "ok", lambda: A.do_speak("😀🎉", "en", "active"))
    case("tts 1400 chars", "ok", lambda: A.do_speak("This is a long sentence. " * 56, "en", "active"), timeout=600)
    case("tts 3000 chars (over the limit)", "error", lambda: A.do_speak("This is a long sentence. " * 120, "en", "active"))
    case("tts digits+symbols", "ok", lambda: A.do_speak("Pay ₹4,250 by 15/08/2026 at 10:30, 45% off", "en", "active"))
    # ------------------------------------------------------------ compare
    case("compare stt base vs active", "ok", lambda: A.do_compare_stt(str(real("hi")), "hi", "base", "active"))
    case("compare stt bad version", "error", lambda: A.do_compare_stt(str(real("hi")), "hi", "base", "v999"))
    case("compare tts", "ok", lambda: A.do_compare_tts("டிக்கெட் விலை ₹500.", "ta", "base", "active"))
    # ------------------------------------------------------------ learning data path (throw-away DB)
    aud = str(real("ta", 2))
    case("save stt correction", "ok", lambda: A.do_save_stt(aud, "ta", "x", "சரியான உரை", "v006", "other"),
         check=lambda m: True if "Saved" in m else m)
    case("save stt duplicate", "ok", lambda: A.do_save_stt(aud, "ta", "x", "சரியான உரை", "v006", "other"),
         check=lambda m: True if "already" in m else m)
    case("save stt re-correct same audio", "ok", lambda: A.do_save_stt(aud, "ta", "x", "மற்றொரு உரை", "v006", "other"),
         check=lambda m: True if "replaced" in m else m)
    case("save stt empty text", "error", lambda: A.do_save_stt(aud, "ta", "x", "   ", "v006", "other"))
    case("save stt silent audio", "error", lambda: A.do_save_stt(wavfile("s2.wav", np.zeros(16000, np.float32)), "ta", "x", "உரை", "v006", "other"))
    case("save tts spoken form", "ok", lambda: A.do_save_tts("விலை ₹35.", "ta", "விலை முப்பத்தைந்து ரூபாய்", None, "v005", "currency"),
         check=lambda m: True if "Saved" in m else m)
    case("save tts nothing", "error", lambda: A.do_save_tts("விலை", "ta", "", None, "v005", "other"))
    case("save tts digits in spoken", "ok", lambda: A.do_save_tts("விலை ₹36.", "ta", "விலை 36 ரூபாய்", None, "v005", "currency"))
    case("tables render", "ok", lambda: (A.stats_table(), A.recent_table(), A.versions_table()),
         check=lambda t: True if t[1] else "no recent rows")
    uid = A.store.recent()[0]["uid"]
    case("retire unknown uid", "error", lambda: A.do_retire("nope", False))
    case("retire + restore", "ok", lambda: (A.do_retire(uid, False), A.do_retire(uid, True)))
    case("rollback to missing version", "error", lambda: A.do_rollback("stt", "v999"))
    # ------------------------------------------------------------ concurrency + training lock
    outs, errs = [], []

    def hit(i):
        try:
            if i % 2:
                A.do_speak("hello there", "en", "active")
            else:
                A.do_transcribe(str(real("en", i % 5)), "en", "active")
            outs.append(i)
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e)[:120])

    t = time.time()
    ths = [threading.Thread(target=hit, args=(i,)) for i in range(8)]
    [x.start() for x in ths]
    [x.join(600) for x in ths]
    RESULTS.append({"case": "8 concurrent mixed requests", "expect": "ok", "got": "ok" if len(outs) == 8 else "crash",
                    "pass": len(outs) == 8, "detail": "; ".join(errs[:3]), "seconds": round(time.time() - t, 1)})
    print(("PASS " if len(outs) == 8 else "FAIL "), "8 concurrent mixed requests", errs[:3], flush=True)
    A._training.set()
    case("request while training", "error", lambda: A.do_speak("hello", "en", "active"))
    A._training.clear()
    case("works again after training flag cleared", "ok", lambda: A.do_speak("hello", "en", "active"))
    # ------------------------------------------------------------ Gemma helper
    if A.gemma.available():
        case("gemma tts en", "ok", lambda: A.do_gemma_tts("Pay ₹4,250 by 15/08/2026.", "en"),
             check=lambda o: True if o[0].strip() else "empty suggestion")
        case("gemma tts hi", "ok", lambda: A.do_gemma_tts("किराया ₹35 है।", "hi"))
        case("gemma tts ta", "ok", lambda: A.do_gemma_tts("பேருந்து கட்டணம் ₹35.", "ta"))
        case("gemma stt", "ok", lambda: A.do_gemma_stt("meet me at nine thirty", "en", "time is 9:30"))
        case("gemma empty", "error", lambda: A.do_gemma_tts("", "en"))
        case("gemma 4000 chars", "ok", lambda: A.do_gemma_tts("Pay ₹500 now. " * 300, "en"), timeout=600)
    else:
        print("SKIP gemma (Ollama not available)")
    out = ROOT / "results" / "stress"
    out.mkdir(parents=True, exist_ok=True)
    (out / "app.json").write_text(json.dumps(RESULTS, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [r for r in RESULTS if not r["pass"]]
    print(f"\n{len(RESULTS)} cases, {len(bad)} failed")
    for r in bad:
        print("  FAIL", r["case"], "->", r["got"], r["detail"])


if __name__ == "__main__":
    main()
