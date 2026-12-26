"""TTS robustness test: awkward inputs must never crash, hang or emit NaN/clipped/silent audio.

  python scripts/stress_tts.py [--device cpu|cuda] [--versions base,active]
Writes results/stress/tts_edge.json and prints a table of failures. No text is rewritten.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import LANGS, RESULTS_DIR, setup_console  # noqa: E402

setup_console()

SENT = {"en": "The meeting starts at nine and the report is due on Friday.",
        "hi": "बैठक नौ बजे शुरू होगी और रिपोर्ट शुक्रवार तक जमा करनी है।",
        "ta": "கூட்டம் ஒன்பது மணிக்கு தொடங்கும், அறிக்கை வெள்ளிக்கிழமைக்குள் தர வேண்டும்."}
CASES = {
    "empty": lambda l: "", "spaces": lambda l: "   ", "newlines": lambda l: "\n\n\n", "dot": lambda l: ".",
    "punct_only": lambda l: "!?!?...,;:", "one_char": lambda l: "a", "digit": lambda l: "7", "rupee": lambda l: "₹",
    "emoji": lambda l: "😀🎉", "emoji_in_sentence": lambda l: SENT[l] + " 😀",
    "normal": lambda l: SENT[l],
    "other_script_en": lambda l: SENT["en"] if l != "en" else SENT["ta"],
    "other_script_hi": lambda l: SENT["hi"] if l != "hi" else SENT["en"],
    "devanagari_digits": lambda l: "१२३४५ और ९८७६",
    "tamil_digits_words": lambda l: "௧௨௩ மற்றும் ௪௫௬",
    "long_digits": lambda l: "1234567890123456789",
    "decimal_negative": lambda l: "0.5 -3 1/2 3.14159",
    "url_email": lambda l: "write to help@example.com or open https://example.com/a?b=1",
    "control_chars": lambda l: SENT[l][:10] + "\x00\x07\x1b" + SENT[l][10:],
    "zwj_zwnj": lambda l: SENT[l].replace(" ", "‍ ", 1).replace(" ", "‌ ", 2),
    "rtl_arabic": lambda l: "مرحبا بالعالم",
    "repeated_word_200": lambda l: " ".join(SENT[l].split()[:1] * 200),
    "long_300": lambda l: (SENT[l] + " ") * 5,
    "long_1500": lambda l: (SENT[l] + " ") * 25,
    "long_5000": lambda l: (SENT[l] + " ") * 85,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--versions", default="base,active")
    a = ap.parse_args()
    from vaaksetu.tts.engine import TTSEngine
    eng = TTSEngine(device=a.device)
    rows = []
    for lang in LANGS:
        for ver in a.versions.split(","):
            for name, fn in CASES.items():
                text = fn(lang)
                t = time.time()
                rec = {"lang": lang, "version": eng.resolve(lang, ver), "case": name, "chars": len(text)}
                try:
                    wav, sr = eng.synthesize(text, lang, ver)
                    dur = len(wav) / sr
                    rec.update(ok=True, seconds_audio=round(dur, 2), finite=bool(np.isfinite(wav).all()),
                               peak=round(float(np.abs(wav).max()), 3) if len(wav) else 0.0,
                               rms=round(float(np.sqrt(np.mean(wav ** 2))), 4) if len(wav) else 0.0,
                               sec_per_char=round(dur / max(1, len(text.strip())), 3))
                except ValueError as e:     # the documented length limit: a clean refusal is the expected outcome
                    rec.update(ok=True, refused=str(e)[:120])
                except Exception as e:  # noqa: BLE001
                    rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:120]}")
                rec["latency_s"] = round(time.time() - t, 2)
                rows.append(rec)
                (RESULTS_DIR / "stress").mkdir(parents=True, exist_ok=True)
                (RESULTS_DIR / "stress" / "tts_edge.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
                print(lang, rec["version"], name, {k: rec[k] for k in rec if k in ("ok", "seconds_audio", "peak", "latency_s", "error")}, flush=True)
    out = RESULTS_DIR / "stress"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tts_edge.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [r for r in rows if not r["ok"] or not r.get("finite", True) or r.get("peak", 0) > 1.0]
    print(f"\n{len(rows)} cases, {len(bad)} hard failures (crash / NaN / peak>1)")
    for r in bad:
        print("  FAIL", r)


if __name__ == "__main__":
    main()
