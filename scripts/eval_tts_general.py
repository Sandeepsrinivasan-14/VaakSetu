"""Live voice vs its unmodified base voice on ordinary sentences (no numbers or codes).

Sentences are the first 20 digit-free FLEURS test sentences per language.  Judge: unmodified Whisper turbo for
English and Hindi, the untrained Tamil Whisper-medium for Tamil.  Writes results/tts_general_check.json.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vaaksetu.config import ROOT, setup_console  # noqa: E402

setup_console()


def main() -> None:
    import jiwer
    import librosa
    import numpy as np
    from eval_fleet_stt import make_engine

    from vaaksetu.audio import split_chunks
    from vaaksetu.learning import free_gpu
    from vaaksetu.registry import Registry
    from vaaksetu.text import norm_for_scoring
    from vaaksetu.tts.engine import TTSEngine

    real = [json.loads(l) for l in open(ROOT / "data/real_fleurs/manifest.jsonl", encoding="utf-8")]
    report = {}
    for lang in ("en", "hi", "ta"):
        texts = [r["raw"] or r["text"] for r in real if r["lang"] == lang]
        texts = [t for t in texts if not re.search(r"\d", t)][:20]
        active = Registry().active(f"tts-{lang}")
        tts, waves = TTSEngine(), {}
        for version in ("base", active):
            waves[version] = []
            for text in texts:
                wave, sr = tts.synthesize(text, lang, version)
                waves[version].append(librosa.resample(wave.astype(np.float32), orig_sr=sr, target_sr=16000))
        del tts
        free_gpu()
        judge = make_engine("indic" if lang == "ta" else "base")
        report[lang] = {"active": active, "sentences": len(texts)}
        for version, audios in waves.items():
            heard = [" ".join(judge.transcribe(split_chunks(a), lang, batch_size=4)) for a in audios]
            report[lang]["cer_base" if version == "base" else "cer_active"] = round(jiwer.cer(
                [norm_for_scoring(t) for t in texts], [norm_for_scoring(h) or "∅" for h in heard]), 4)
        print(lang, report[lang], flush=True)
        del judge
        free_gpu()
    (ROOT / "results" / "tts_general_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
