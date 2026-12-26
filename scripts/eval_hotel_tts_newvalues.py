"""TTS hard test: hotel sentences with numbers and codes the voice was never prepared for.

Uses the app's default Tamil voice and pronunciation path on two random-value sentences per paragraph segment
(data/hotel_stt/values2.jsonl), judged by the untrained Tamil Whisper-medium.  As a control it renders the ten
original segments the same way.  Writes results/hotel_tamil_tts/newvalues/{*.wav,evaluation.json}.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vaaksetu.config import ROOT, setup_console  # noqa: E402

setup_console()
OUT = ROOT / "results" / "hotel_tamil_tts" / "newvalues"


def main() -> None:
    import jiwer
    import librosa
    import numpy as np
    from eval_fleet_stt import make_engine

    from vaaksetu.audio import save_wav, split_chunks
    from vaaksetu.learning import free_gpu
    from vaaksetu.text import norm_for_scoring
    from vaaksetu.tts.engine import TTSEngine

    OUT.mkdir(parents=True, exist_ok=True)
    fresh = [json.loads(l) for l in open(ROOT / "data/hotel_stt/values2.jsonl", encoding="utf-8")]
    items = [("new", r) for seg in sorted({r["segment"] for r in fresh})
             for r in [r for r in fresh if r["segment"] == seg][:2]]
    items += [("original", r) for r in
              json.loads((ROOT / "data/hotel_tamil_demo.json").read_text(encoding="utf-8"))["segments"]]
    tts, waves = TTSEngine(), []
    for i, (_, r) in enumerate(items):
        wave, sr = tts.synthesize(r["text"], "ta", "active")
        save_wav(OUT / f"{i:02d}.wav", wave, sr)
        waves.append(librosa.resample(wave.astype(np.float32), orig_sr=sr, target_sr=16000))
    del tts
    free_gpu()
    judge = make_engine("indic")
    rows = []
    for (kind, r), wave in zip(items, waves):
        heard = " ".join(judge.transcribe(split_chunks(wave), "ta", batch_size=2))
        cer = min(jiwer.cer(norm_for_scoring(r[k]), norm_for_scoring(heard) or "∅") for k in ("text", "spoken"))
        rows.append({"kind": kind, "text": r["text"], "heard": heard, "cer": round(cer, 4)})
    means = {k: round(float(np.mean([r["cer"] for r in rows if r["kind"] == k])), 4) for k in ("new", "original")}
    (OUT / "evaluation.json").write_text(json.dumps({"mean_cer": means, "rows": rows}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print("mean CER", means)
    for r in sorted((r for r in rows if r["kind"] == "new"), key=lambda r: -r["cer"])[:6]:
        print(f"{r['cer']:.2f}\n  typed {r['text']}\n  heard {r['heard'][:400]}")


if __name__ == "__main__":
    main()
