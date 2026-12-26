"""Rescore saved hotel TTS WAVs with a selected Tamil speech recognizer."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, setup_console  # noqa: E402

setup_console()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stt", default="v007")
    args = parser.parse_args()
    import jiwer
    import librosa
    import soundfile as sf

    from vaaksetu.stt.engine import STTEngine
    from vaaksetu.text import norm_for_scoring

    rows = json.loads((ROOT / "data" / "hotel_tamil_demo.json").read_text(encoding="utf-8"))["segments"]
    judge = STTEngine()
    judge.use(args.stt)
    results = []
    for i, row in enumerate(rows, 1):
        wave, sr = sf.read(args.folder / f"segment_{i:02d}.wav", dtype="float32")
        signal = librosa.resample(wave, orig_sr=sr, target_sr=16000) if sr != 16000 else wave
        pieces = [signal[start:start + 27 * 16000] for start in range(0, len(signal), 27 * 16000)]
        heard = " ".join(judge.transcribe(pieces, "ta", batch_size=1))
        score = jiwer.cer(norm_for_scoring(row["spoken"]), norm_for_scoring(heard) or "∅")
        results.append({"index": i, "asr_transcript": heard, "roundtrip_cer": round(score, 4)})
        print(f"{i}/10 CER={score:.3f}", flush=True)
    report = {"stt_judge": args.stt,
              "mean_segment_cer": round(sum(r["roundtrip_cer"] for r in results) / len(results), 4),
              "segments": results}
    (args.folder / f"evaluation_{args.stt}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"mean_segment_cer={report['mean_segment_cer']}", flush=True)


if __name__ == "__main__":
    main()
