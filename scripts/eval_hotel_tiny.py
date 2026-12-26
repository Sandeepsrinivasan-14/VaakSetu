"""Render the hotel paragraph with Indic Tiny and a learned Tamil pronunciation model."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, setup_console  # noqa: E402

setup_console()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acoustic", type=Path, required=True)
    parser.add_argument("--pronunciation", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "hotel_tamil_tts" / "tiny")
    parser.add_argument("--words", type=int, default=4)
    args = parser.parse_args()
    import jiwer
    import librosa
    import numpy as np
    import torch

    from vaaksetu.audio import save_wav
    from vaaksetu.eval.tamil_demo import phrase_chunks
    from vaaksetu.stt.engine import STTEngine
    from vaaksetu.text import norm_for_scoring
    from vaaksetu.tts.pronunciation import PronunciationModel
    from vaaksetu.tts.tiny import load_tiny

    torch.set_num_threads(4)
    rows = json.loads((ROOT / "data" / "hotel_tamil_demo.json").read_text(encoding="utf-8"))["segments"]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    pronunciation = PronunciationModel.load(args.pronunciation.resolve())
    voice = load_tiny(args.acoustic.resolve(), device="cuda", direct=True)
    rendered = []
    report = []
    pause = np.zeros(int(voice.sample_rate * 0.12), dtype=np.float32)
    for i, row in enumerate(rows, 1):
        written_chunks = phrase_chunks(row["text"], args.words)
        spoken_chunks = [pronunciation.normalize(chunk) for chunk in written_chunks]
        waves = [voice.synthesize(chunk, voice="male", seed=0) for chunk in spoken_chunks]
        segment = np.concatenate([piece for wave in waves for piece in (wave, pause)])
        rendered.append(segment)
        save_wav(out / f"segment_{i:02d}.wav", segment, voice.sample_rate)
        report.append({"index": i, "written": row["text"], "spoken_target": row["spoken"],
                       "prepared_chunks": spoken_chunks, "seconds": round(len(segment) / voice.sample_rate, 2),
                       "waves": waves})
        print(f"rendered {i}/{len(rows)}: {len(segment) / voice.sample_rate:.1f} s", flush=True)
    sr = voice.sample_rate
    save_wav(out / "full_paragraph.wav", np.concatenate(rendered), sr)
    del voice
    torch.cuda.empty_cache()
    judge = STTEngine()
    judge.use("base")
    for i, row in enumerate(report, 1):
        signals = [librosa.resample(wave.astype(np.float32), orig_sr=sr, target_sr=16000)
                   for wave in row.pop("waves")]
        heard = judge.transcribe(signals, "ta", batch_size=4)
        row["asr_transcript"] = " ".join(heard)
        row["roundtrip_cer"] = round(jiwer.cer(norm_for_scoring(row["spoken_target"]),
                                                 norm_for_scoring(row["asr_transcript"]) or "∅"), 4)
        elapsed = time.monotonic() - started
        print(f"judged {i}/{len(rows)}: CER={row['roundtrip_cer']:.3f}, "
              f"ETA={elapsed * (len(rows) - i) / i / 60:.1f} min", flush=True)
    result = {"acoustic": str(args.acoustic), "pronunciation": str(args.pronunciation),
              "words_per_phrase": args.words,
              "mean_segment_cer": round(sum(r["roundtrip_cer"] for r in report) / len(report), 4),
              "segments": report,
              "note": "Whisper round-trip CER is an intelligibility proxy; native listening is needed for naturalness."}
    (out / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"mean_segment_cer={result['mean_segment_cer']}", flush=True)


if __name__ == "__main__":
    main()
