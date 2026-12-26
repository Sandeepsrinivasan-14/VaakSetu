"""Compare saved STT and TTS checkpoints on the required Tamil sentence."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_fleet_tts import judge_text  # noqa: E402
from vaaksetu.config import ROOT, SAMPLE_RATE, setup_console  # noqa: E402


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, help="optional recording of a person reading the sentence")
    parser.add_argument("--stt", nargs="+", default=["base", "active"])
    parser.add_argument("--tts", nargs="+", default=["base", "active"])
    parser.add_argument("--tiny", action="append", type=Path, default=[], help="compare a saved Indic Tiny checkpoint")
    parser.add_argument("--pronunciation", type=Path, help="apply a trained pronunciation component to the Tiny checkpoints")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--fit-window", action="store_true", help="time-stretch a short reading to one Whisper window")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "audio" / "fleet-demo")
    args = parser.parse_args()

    import jiwer
    import librosa
    import torch

    from vaaksetu.audio import decode_audio_file, fit_whisper_window, save_wav, split_chunks
    from vaaksetu.data.fleet_variants import element_hits, mandatory_item
    from vaaksetu.stt.engine import STTEngine
    from vaaksetu.text import norm_for_scoring
    from vaaksetu.tts.engine import TTSEngine

    args.out.mkdir(parents=True, exist_ok=True)
    item = mandatory_item()
    if args.recording:
        audio_path = args.recording
        audio_source = "user recording"
    else:
        manifest = ROOT / "data" / "seed" / "manifest.jsonl"
        with manifest.open(encoding="utf-8") as source:
            rows = (json.loads(line) for line in source)
            clip = next(row for row in rows if row["lang"] == "ta" and row["set"] == "round3_test")
        audio_path = ROOT / clip["audio"]
        audio_source = f"synthetic seed, {clip['voice']}"
    wav = decode_audio_file(audio_path)
    segments = split_chunks(fit_whisper_window(wav) if args.fit_window else wav)
    if not segments:
        parser.error("the recording contains less than 0.1 seconds of audio")
    result = {"text": item["text"], "spoken_reference": item["spoken"], "stt_source": audio_source,
              "input_audio": str(audio_path), "stt": [], "tts": []}

    print(f"Required Tamil text\n{item['text']}\n\nSTT audio source: {audio_source}")
    stt = STTEngine(device=args.device)
    expected = norm_for_scoring(item["text"])
    for version in args.stt:
        resolved = stt.use(version)
        hyp = " ".join(stt.transcribe(segments, "ta", batch_size=1))
        normalized = norm_for_scoring(hyp)
        row = {"version": resolved, "transcript": hyp, "exact_text": hyp == item["text"],
               "normalized_match": normalized == expected,
               "wer": jiwer.wer(expected, normalized), "fields": element_hits(hyp, item)}
        result["stt"].append(row)
        print(f"\nSTT {resolved}, WER {row['wer']:.3f}\n{hyp}\n{row['fields']}")

    # Release the adapters before loading TTS. A separate unmodified Whisper
    # instance judges TTS and uses the same settings for every output.
    del stt
    torch.cuda.empty_cache()
    judge = STTEngine(device=args.device)
    tts = TTSEngine(device=args.device)
    expected_spoken = norm_for_scoring(item["spoken"])
    if args.pronunciation:
        from vaaksetu.tts.pronunciation import PronunciationModel
        pronunciation = PronunciationModel.load(args.pronunciation)
    else:
        pronunciation = None
    for version in [*args.tts, *args.tiny]:
        if isinstance(version, Path):
            from vaaksetu.tts.tiny import load_tiny
            voice = load_tiny(version.resolve(), device=args.device)
            resolved = f"{version.parent.name}-{version.name}"
            text = pronunciation.normalize(item["text"]) if pronunciation else item["text"]
            audio, sr = voice.synthesize(text, seed=0), voice.sample_rate
            del voice
        else:
            resolved = tts.resolve("ta", version)
            audio, sr = tts.synthesize(item["text"], "ta", resolved)
        output = args.out / f"tts-{resolved}.wav"
        save_wav(output, audio, sr)
        audio_at_16k = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE) if sr != SAMPLE_RATE else audio
        hyp = judge_text(judge, audio_at_16k)
        row = {"version": resolved, "transcript": hyp, "seconds": len(audio) / sr,
               "round_trip_cer": jiwer.cer(expected_spoken, norm_for_scoring(hyp)), "wav": output.name}
        result["tts"].append(row)
        print(f"\nTTS {resolved}, round-trip CER {row['round_trip_cer']:.3f}\n{hyp}\nAudio: {output}")
        tts.drop("ta")

    report = args.out / "comparison.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nComparison: {report}")


if __name__ == "__main__":
    main()
