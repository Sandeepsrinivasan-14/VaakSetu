"""Render and independently verify the Tamil fleet demo offline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, SAMPLE_RATE, setup_console  # noqa: E402

DEFAULT_FIXTURES = (
    "fleet-mandatory__IN-Valluvar__25p.wav",
    "fleet-mandatory__SG-Anbu__25p.wav",
)


def main() -> int:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", default="vasista22/whisper-tamil-medium")
    parser.add_argument("--acoustic", type=Path, required=True, help="saved Indic Tiny acoustic checkpoint")
    parser.add_argument("--before", type=Path, required=True, help="parent pronunciation checkpoint")
    parser.add_argument("--after", type=Path, required=True, help="continued-training pronunciation checkpoint")
    parser.add_argument("--words", type=int, default=4, help="maximum written words in a synthesis phrase")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--direct", action="store_true", help="skip the upstream acoustic text frontend")
    parser.add_argument("--recording", type=Path, action="append", help="use an explicit STT recording")
    parser.add_argument("--stt-version", default="active")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "fleet" / "fleet-demo")
    args = parser.parse_args()
    if args.words < 1:
        parser.error("--words must be positive")

    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from jiwer import cer, wer

    from vaaksetu.audio import decode_audio_file, split_chunks
    from vaaksetu.data.fleet_variants import mandatory_item
    from vaaksetu.eval.tamil_demo import heard_content, phrase_chunks
    from vaaksetu.stt.engine import STTEngine
    from vaaksetu.text import norm_for_scoring
    from vaaksetu.tts.pronunciation import PronunciationModel
    from vaaksetu.tts.tiny import load_tiny

    torch.set_num_threads(4)
    item = mandatory_item()
    written = item["text"]
    args.out.mkdir(parents=True, exist_ok=True)
    input_dir = ROOT / "data" / "fleet" / "audio" / "mandatory"
    paths = args.recording or [input_dir / name for name in DEFAULT_FIXTURES]
    report = {"written": written, "fixtures": "user-supplied" if args.recording else "synthetic",
              "tts_judge": args.judge, "phrase_words": args.words, "seed": args.seed, "stt": [], "tts": []}

    engine = STTEngine(device=args.device)
    groups = [split_chunks(decode_audio_file(path)) for path in paths]
    if not all(groups):
        parser.error("each recording must contain at least 0.1 seconds of audio")
    audio = [chunk for group in groups for chunk in group]
    for ver in ("base", args.stt_version):
        actual = engine.use(ver)
        transcripts = iter(engine.transcribe(audio, "ta", batch_size=4))
        for path, chunks in zip(paths, groups):
            hyp = " ".join(next(transcripts) for _ in chunks)
            row = {"source": path.name, "version": actual, "transcript": hyp,
                   "exact": hyp == written,
                   "wer": wer(norm_for_scoring(written), norm_for_scoring(hyp))}
            report["stt"].append(row)
            print(f"STT {actual} {path.name}: exact={row['exact']}, WER={row['wer']:.3f}", flush=True)

    del engine
    torch.cuda.empty_cache()
    judge = STTEngine(base_model=args.judge, device=args.device)
    gc, tk = judge.model.generation_config, judge.processor.tokenizer
    if not getattr(gc, "lang_to_id", None):
        gc.lang_to_id = {"<|ta|>": tk.convert_tokens_to_ids("<|ta|>")}
        gc.task_to_id = {"transcribe": tk.convert_tokens_to_ids("<|transcribe|>")}
        gc.is_multilingual = True
    gc.no_timestamps_token_id = tk.convert_tokens_to_ids("<|notimestamps|>")
    gc.use_cache = True
    judge.max_new_tokens = 170
    voice = load_tiny(args.acoustic.resolve(), device=args.device, direct=args.direct)
    chunks = phrase_chunks(written, args.words)

    correction_path = ROOT / "data" / "fleet" / "demo-pronunciation-corrections.jsonl"
    correct = {row["written"]: row["spoken"] for row in
               (json.loads(line) for line in correction_path.read_text(encoding="utf-8").splitlines())}
    amount, vehicle = item["elements"]["amount"], item["elements"]["vehicle"]
    letters = dict(zip("TNAB", ("டி", "என்", "ஏ", "பி")))
    spoken_vehicle = " ".join(correct[f"@{c}"] if c.isdigit() else letters[c] for c in vehicle if c != "-")
    expected_spoken = item["spoken"].replace(item["elements_spoken"]["vehicle"], spoken_vehicle)
    expected_spoken = expected_spoken.replace(item["elements_spoken"]["amount"], correct[amount])
    report["spoken_reference"] = expected_spoken

    for label, directory in (("before", args.before), ("after", args.after)):
        model = PronunciationModel.load(directory)
        spoken = [model.normalize(chunk) for chunk in chunks]
        waves = [voice.synthesize(chunk, voice="male", seed=args.seed) for chunk in spoken]
        if not all(len(chunk) for chunk in waves):
            raise RuntimeError("The acoustic model produced an empty phrase")
        bounds, position = [], 0
        pause = np.zeros(int(voice.sample_rate * 0.12), dtype="float32")
        for chunk in waves:
            bounds.append((position, position + len(chunk)))
            position += len(chunk) + len(pause)
        output = args.out / f"tts-{label}.wav"
        sf.write(output, np.concatenate([part for chunk in waves for part in (chunk, pause)]), voice.sample_rate)
        rendered, sr = sf.read(output, dtype="float32")
        parts = [librosa.resample(rendered[start:end], orig_sr=sr, target_sr=SAMPLE_RATE)
                 for start, end in bounds]
        heard_chunks = judge.transcribe(parts, "ta", batch_size=4)
        heard = " ".join(heard_chunks)
        fields, terms = heard_content(heard)
        row = {"stage": label, "checkpoint": directory.name, "wav": output.name,
               "spoken": spoken, "heard": heard_chunks, "fields": fields, "terms": terms,
               "cer": cer(norm_for_scoring(expected_spoken), norm_for_scoring(heard))}
        report["tts"].append(row)
        print(f"TTS {label}: {sum(fields.values())}/{len(fields)} fields, "
              f"{sum(terms.values())}/{len(terms)} terms, CER={row['cer']:.3f}", flush=True)
        print(" | ".join(heard_chunks), flush=True)

    after = report["tts"][-1]
    stt_ok = all(row["exact"] for row in report["stt"][len(paths):])
    tts_ok = all(after["fields"].values()) and all(after["terms"].values()) and after["cer"] <= 0.10
    report["checks"] = {"stt_exact": stt_ok, "tts_content": tts_ok, "pass": stt_ok and tts_ok}
    path = args.out / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{'PASS' if report['checks']['pass'] else 'FAIL'} {path}", flush=True)
    return 0 if report["checks"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
