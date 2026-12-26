"""Measure trained Indic Tiny voices on earlier text categories and general speech."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, SAMPLE_RATE, setup_console  # noqa: E402


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()

    import jiwer
    import librosa
    import torch

    from vaaksetu.audio import save_wav
    from vaaksetu.data.seed_catalog import build_items
    from vaaksetu.stt.engine import STTEngine
    from vaaksetu.text import norm_for_scoring
    from vaaksetu.tts.tiny import load_tiny

    if args.device == "cpu":
        torch.set_num_threads(4)
    judge = STTEngine(device=args.device)
    judge.use("base")
    root = ROOT / "results" / "fleet"
    root.mkdir(exist_ok=True)
    for run in args.runs:
        rows = []
        selected = {}
        for phase in ("before", "after"):
            voice = load_tiny((run / phase).resolve(), device=args.device)
            if not selected:
                for item in build_items():
                    if item["lang"] == voice.lang and item["set"] in {"round1_test", "round2_test", "general"}:
                        selected.setdefault(item["category"], item)
            clips = []
            for item in selected.values():
                wav = voice.synthesize(item["text"], seed=0)
                path = root / "tts_wavs" / f"{run.name}-{phase}-{item['category']}.wav"
                save_wav(path, wav, voice.sample_rate)
                clips.append(librosa.resample(wav, orig_sr=voice.sample_rate, target_sr=SAMPLE_RATE))
            hyps = judge.transcribe(clips, voice.lang, batch_size=4)
            for item, hyp in zip(selected.values(), hyps):
                expected = item["spoken"]
                score = jiwer.cer(norm_for_scoring(expected), norm_for_scoring(hyp))
                rows.append({"phase": phase, "lang": voice.lang, "category": item["category"],
                             "input": item["text"], "reference": expected, "heard": hyp, "cer": score})
                print(f"{voice.lang} {phase} {item['category']} {score:.3f}", flush=True)
            del voice
            torch.cuda.empty_cache()
        (root / f"review_{run.name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")


if __name__ == "__main__":
    main()
