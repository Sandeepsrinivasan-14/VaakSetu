"""Rescore every saved hotel TTS rendering with the untrained Tamil Whisper-medium.

That judge has never seen the hotel paragraph.  A recogniser may write a number as digits or as words, so each
segment scores the closer of the written text and the spoken target.  Writes results/hotel_tamil_tts/rejudge_indic.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vaaksetu.config import ROOT, setup_console  # noqa: E402

setup_console()
OUT = ROOT / "results" / "hotel_tamil_tts"


def main() -> None:
    import jiwer
    from eval_fleet_stt import make_engine

    from vaaksetu.audio import load_audio, split_chunks
    from vaaksetu.text import norm_for_scoring

    rows = json.loads((ROOT / "data" / "hotel_tamil_demo.json").read_text(encoding="utf-8"))["segments"]
    judge = make_engine("indic")
    report = {}
    for folder in sorted(p for p in OUT.iterdir() if (p / "segment_10.wav").exists()):
        segs = []
        for i, row in enumerate(rows, 1):
            chunks = split_chunks(load_audio(folder / f"segment_{i:02d}.wav"))
            heard = " ".join(judge.transcribe(chunks, "ta", batch_size=2))
            cer = min(jiwer.cer(norm_for_scoring(row[k]), norm_for_scoring(heard) or "∅") for k in ("text", "spoken"))
            segs.append({"index": i, "cer": round(cer, 4), "heard": heard})
        report[folder.name] = {"mean_cer": round(sum(s["cer"] for s in segs) / len(segs), 4), "segments": segs}
        print(f"{folder.name:36} mean CER {report[folder.name]['mean_cer']:.3f}  per segment "
              + " ".join(f"{s['cer']:.2f}" for s in segs), flush=True)
        (OUT / "rejudge_indic.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
