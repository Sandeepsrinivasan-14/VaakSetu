"""Append fleet training clips to the correction store, keeping test variants out."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vaaksetu.config import ROOT, SAMPLE_RATE, setup_console  # noqa: E402


def main() -> None:
    from scipy.signal import resample

    from vaaksetu.audio import load_audio
    from vaaksetu.data.store import DataStore
    from vaaksetu.learning import record_stt_correction

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "fleet" / "train.jsonl")
    parser.add_argument("--real-train", type=Path, help="optional FLEURS training-split JSONL")
    args = parser.parse_args()
    heldout = ROOT / "data" / "fleet" / "heldout.jsonl"
    with heldout.open(encoding="utf-8") as stream:
        blocked_texts = {json.loads(line)["text"] for line in stream}
    real_test = ROOT / "data" / "real_fleurs" / "manifest.jsonl"
    if real_test.exists():
        with real_test.open(encoding="utf-8") as stream:
            blocked_texts.update(json.loads(line)["text"] for line in stream)
    store = DataStore()
    sources = [(args.manifest, "fleet-train", "synthetic-fleet")]
    if args.real_train:
        sources.append((args.real_train, "real-tamil-train", "fleurs-train"))
    for manifest, batch, source in sources:
        with manifest.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        kept = 0
        for row in rows:
            if row["text"] in blocked_texts:
                continue
            if source == "synthetic-fleet" and not row["id"].startswith("fleet-train-"):
                raise ValueError("Fleet input must come from the training pool")
            audio = load_audio(ROOT / row["audio"])
            max_samples = 28 * SAMPLE_RATE
            if len(audio) > max_samples:
                audio = resample(audio, max_samples).astype(audio.dtype)
            record_stt_correction(store, audio=audio, lang=row.get("lang", "ta"), model_output="",
                                  corrected=row["text"], model_version="dataset", category="fleet"
                                  if source == "synthetic-fleet" else "general", batch=batch, source=source)
            kept += 1
        print(f"{batch}: {kept} eligible clips, {len(rows) - kept} held-out matches excluded")


if __name__ == "__main__":
    setup_console()
    main()
