"""Render reference speech for the required fleet clauses and individual fields."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import setup_console  # noqa: E402
from vaaksetu.data.fleet_variants import mandatory_item  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path, help="pretrained Indic Tiny Tamil voice folder")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import torch
    from vaaksetu.tts.tiny import load_tiny

    torch.set_num_threads(2)
    teacher = load_tiny(args.teacher.resolve(), device="cpu", direct=False)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    item = mandatory_item()
    written = re.split(r"(?<=[.!?])\s+", item["text"])
    spoken = re.split(r"(?<=[.!?])\s+", item["spoken"])
    if len(written) != len(spoken):
        raise ValueError("The written and spoken forms have different clause counts")
    rows = list(zip(written, spoken))
    rows.extend((text, item["elements_spoken"][key]) for key, text in item["elements"].items())
    manifest = []
    for i, (text, reference) in enumerate(rows):
        audio = out / f"fleet-target-{i}.wav"
        if not audio.exists():
            teacher.save_wav(teacher.synthesize(reference, seed=17), audio)
        manifest.append({"text": text, "spoken": reference, "source": "reference-tiny", "audio": audio.name})
    (out / "corrections.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest), encoding="utf-8")
    print(f"Saved {len(manifest)} reference recordings")


if __name__ == "__main__":
    setup_console()
    main()
