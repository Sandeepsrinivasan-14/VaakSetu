"""Evaluate STT versions on a separate set of consented recordings."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ..config import LANGS
from ..registry import Registry, model_dir
from ..text import norm_for_scoring

CATEGORIES = ("general", "date", "pin", "currency", "identifier", "measurement")
COLUMNS = ("id", "audio", "language", "category", "text")


def load_holdout(manifest: Path) -> list[dict]:
    base = manifest.parent.resolve()
    clips = []
    seen_ids, seen_files = set(), set()
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError(f"Expected columns: {', '.join(COLUMNS)}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Wrong number of columns on line {reader.line_num}")
            row = {key: value.strip() for key, value in row.items()}
            audio = (base / row["audio"]).resolve()
            if not audio.is_relative_to(base) or not audio.is_file():
                raise ValueError(f"Missing audio file or path outside the manifest folder on line {reader.line_num}")
            if not row["id"] or row["id"] in seen_ids or audio in seen_files:
                raise ValueError(f"Missing or repeated ID or audio file on line {reader.line_num}")
            if row["language"] not in LANGS or row["category"] not in CATEGORIES or not norm_for_scoring(row["text"]):
                raise ValueError(f"Invalid language, category, or empty reference on line {reader.line_num}")
            seen_ids.add(row["id"])
            seen_files.add(audio)
            clips.append({**row, "audio": audio})
    if not clips:
        raise ValueError("The manifest contains no recordings")
    return clips


def evaluate(engine, clips: list[dict], versions: list[str], batch_size: int) -> dict:
    from ..audio import load_audio
    from .metrics import score_rows

    results = {}
    for version in versions:
        resolved_version = engine.use(version)
        rows = []
        for language in LANGS:
            matching = [clip for clip in clips if clip["language"] == language]
            for start in range(0, len(matching), batch_size):
                batch = matching[start:start + batch_size]
                predictions = engine.transcribe([load_audio(clip["audio"]) for clip in batch], language, batch_size)
                for clip, prediction in zip(batch, predictions, strict=True):
                    rows.append({
                        "language": language,
                        "category": clip["category"],
                        "ref": clip["text"],
                        "hyp": prediction,
                    })

        def summarize(group):
            return {
                **score_rows(group),
                "exact_sentence": round(sum(
                    norm_for_scoring(row["ref"]) == norm_for_scoring(row["hyp"]) for row in group
                ) / len(group), 4),
            }

        results[resolved_version] = {
            "all": summarize(rows),
            "languages": {
                language: {
                    category: summarize(group)
                    for category in CATEGORIES
                    if (group := [row for row in rows if row["language"] == language and row["category"] == category])
                }
                for language in LANGS
                if any(row["language"] == language for row in rows)
            },
        }
    return results


def require_adapter_weights(versions: list[str], registry: Registry) -> None:
    for requested in versions:
        version = registry.active("stt") if requested == "active" else requested
        if version == "base":
            continue
        if version not in registry.versions("stt"):
            raise ValueError(f"Unknown STT version {version!r}")
        adapter = model_dir("stt", version) / "adapter"
        weights = ("adapter_model.safetensors", "adapter_model.bin")
        if not any((adapter / filename).is_file() for filename in weights):
            raise ValueError(
                f"STT version {version!r} needs its trained adapter weights in {adapter}. "
                "Restore the adapter from your training artifacts, or pass --versions base."
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--versions", nargs="+", default=["base", "active"])
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        clips = load_holdout(args.manifest)
        require_adapter_weights(args.versions, Registry())
    except (OSError, ValueError) as error:
        parser.error(str(error))
    from ..stt.engine import STTEngine

    print(json.dumps(evaluate(STTEngine(), clips, args.versions, args.batch_size), indent=2))


if __name__ == "__main__":
    main()
