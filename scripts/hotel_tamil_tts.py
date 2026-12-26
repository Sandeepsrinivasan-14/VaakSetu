"""Prepare, train, and evaluate the Tamil hotel paragraph for Tamil MMS-TTS.

  python scripts/hotel_tamil_tts.py prepare
  python scripts/hotel_tamil_tts.py evaluate v005
  python scripts/hotel_tamil_tts.py train
  python scripts/hotel_tamil_tts.py evaluate v008

The spoken forms are training targets. No inference-time replacement rules are added.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, setup_console  # noqa: E402

setup_console()
DATA = ROOT / "data" / "hotel_tamil_demo.json"
OUT = ROOT / "results" / "hotel_tamil_tts"


def progress(phase: str, done: int, total: int, started: float, *, version: str | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    elapsed = time.monotonic() - started
    remaining = elapsed * (total - done) / done if done else None
    state = {"phase": phase, "version": version, "done": done, "total": total,
             "percent": round(100 * done / total, 1),
             "elapsed_minutes": round(elapsed / 60, 1),
             "estimated_remaining_minutes": round(remaining / 60, 1) if remaining is not None else None,
             "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (OUT / "progress.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def segments() -> list[dict]:
    rows = json.loads(DATA.read_text(encoding="utf-8"))["segments"]
    if len(rows) != 10 or any(not row["text"] or not row["spoken"] for row in rows):
        raise ValueError("Expected ten nonempty written/spoken segments")
    return rows


def prepare() -> None:
    from vaaksetu.data.store import DataStore
    from vaaksetu.learning import record_tts_correction
    from vaaksetu.registry import Registry
    from vaaksetu.tts.engine import TTSEngine

    store, engine = DataStore(), TTSEngine()
    parent = Registry().active("tts-ta")
    for i, row in enumerate(segments(), 1):
        uid = f"tts:hotel:2026-12-22:{i:02d}"
        if any(r["uid"] == uid for r in store.samples("tts", lang="ta", include_retired=True)):
            print(f"{uid}: already stored", flush=True)
            continue
        record_tts_correction(store, engine, lang="ta", text=row["text"],
                              spoken=row["spoken"], model_version=parent, uid=uid,
                              category="hotel-demo", batch="hotel-2026-12-22",
                              source="assistant-drafted")
        print(f"{uid}: stored", flush=True)
    engine.drop()


def evaluate(version: str, pronunciation_path: Path | None = None, label: str | None = None,
             chunk_chars: int = 0) -> None:
    import jiwer
    import librosa
    import numpy as np

    from vaaksetu.audio import save_wav
    from vaaksetu.stt.engine import STTEngine
    from vaaksetu.text import norm_for_scoring
    from vaaksetu.tts.engine import TTSEngine

    out = OUT / (label or version)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    progress("rendering hotel paragraph", 0, 20, started, version=version)
    engine = TTSEngine()
    if pronunciation_path:
        from vaaksetu.tts.pronunciation import PronunciationModel
        engine._pronunciation = PronunciationModel.load(pronunciation_path.resolve())
    rendered = []
    for i, row in enumerate(segments(), 1):
        chunks = []
        current = ""
        for word in row["text"].split():
            proposed = f"{current} {word}" if current else word
            if chunk_chars and current and len(proposed) > chunk_chars:
                chunks.append(current)
                current = word
            else:
                current = proposed
        if current:
            chunks.append(current)
        pieces = [engine.synthesize(chunk, "ta", version) for chunk in chunks]
        sr = pieces[0][1]
        audio = np.concatenate([piece for j, (piece, _) in enumerate(pieces)
                                for piece in ((np.zeros(int(sr * 0.2), dtype=np.float32),) if j else ()) + (piece,)])
        save_wav(out / f"segment_{i:02d}.wav", audio, sr)
        rendered.append((audio, sr))
        print(f"rendered {i}/10: {len(audio) / sr:.1f} s", flush=True)
        progress("rendering hotel paragraph", i, 20, started, version=version)
    engine.drop()
    sr = rendered[0][1]
    joined = np.concatenate([piece for audio, _ in rendered
                             for piece in (audio, np.zeros(int(sr * 0.3), dtype=np.float32))])
    save_wav(out / "full_paragraph.wav", joined, sr)
    judge = STTEngine()
    judge.use("base")
    results = []
    for i, (row, (audio, rate)) in enumerate(zip(segments(), rendered), 1):
        signal = librosa.resample(audio.astype(np.float32), orig_sr=rate, target_sr=16000)
        # Whisper sees at most 27 seconds per call, including on unusually long segments.
        pieces = [signal[start:start + 27 * 16000] for start in range(0, len(signal), 27 * 16000)]
        prediction = " ".join(judge.transcribe(pieces, "ta", batch_size=1))
        reference = norm_for_scoring(row["spoken"])
        score = jiwer.cer(reference, norm_for_scoring(prediction) or "∅")
        results.append({"index": i, "seconds": round(len(audio) / rate, 2),
                        "written": row["text"], "spoken_target": row["spoken"],
                        "asr_transcript": prediction, "roundtrip_cer": round(score, 4)})
        print(f"judged {i}/10: CER={score:.3f}", flush=True)
        progress("judging hotel paragraph", i + 10, 20, started, version=version)
    report = {"version": version, "pronunciation": str(pronunciation_path) if pronunciation_path else "default",
              "chunk_chars": chunk_chars,
              "mean_segment_cer": round(sum(r["roundtrip_cer"] for r in results) / len(results), 4),
              "segments": results, "note": "Whisper round-trip CER is a proxy; listen to the WAV for final pronunciation review."}
    (out / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    progress("hotel evaluation complete", 20, 20, started, version=version)
    print(json.dumps({"version": version, "mean_segment_cer": report["mean_segment_cer"]}, ensure_ascii=False))


def train() -> None:
    from vaaksetu.data.store import DataStore
    from vaaksetu.learning import cycle_tts
    from vaaksetu.registry import Registry
    from vaaksetu.stt.engine import STTEngine
    from vaaksetu.tts.engine import TTSEngine

    result = cycle_tts(DataStore(), TTSEngine(), STTEngine(), "ta", Registry(), log=print)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "training_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"version": result["version"], "promoted": result["promoted"]}))


def train_focused() -> None:
    """Continue from the last strong checkpoint without the failed number augmentation batch."""
    from vaaksetu.config import LANGS
    from vaaksetu.data.store import DataStore
    from vaaksetu.registry import Registry, model_dir
    from vaaksetu.tts.train import train_tts

    store, registry = DataStore(), Registry()
    key, parent = "tts-ta", registry.active("tts-ta")
    if parent != "v005":
        raise RuntimeError(f"Expected vetted parent v005, got {parent}")
    version = registry.next_version(key)
    corrections = [row for row in store.samples("tts", lang="ta", role="correction")
                   if row["batch"] != "augment-numbers"]
    anchors = store.samples("tts", lang="ta", role="anchor")
    if sum(row["batch"] == "hotel-2026-12-22" for row in corrections) != 10:
        raise RuntimeError("The ten hotel corrections must be prepared first")
    snapshot, sha = store.snapshot(f"{key}_{version}", corrections + anchors)
    to_row = lambda row: {"text": row["text"], "audio_path": str(store.audio_path(row["audio_sha"]))}
    print(f"Focused {key} {version}: parent={parent}, {len(corrections)} corrections, "
          f"{len(anchors)} anchors", flush=True)
    started = time.monotonic()
    progress("training focused Tamil TTS", 0, 60, started, version=version)
    def training_log(line: str) -> None:
        print(line, flush=True)
        match = re.search(r"epoch (\d+)/(\d+)", line)
        if match:
            progress("training focused Tamil TTS", int(match.group(1)), int(match.group(2)),
                     started, version=version)
    out = model_dir(key, version)
    stats = train_tts("ta", [to_row(row) for row in corrections],
                      [to_row(row) for row in anchors], out, parent_version=parent,
                      log=training_log)
    metadata = {"parent": parent, "snapshot": str(snapshot.relative_to(ROOT)),
                "snapshot_sha256": sha, "selection": "all active Tamil corrections except augment-numbers",
                **stats}
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    registry.register(key, version, metadata)
    store.record_run(model_key=key, version=version, parent_version=parent,
                     base_model=LANGS["ta"]["mms"], snapshot_file=snapshot,
                     snapshot_sha=sha, n_samples=len(corrections) + len(anchors), params=stats)
    progress("focused training complete", 60, 60, started, version=version)
    print(f"Saved candidate {version}; run both paragraph evaluations before promotion", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "evaluate", "train", "train-focused"))
    parser.add_argument("version", nargs="?")
    parser.add_argument("--pronunciation", type=Path)
    parser.add_argument("--label", help="result folder name for a pronunciation comparison")
    parser.add_argument("--chunk-chars", type=int, default=0)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "evaluate":
        if not args.version:
            parser.error("evaluate needs a version")
        evaluate(args.version, args.pronunciation, args.label, args.chunk_chars)
    elif args.action == "train":
        train()
    else:
        train_focused()


if __name__ == "__main__":
    main()
