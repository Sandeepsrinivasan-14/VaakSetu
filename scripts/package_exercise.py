"""Build or verify a local release ZIP with model weights and training data."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "submission-manifest.json"


def backup_database(target: Path) -> None:
    source = ROOT / "data" / "vaaksetu.db"
    with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)) as db:
        with closing(sqlite3.connect(target)) as copy:
            db.backup(copy)


def collect() -> tuple[dict[str, Path], dict[str, str]]:
    registry = json.loads((ROOT / "models" / "registry.json").read_text(encoding="utf-8"))
    versions = {key: entry["active"] for key, entry in registry.items()}
    files: dict[str, Path] = {}

    def include(path: Path) -> None:
        files[path.relative_to(ROOT).as_posix()] = path

    for name in ("LICENSE", "README.md", "requirements.txt", "models/registry.json",
                 "data/hotel_tamil_demo.json", "data/hotel_pronunciation_corrections.jsonl",
                 "data/symbol_pronunciation_corrections.jsonl"):
        include(ROOT / name)
    for directory in ("app", "configs", "docs", "examples", "scripts", "tests", "vaaksetu",
                      "data/snapshots", "data/seed", "data/fleet", "data/real_fleurs", "data/real_fleurs_train",
                      "results/bench", "results/fleet", "results/stress",
                      "results/hotel_tamil_tts/symbol-combined"):
        for path in (ROOT / directory).rglob("*"):
            if (path.is_file() and "__pycache__" not in path.parts and not path.name.startswith(".")
                    and path.suffix in {".py", ".md", ".json", ".jsonl", ".yaml", ".css", ".png", ".wav", ".flac"}):
                # Only the measured fleet and real-speech audio, along with the
                # seed and examples, is required to reproduce the tests.
                if not (directory in ("results/bench", "results/stress") and path.suffix == ".wav"):
                    include(path)
    for name in ("stt_results.json", "tts_results.json"):
        include(ROOT / "results" / name)
    import yaml
    tts_config = yaml.safe_load((ROOT / "configs" / "tts.yaml").read_text(encoding="utf-8"))
    for key in ("pronunciation_checkpoint", "symbol_pronunciation_checkpoint"):
        configured = tts_config["inference"].get(key)
        if configured:
            folder = ROOT / configured
            for path in folder.rglob("*"):
                if path.is_file() and path.suffix in {".json", ".jsonl", ".safetensors"}:
                    include(path)

    for key, entry in registry.items():
        base = ROOT / "models" / ("stt" if key == "stt" else f"tts/{key.removeprefix('tts-')}")
        required = (("adapter/adapter_config.json", "adapter/adapter_model.safetensors",
                     "processor/processor_config.json", "processor/tokenizer_config.json", "processor/tokenizer.json")
                    if key == "stt" else ("config.json", "model.safetensors", "vocab.json",
                                          "tokenizer_config.json", "tokenization_vaaksetu.py"))
        for version in entry["versions"]:
            folder = base / version
            missing = [name for name in (*required, "metadata.json") if not (folder / name).is_file()]
            if missing:
                if version == versions[key]:
                    raise FileNotFoundError(f"Active checkpoint {key}/{version} is missing: {', '.join(missing)}")
                continue
            for path in folder.rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts:
                    include(path)
    return files, versions


def file_sha256(stream) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def package(output: Path, tiny_runs: list[Path]) -> None:
    if output.exists():
        raise FileExistsError(output)
    files, versions = collect()
    for run in tiny_runs:
        for phase in ("before", "after"):
            for name in ("config.json", "model.safetensors", "vocoder.safetensors", "metadata.json", "LICENSE.md"):
                if not (run / phase / name).is_file():
                    raise FileNotFoundError(run / phase / name)
        for path in run.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                files[f"models/experiments/{run.name}/{path.relative_to(run).as_posix()}"] = path
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="vaaksetu-package-", dir=output.parent) as temp:
        dbfile = Path(temp) / "vaaksetu.db"
        backup_database(dbfile)
        files["data/vaaksetu.db"] = dbfile
        with closing(sqlite3.connect(dbfile)) as db:
            audio_hashes = {sha for sha, in db.execute("SELECT DISTINCT audio_sha FROM samples")}
        for snapshot in (ROOT / "data" / "snapshots").glob("*.jsonl"):
            with snapshot.open(encoding="utf-8") as rows:
                audio_hashes.update(json.loads(row)["audio_sha"] for row in rows if row.strip())
        for digest in audio_hashes:
            name = f"data/audio/{digest[:2]}/{digest}.wav"
            files[name] = ROOT / name

        temp_zip = Path(temp) / output.name
        manifest = {"active": versions, "files": {}}
        with ZipFile(temp_zip, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for name, path in sorted(files.items()):
                with path.open("rb") as stream:
                    manifest["files"][name] = file_sha256(stream)
                archive.write(path, name)
            archive.writestr(MANIFEST, json.dumps(manifest, indent=2) + "\n")
        verify(temp_zip)
        temp_zip.rename(output)
    print(output)


def verify(path: Path) -> None:
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read(MANIFEST))
        names = [info.filename for info in archive.infolist() if not info.is_dir()]
        if len(names) != len(set(names)) or set(names) != {*manifest["files"], MANIFEST}:
            raise ValueError("Archive members do not match the manifest")
        for name, expected in manifest["files"].items():
            with archive.open(name) as stream:
                if file_sha256(stream) != expected:
                    raise ValueError(f"Hash mismatch: {name}")
    print(f"Verified {len(names) - 1} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--tiny-run", action="append", type=Path, default=[],
                        help="include a completed Indic Tiny experiment and its training data")
    args = parser.parse_args()
    if args.verify:
        verify(args.archive.resolve())
    else:
        package(args.archive.resolve(), args.tiny_run)
