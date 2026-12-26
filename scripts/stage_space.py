"""Build the public ZeroGPU Space upload folder from the active checkpoints."""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANGS = ("ta", "hi", "en")
CONFIG = """---
title: VaakSetu
emoji: 🎙️
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.16.0
python_version: '3.12.12'
app_file: space_app.py
short_description: Multilingual speech recognition and synthesis
preload_from_hub:
  - vasista22/whisper-tamil-medium
models:
  - openai/whisper-large-v3-turbo
  - vasista22/whisper-tamil-medium
  - facebook/mms-tts-tam
  - facebook/mms-tts-hin
  - facebook/mms-tts-eng
---

# VaakSetu

Try speech recognition and synthesis in Tamil, Hindi, and Indian English. Compare the
base and fine-tuned models on the same input. The included Tamil fleet alert recording
is synthetic. Both Tamil TTS systems use the same learned pronunciation adapter.

Source code is [MIT licensed](LICENSE). Whisper is [MIT licensed](https://huggingface.co/openai/whisper-large-v3-turbo).
The MMS voices and their fine-tuned checkpoints are for noncommercial use under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

[Project repository](https://github.com/Sandeepsrinivasan-14/VaakSetu)
"""
REQUIREMENTS = """torch==2.12.1
transformers==5.16.1
peft==0.21.0
accelerate==1.15.0
huggingface_hub==1.18.0
safetensors>=0.4
librosa>=0.10
soundfile>=0.12
numpy>=1.26
jiwer>=3.0
pyyaml>=6.0
imageio-ffmpeg>=0.5
"""


def stage(destination: Path):
    registry = json.loads((ROOT / "models/registry.json").read_text(encoding="utf-8"))
    files = {
        "space_app.py": ROOT / "space_app.py",
        "app/app.py": ROOT / "app/app.py",
        "app/style.css": ROOT / "app/style.css",
        **{f"docs/{n}.md": ROOT / f"docs/{n}.md" for n in ("RESULTS", "TECHNICAL", "DEMO", "ROADMAP")},
        "LICENSE": ROOT / "LICENSE",
        "data/hotel_tamil_demo.json": ROOT / "data/hotel_tamil_demo.json",
        "samples/tamil-fleet-alert.wav": ROOT / "data/fleet/audio/mandatory/fleet-mandatory__IN-Pallavi.wav",
    }
    for source in (ROOT / "vaaksetu").rglob("*.py"):
        files[source.relative_to(ROOT).as_posix()] = source
    for name in ("stt.yaml", "tts.yaml"):
        files[f"configs/{name}"] = ROOT / "configs" / name

    publish_registry = {}
    for key in ("stt", *(f"tts-{lang}" for lang in LANGS)):
        active = registry[key]["active"]
        publish_registry[key] = {"active": active, "versions": {} if active == "base" else {active: {}}}
        if active == "base":
            continue
        if key == "stt":
            folder = f"models/stt/{active}/adapter"
            required = ("adapter_config.json", "adapter_model.safetensors")
        else:
            folder = f"models/tts/{key[4:]}/{active}"
            required = ("config.json", "tokenizer_config.json", "vocab.json", "model.safetensors")
        for name in required:
            files[f"{folder}/{name}"] = ROOT / folder / name

    pronunciation = "results/exp/tiny-ta-fleet/pronunciation-demo"
    for name in ("pronunciation.json", "pronunciation.safetensors"):
        files[f"{pronunciation}/{name}"] = ROOT / pronunciation / name

    # Tamil speech-to-text route (only the adapter; the base comes from the Hub)
    tamil = registry.get("stt-ta", {}).get("active", "base")
    if tamil != "base":
        folder = f"models/stt/ta/{tamil}"
        for name in ("metadata.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"):
            files[f"{folder}/{name}"] = ROOT / folder / name
        publish_registry["stt-ta"] = {"active": tamil, "versions": {tamil: {
            "base_model": registry["stt-ta"]["versions"][tamil]["base_model"]}}}

    # the pronunciation models that configs/tts.yaml selects
    tts_config = (ROOT / "configs/tts.yaml").read_text(encoding="utf-8")
    for folder in re.findall(r"pronunciation_checkpoint:\s*(\S+)", tts_config):
        for name in ("pronunciation.json", "pronunciation.safetensors"):
            files[f"{folder}/{name}"] = ROOT / folder / name

    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing public demo files: " + ", ".join(missing))
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError(f"Choose an empty staging directory: {destination}")
    for name, source in files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if tamil != "base":                       # keep this machine's folder paths off the public Space
        folder = destination / "models/stt/ta" / tamil
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        meta.pop("local_base", None)
        meta.pop("parent_adapter", None)
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        adapter = json.loads((folder / "adapter/adapter_config.json").read_text(encoding="utf-8"))
        adapter["base_model_name_or_path"] = meta["base_model"]
        (folder / "adapter/adapter_config.json").write_text(json.dumps(adapter, indent=2) + "\n", encoding="utf-8")
    (destination / "models/registry.json").write_text(json.dumps(publish_registry, indent=2) + "\n", encoding="utf-8")
    (destination / "data/public_training_summary.json").write_text(
        json.dumps(training_summary(registry, publish_registry), ensure_ascii=False, indent=1), encoding="utf-8")
    (destination / "README.md").write_text(CONFIG, encoding="utf-8")
    (destination / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    print(f"Staged {len(files) + 3} files in {destination}")


def training_summary(registry: dict, published: dict) -> dict:
    """What the Space's "Train & Versions" tab shows: counts and version history, never correction texts."""
    sys.path.insert(0, str(ROOT))
    from vaaksetu.data.store import DataStore

    stats = [[r["modality"], r["lang"], r["role"], re.sub(r"^\w+-(?=hotel)", "", r["batch"]), r["n"], r["errors"]] for r in DataStore().stats()]
    versions = [[key, v, m.get("parent"), "yes" if entry["active"] == v else "",
                 "yes" if v in published.get(key, {}).get("versions", {}) else "not hosted",
                 m.get("n_corrections"), m.get("train_seconds"), "\n".join(m.get("gate", []))]
                for key, entry in registry.items() for v, m in entry["versions"].items()]
    return {"stats": stats, "versions": versions}


def compact_tts(destination: Path):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import save_file
    from transformers import VitsModel

    torch.set_num_threads(2)
    for lang, code in (("en", "eng"), ("hi", "hin"), ("ta", "tam")):
        for full in (destination / "models" / "tts" / lang).glob("*/model.safetensors"):
            repository = f"facebook/mms-tts-{code}"
            revision = Path(hf_hub_download(repository, "config.json")).parent.name
            initial = VitsModel.from_pretrained(repository, revision=revision, dtype=torch.float32).state_dict()
            tuned = VitsModel.from_pretrained(full.parent, dtype=torch.float32).state_dict()
            if initial.keys() != tuned.keys():
                raise ValueError(f"Cannot verify the upstream checkpoint for {lang}")
            overlay = {key: value for key, value in tuned.items()
                       if value.dtype != initial[key].dtype or not torch.equal(value, initial[key])}
            save_file(overlay, full.with_name("overlay.safetensors"))
            full.with_name("base-checkpoint.json").write_text(
                json.dumps({"revision": revision}) + "\n", encoding="utf-8"
            )
            full.unlink()
            print(f"Packaged exact changed TTS tensors for {lang}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", default=ROOT / "dist/vaaksetu-space")
    parser.add_argument("--compact-tts", action="store_true", help="Reuse upstream frozen weights when hosting")
    args = parser.parse_args()
    stage(args.destination)
    if args.compact_tts:
        compact_tts(args.destination)
