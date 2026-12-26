"""Fine-tune a permissively licensed Indic Tiny acoustic model on corrections."""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, setup_console  # noqa: E402


def extend(voice, texts):
    import torch

    from indic_tiny_tts.frontend.tokenizer import Tokenizer

    current = voice.tokenizer
    slots = voice.config.setdefault("vaaksetu_slots", {})
    symbols = list(current.symbols)
    alphabet = set("".join(texts))
    for char in sorted(alphabet):
        if char in slots or f"c:{char}" in current.id:
            continue
        width = 3 if char.isalnum() or char in "₹αβγµ°%" else 1
        slots[char] = list(range(len(symbols), len(symbols) + width))
        symbols.extend(f"c:{char}#{j}" for j in range(width))
    emb = voice.acoustic.encoder.emb
    if len(symbols) > len(current):
        from torch import nn
        with torch.no_grad():
            new = nn.Embedding(len(symbols), emb.embedding_dim, device=emb.weight.device)
            new.weight[:len(current)].copy_(emb.weight)
            new.weight[len(current):].copy_(emb.weight[2:].mean(0) + 0.05 * new.weight[len(current):])
        voice.acoustic.encoder.emb = new
    voice.tokenizer = Tokenizer(current.mode, symbols, current.add_blank, current.en_mode)
    voice.config["vocab"] = voice.tokenizer.to_dict()


def save(voice, parent: Path, folder: Path, metadata: dict) -> None:
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    for name in ("vocoder.safetensors", "LICENSE.md", "README.md"):
        shutil.copy2(parent / name, folder / name)
    shutil.copytree(parent / "indic_tiny_tts", folder / "indic_tiny_tts", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    save_file({name: value.detach().cpu().contiguous()
               for name, value in voice.acoustic.state_dict().items()}, folder / "model.safetensors")
    for name, value in (("config.json", voice.config), ("metadata.json", metadata)):
        (folder / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="pinned upstream base used to render the spoken targets")
    parser.add_argument("out", type=Path)
    parser.add_argument("--parent", type=Path, help="optional previously fine-tuned checkpoint")
    parser.add_argument("--pronunciation", type=Path, help="frozen Tamil pronunciation checkpoint")
    parser.add_argument("--extra-pairs", type=Path, help="additional written, spoken, and recorded audio JSONL")
    parser.add_argument("--exclude-batch", action="append", default=[],
                        help="omit a stored correction batch from this candidate's training snapshot")
    parser.add_argument("--n-fleet", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.n_fleet < 0:
        parser.error("epochs and batch size must be positive and fleet size must be nonnegative")
    if args.out.exists():
        parser.error("output already exists")

    import librosa
    import numpy as np
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from vaaksetu.audio import load_audio, save_wav
    from vaaksetu.data.fleet_variants import make_variants, mandatory_item
    from vaaksetu.data.seed_catalog import build_items
    from vaaksetu.data.store import DataStore
    from vaaksetu.tts.tiny import load_tiny

    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = random.Random(42)
    parent = args.parent or args.base
    voice = load_tiny(parent.resolve(), args.device)
    teacher = load_tiny(args.base.resolve(), args.device, direct=False)
    lang = voice.lang
    store = DataStore()
    pairs = {}
    for row in store.samples("tts", lang=lang, role="correction"):
        if row["batch"] in args.exclude_batch:
            continue
        text, spoken = row["text"], row["spoken"] or row["text"]
        pairs[text] = (spoken, row["source"], store.audio_path(row["audio_sha"]))
    if lang == "ta" and args.n_fleet:
        for row in [mandatory_item(), *make_variants(args.n_fleet, "train")]:
            written, spoken = voice._chunks(row["text"]), voice._chunks(row["spoken"])
            if len(written) != len(spoken):
                raise ValueError(f"Mismatched clauses in {row['id']}")
            pairs.update((a, (b, row["id"], None)) for a, b in zip(written, spoken))
            pairs.update((value, (row["elements_spoken"][key], row["id"], None))
                         for key, value in row["elements"].items())
    for item in build_items():
        if item["lang"] == lang and item["set"] == "anchor":
            pairs.setdefault(item["text"], (item["text"], "replay", None))
    if args.extra_pairs:
        with args.extra_pairs.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                audio = args.extra_pairs.resolve().parent / row["audio"]
                pairs[row["text"]] = (row["spoken"], row["source"], audio)
    if args.pronunciation:
        if lang != "ta":
            parser.error("the pronunciation component expects Tamil input")
        from vaaksetu.tts.pronunciation import PronunciationModel
        pronunciation = PronunciationModel.load(args.pronunciation)
        pairs = {pronunciation.normalize(text): value for text, value in pairs.items()}

    # The original tokenizer has a character vocabulary. Extend its existing
    # embedding matrix so the new character slots are trainable model inputs.
    extend(voice, pairs)
    model = voice.acoustic
    model.mas_impl = "numpy"
    model.requires_grad_(False)
    model.encoder.requires_grad_(True)
    rows = []
    dataset = []
    audio_dir = args.out / "audio"
    audio_dir.mkdir(parents=True)
    nfft, hop = voice.config["vocoder"]["head"]["n_fft"], voice.config["vocoder"]["head"]["hop_length"]
    mel = torch.tensor(librosa.filters.mel(sr=voice.sample_rate, n_fft=nfft, n_mels=model.n_feats,
                                           htk=True, norm=None), device=voice.device)
    window = torch.hann_window(nfft, device=voice.device)
    for text, (spoken, source, recording) in pairs.items():
        if lang == "ta" and text == mandatory_item()["text"] and args.n_fleet:
            continue  # the exact sample is included as the same clauses used by synthesis
        ids = torch.tensor(voice._ids(voice.normalize(text)))
        if source in ("human-ui", "reference-tiny") or (recording and spoken == text):
            wav = load_audio(recording, sr=voice.sample_rate)
        else:
            wav = teacher.synthesize(spoken, seed=17)
        if len(wav) < nfft:
            continue
        spec = torch.stft(torch.as_tensor(wav, device=voice.device), nfft, hop, window=window,
                          pad_mode="reflect", return_complex=True).abs()
        features = (mel @ spec).clamp_min(1e-5).log().cpu()
        if ids.numel() > features.shape[-1]:
            continue
        filename = f"{len(rows):04d}.wav"
        save_wav(audio_dir / filename, wav, voice.sample_rate)
        rows.append({"text": text, "spoken": spoken, "source": source, "audio": f"audio/{filename}"})
        dataset.append((ids, features))
    del teacher
    (args.out / "training.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    if not dataset:
        raise ValueError("No eligible correction targets")

    metadata = {"backend": "indic-tiny", "license": "CC-BY-4.0", "language": lang,
                "parent": parent.name, "epochs": args.epochs, "batch_size": args.batch_size,
                "lr_embeddings": 0.003, "lr_encoder": 0.00012,
                "trainable": ["encoder", "duration predictor", "token embeddings"],
                "frozen": ["flow decoder", "conditioning embeddings", "vocoder"],
                "training_rows": len(rows), "seed": 42, "excluded_batches": args.exclude_batch,
                "pronunciation": args.pronunciation.name if args.pronunciation else None}
    save(voice, args.base, args.out / "before", metadata | {"epochs": 0})
    encoder_weights = [p for name, p in model.encoder.named_parameters() if name != "emb.weight"]
    optimizer = torch.optim.AdamW(
        [{"params": encoder_weights, "lr": metadata["lr_encoder"]},
         {"params": model.encoder.emb.parameters(), "lr": metadata["lr_embeddings"]}], weight_decay=0)
    base_config = json.loads((args.base / "config.json").read_text(encoding="utf-8"))
    frozen_vocab = len(base_config["vocab"]["symbols"])
    model.encoder.emb.weight.register_hook(
        lambda grad: torch.cat([grad[:frozen_vocab] * 0.02, grad[frozen_vocab:]]))
    speaker = voice.voices[voice.default_voice]
    id_map = voice.config["ids"]
    device = voice.device
    loss_history = []
    started = time.monotonic()
    print(f"{lang}: {len(rows)} examples, {len(voice.tokenizer)} tokens", flush=True)
    for epoch in range(args.epochs):
        rng.shuffle(dataset)
        # Bucketing by audio duration keeps padding and GPU memory predictable.
        batches = [dataset[i:i + args.batch_size * 8] for i in range(0, len(dataset), args.batch_size * 8)]
        losses = []
        for bucket in batches:
            bucket.sort(key=lambda example: example[1].shape[-1])
            for i in range(0, len(bucket), args.batch_size):
                batch = bucket[i:i + args.batch_size]
                ids, features = zip(*batch)
                length = len(batch)
                x = pad_sequence(ids, batch_first=True).to(device)
                y = pad_sequence([m.T for m in features], batch_first=True).transpose(1, 2).to(device)
                lengths = torch.tensor([len(ids) for ids in ids], device=device)
                frames = torch.tensor([m.shape[-1] for m in features], device=device)
                lang_ids = torch.full((length,), id_map["language"], device=device)
                speakers = torch.full((length,), id_map["speakers"][speaker], device=device)
                styles = torch.full((length,), id_map["styles"][voice.style], device=device)
                optimizer.zero_grad(set_to_none=True)
                values = model(x, lengths, y, frames, lang_ids, speakers, styles, out_size=128)
                loss = values["dur_loss"] + values["prior_loss"] + values["diff_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 5.0)
                optimizer.step()
                losses.append(loss.item())
        loss_history.append(float(np.mean(losses)))
        print(f"epoch {epoch + 1}/{args.epochs} loss {loss_history[-1]:.4f}", flush=True)
        elapsed = time.monotonic() - started
        progress = {"phase": "training Indic Tiny Tamil acoustic model", "done": epoch + 1,
                    "total": args.epochs, "percent": round(100 * (epoch + 1) / args.epochs, 1),
                    "elapsed_minutes": round(elapsed / 60, 1),
                    "estimated_remaining_minutes": round(elapsed * (args.epochs - epoch - 1) / (epoch + 1) / 60, 1),
                    "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        (args.out / "progress.json").write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    save(voice, args.base, args.out / "after", metadata | {"loss": loss_history})


if __name__ == "__main__":
    main()
