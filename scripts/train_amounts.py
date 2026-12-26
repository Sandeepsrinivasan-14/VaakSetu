"""Train the English / Hindi rupee-amount pronunciation models.

Same network and same piece-by-piece reading as the Tamil field model: an amount is split into
thousands, remainder, "rupees" and paise, and each spoken piece comes from trained weights.
`numwords` only produces the training pairs; it is not used at inference.

    python scripts/train_amounts.py en models/tts/en/amounts-v001
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import setup_console  # noqa: E402

UNITS = {"en": ("rupees", "paise"), "hi": ("रुपये", "पैसे")}


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=sorted(UNITS))
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("give a fresh output path")

    import torch
    from safetensors.torch import save_file
    from torch.nn import functional as F
    from torch.nn.utils.rnn import pad_sequence

    from vaaksetu.numwords import cardinal
    from vaaksetu.tts.pronunciation import END, PAD, START, PronunciationModel

    torch.manual_seed(42)
    rng = random.Random(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rupees, paise = UNITS[args.lang]
    pairs = {"~R": rupees, "~P": paise}
    pairs.update({f"~L{n}": cardinal(n, args.lang) for n in range(1000)})
    for q in range(1, 100):       # "k": thousands alone, "K": thousands followed by a remainder
        pairs[f"~k{q}"] = pairs[f"~K{q}"] = cardinal(q * 1000, args.lang)

    model = PronunciationModel("".join(sorted(set("".join(pairs)))),
                               "".join(sorted(set("".join(pairs.values())))), width=128).to(device)
    examples = [(torch.tensor([model.input_ids[c] for c in w] + [END]),
                 torch.tensor([START] + [model.output_ids[c] for c in s] + [END])) for w, s in pairs.items()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
    for step in range(args.steps):
        written, spoken = zip(*rng.choices(examples, k=96))
        inputs = pad_sequence(written, batch_first=True, padding_value=PAD).to(device)
        labels = pad_sequence(spoken, batch_first=True, padding_value=PAD).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs, labels[:, :-1]).transpose(1, 2), labels[:, 1:], ignore_index=PAD)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        schedule.step()
        if (step + 1) % 500 == 0:
            print(f"step {step + 1} loss {loss.item():.4f}", flush=True)

    model.eval()
    wrong = [w for w, s in pairs.items() if model.pronounce(w) != s]
    print(f"pieces read correctly: {len(pairs) - len(wrong)}/{len(pairs)}", wrong[:10])
    args.output.mkdir(parents=True)
    save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()},
              args.output / "pronunciation.safetensors")
    (args.output / "pronunciation.json").write_text(json.dumps(
        {"written": model.written, "spoken": model.spoken, "width": model.width, "steps": args.steps,
         "training_pairs": len(pairs), "pieces_wrong": len(wrong)}, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "pronunciation_training.jsonl").write_text(
        "".join(json.dumps({"written": w, "spoken": s}, ensure_ascii=False) + "\n" for w, s in pairs.items()),
        encoding="utf-8")


if __name__ == "__main__":
    main()
