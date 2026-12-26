"""Train the Tamil written-field pronunciation model from paired spoken forms."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import setup_console  # noqa: E402


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--corrections", type=Path, help="additional written/spoken JSONL corrections")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--variants", type=int, default=1400)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--components", action="store_true", help="add the pieces that read unseen values")
    args = parser.parse_args()
    if args.output.exists() or min(args.steps, args.variants) < 1:
        parser.error("give a fresh output path and positive step and variant counts")

    import torch
    from safetensors.torch import save_file
    from torch.nn import functional as F
    from torch.nn.utils.rnn import pad_sequence

    from vaaksetu.data.fleet_variants import MONTHS, make_variants, mandatory_item
    from vaaksetu.data.seed_catalog import TA
    from vaaksetu.numwords import code_to_words, ta_cardinal
    from vaaksetu.tts.pronunciation import END, PAD, START, PronunciationModel

    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = random.Random(42)
    exact = mandatory_item()
    heldout = make_variants(40, "heldout")
    def fields(item):
        return [(value, item["elements_spoken"][key]) for key, value in item["elements"].items()]

    exact_pairs = fields(exact)
    holdout_pairs = set(pair for item in heldout for pair in fields(item)) - set(exact_pairs)
    pool = dict(pair for item in make_variants(args.variants, "train") for pair in fields(item)
                if pair not in holdout_pairs)
    pool.update(exact_pairs)
    for key in ("round1", "round2"):
        for category in TA[key].values():
            for written, spoken in category["terms"]:
                if len(written) == 1 and written in "αβγµ":
                    pool[written] = spoken

    components = {
        **{f"@{c}": code_to_words(c, "ta") for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"},
        **{f"^0{n:02d}": ta_cardinal(n) for n in range(1, 32)},
        **{f"^1{n:02d}": month for n, month in enumerate(MONTHS, 1)},
        **{f"^2{n}": ta_cardinal(n) for n in range(1990, 2051)},
    }
    if args.components:        # pieces for reading unseen numbers, codes and emails (see _components)
        tamil_digit = lambda d: "பூஜ்ஜியம்" if d == "0" else ta_cardinal(int(d))
        units = {"R": "ரூபாய்", "P": "பைசா", "%": "சதவீதம்", "h": "மணி", "m": "நிமிடம்", "pt": "புள்ளி",
                 "+": "பிளஸ்", "@": "அட்", ".": "டாட்", "#": "ஹாஷ்"}
        components.update({f"~{key}": value for key, value in units.items()})
        components.update({f"~d{d}": tamil_digit(d) for d in "0123456789"})
        letters = {c: code_to_words(c, "ta") for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
        letters.update({"B": "பி", "H": "எச்", "P": "பி"})          # as in the hotel paragraph's spoken form
        components.update({f"~a{c}": spoken for c, spoken in letters.items()})
        components.update({f"~L{n}": ta_cardinal(n) for n in range(1, 1000)})
        components["~L0"] = ta_cardinal(0)
        components["~L000"] = ta_cardinal(0)
        for q in range(1, 100):
            components[f"~k{q}"] = ta_cardinal(q * 1000)
            components[f"~K{q}"] = ta_cardinal(q * 1000 + 1)[:-len(ta_cardinal(1))].strip()
        components.update({"guest": "கெஸ்ட்", "gmail": "ஜிமெயில்", "com": "காம்"})
    corrections = {}
    for file in ([args.parent / "pronunciation_training.jsonl"] if args.parent else []) + (
            [args.corrections] if args.corrections else []):
        with file.open(encoding="utf-8") as saved:
            for line in saved:
                row = json.loads(line)
                written, spoken = row["written"], row["spoken"]
                if written in components:
                    components[written] = spoken
                else:
                    pool[written] = spoken
                if file == args.corrections:
                    corrections[written] = spoken
    pool.update(components)
    exact_pairs = [(written, pool[written]) for written, _ in exact_pairs]
    source = set("".join(pool))
    target = set("".join(pool.values()))
    if args.parent:
        parent = PronunciationModel.load(args.parent)
        written = parent.written + "".join(sorted(source - parent.input_ids.keys()))
        spoken = parent.spoken + "".join(sorted(target - parent.output_ids.keys()))
        model = PronunciationModel(written, spoken, parent.width)
        with torch.no_grad():
            for key, value in parent.state_dict().items():
                model.state_dict()[key][:value.shape[0]].copy_(value)
    else:
        model = PronunciationModel("".join(sorted(source)), "".join(sorted(target)))
    model.to(args.device)

    def encode(pair):
        written, spoken = pair
        return (torch.tensor([model.input_ids[c] for c in written] + [END]),
                torch.tensor([START] + [model.output_ids[c] for c in spoken] + [END]))

    examples = [encode(pair) for pair in pool.items()]
    exact_examples = [encode(pair) for pair in exact_pairs]
    component_examples = [encode(pair) for pair in components.items()]
    newest = [encode(pair) for pair in corrections.items()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history = []
    started = time.monotonic()
    model.train()
    for step in range(args.steps):
        batch = (rng.choices(examples, k=24 if newest else 32)
                 + rng.choices(component_examples, k=64 if args.components else 24)
                 + rng.choices(exact_examples, k=8))
        if newest:
            batch += rng.choices(newest, k=8)
        written, spoken = zip(*batch)
        inputs = pad_sequence(written, batch_first=True, padding_value=PAD).to(args.device)
        labels = pad_sequence(spoken, batch_first=True, padding_value=PAD).to(args.device)
        optimizer.zero_grad(set_to_none=True)
        scores = model(inputs, labels[:, :-1])
        loss = F.cross_entropy(scores.transpose(1, 2), labels[:, 1:], ignore_index=PAD)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        if (step + 1) % 100 == 0 or step + 1 == args.steps:
            history.append({"step": step + 1, "loss": loss.detach().item()})
            print(history[-1], flush=True)
            elapsed = time.monotonic() - started
            state = {"phase": "training neural Tamil pronunciation", "done": step + 1,
                     "total": args.steps, "percent": round(100 * (step + 1) / args.steps, 1),
                     "elapsed_minutes": round(elapsed / 60, 1),
                     "estimated_remaining_minutes": round(elapsed * (args.steps - step - 1) / (step + 1) / 60, 1),
                     "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "progress.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()},
              args.output / "pronunciation.safetensors")
    metadata = {"written": model.written, "spoken": model.spoken, "width": model.width,
                "steps": args.steps, "training_pairs": len(pool), "seed": 42,
                "learning_rate": args.learning_rate, "batch_size": 64, "loss": history}
    (args.output / "pronunciation.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    (args.output / "pronunciation_training.jsonl").write_text(
        "".join(json.dumps({"written": a, "spoken": b}, ensure_ascii=False) + "\n" for a, b in pool.items()),
        encoding="utf-8")
    result = {"mandatory": [{"written": a, "expected": b, "model": model.pronounce_field(a)} for a, b in exact_pairs],
              "heldout": [{"written": a, "expected": b, "model": model.pronounce_field(a)}
                          for a, b in sorted(holdout_pairs) if a not in pool]}
    (args.output / "pronunciation_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, rows in result.items():
        print(name, sum(r["expected"] == r["model"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
