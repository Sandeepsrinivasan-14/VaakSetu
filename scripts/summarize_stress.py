"""Tables from results/stress/stt_<SET>_<MODEL>_<COND>_<lang>.json (written by scripts/stress_stt.py).

  python scripts/summarize_stress.py seed|real [--sets round1_test,general] [--md]
Prints, per language, WER (corpus) / mean per-item CER (clipped at 1.0) for each model x condition,
so a model that only looks good on clean audio shows up immediately.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.text import norm_for_scoring  # noqa: E402

D = Path(__file__).resolve().parents[1] / "results" / "stress"
ORDER = ["clean", "noise20", "noise10", "noise5", "babble10", "slow", "fast", "phone", "quiet", "clipped", "reverb", "padded"]


def score(rows):
    refs = [norm_for_scoring(r["ref"]) for r in rows]
    hyps = [norm_for_scoring(r["hyp"]) or "∅" for r in rows]
    pairs = [(a, b) for a, b in zip(refs, hyps) if a]
    wer = jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs])
    cer = sum(min(1.0, jiwer.cer(a, b)) for a, b in pairs) / len(pairs)
    return wer, cer, len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--sets", default="")
    a = ap.parse_args()
    keep = set(filter(None, a.sets.split(",")))
    cell = defaultdict(dict)                      # (lang, model) -> cond -> (wer, cer, n)
    for f in sorted(D.glob(f"stt_{a.set}_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rows = [r for r in d["rows"] if not keep or r["set"] in keep]
        if rows:
            cell[(d["lang"], d["model"])][d["cond"]] = score(rows)
    for lang in ("en", "hi", "ta"):
        models = sorted(m for (l, m) in cell if l == lang)
        if not models:
            continue
        conds = [c for c in ORDER if any(c in cell[(lang, m)] for m in models)]
        n = next(iter(cell[(lang, models[0])].values()))[2]
        print(f"\n## {lang}  ({a.set}{' ' + a.sets if a.sets else ''}, n={n} clips/condition)   WER / CER")
        print("| model | " + " | ".join(conds) + " |")
        print("|---|" + "---|" * len(conds))
        for m in models:
            print(f"| {m} | " + " | ".join(f"{cell[(lang, m)][c][0]:.2f} / {cell[(lang, m)][c][1]:.2f}" if c in cell[(lang, m)] else "-" for c in conds) + " |")


if __name__ == "__main__":
    main()
