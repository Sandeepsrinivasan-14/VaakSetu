"""Summarise bench dirs that contain scores.json (see score_wavs.py): mean CER overall and per category (per-item CER clipped at 1.0; medians too).
  python scripts/summarize_bench.py results/bench/parler_ta results/bench/mms_base_ta ...
"""
import json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.eval.metrics import cer
from vaaksetu.text import norm_for_scoring

for d in sys.argv[1:]:
    rows = json.loads((Path(d) / "scores.json").read_text(encoding="utf-8"))
    a, b, cat = [], [], defaultdict(list)
    for r in rows:
        ca, cb = (min(1.0, cer(r["hyp_spoken"], r["hyp_written"])), min(1.0, cer(norm_for_scoring(r["spoken"]), r["hyp_written"])))  # clip: judge hallucination loops
        a.append(ca); b.append(cb); cat[r["category"]].append(cb)
    m = lambda x: sum(x) / len(x)
    med = lambda x: sorted(x)[len(x) // 2]
    print(f"{Path(d).name:16} n={len(rows):2} vs_audio={m(a):.3f} vs_text={m(b):.3f} (median {med(a):.2f}/{med(b):.2f}) | " +
          " ".join(f"{k}={m(v):.2f}({len(v)})" for k, v in sorted(cat.items())))
