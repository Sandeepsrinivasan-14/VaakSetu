"""Markdown tables from results/fleet/*.json (written by eval_fleet_stt.py / eval_fleet_tts.py).

  python scripts/summarize_fleet.py [> results/fleet/summary.md]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, setup_console  # noqa: E402

setup_console()
F = ROOT / "results" / "fleet"
EL = ["date", "time1", "vehicle", "amount", "time2", "terms"]


def stt_tables() -> None:
    files = sorted(F.glob("stt_*.json"))
    data = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    systems = sorted({d["system"] for d in data}, key=lambda s: ["base", "v006"].index(s) if s in ("base", "v006") else 9)
    for setname, title in (("exact", "Exact sentence (8 voices x 3 speeds clean; 8 voices degraded)"),
                           ("heldout", "Held-out variants (40 sentences x 4 voices clean; 1 unseen voice degraded)")):
        print(f"\n### STT - {title}\n")
        print("| system | condition | audio | n | exact sentence | mean WER | " + " | ".join(EL) + " |")
        print("|---|---|---|---|---|---|" + "---|" * len(EL))
        for s in systems:
            for d in sorted([d for d in data if d["system"] == s and d["set"] == setname], key=lambda d: d["cond"] != "clean"):
                r = d["rows"]
                n = len(r)
                els = [sum(x["elements"][e] for x in r) for e in EL]
                mode = "full" if d.get("full_audio") else "time-stretched" if d.get("fit_window") else "single window"
                if d.get("limit"):
                    mode += f", first {d['limit']}"
                print(f"| {s} | {d['cond']} | {mode} | {n} | {sum(x['exact'] for x in r)}/{n} | {np.mean([x['wer'] for x in r]):.3f} | "
                      + " | ".join(f"{e}/{n}" for e in els) + " |")
    # breakdowns that separate memorisation from generalisation
    print("\n### STT - clean breakdown by voice seen in training / vocabulary\n")
    print("| system | set | slice | n | exact | mean WER | all 5 numeric elements right |")
    print("|---|---|---|---|---|---|---|")
    for s in systems:
        for setname in ("exact", "heldout"):
            d = next((d for d in data if d["system"] == s and d["set"] == setname and d["cond"] == "clean"
                      and not d.get("full_audio") and not d.get("fit_window") and not d.get("limit")), None)
            if not d:
                continue
            for label, f in (("seen voices", lambda x: x["seen_voice"]), ("unseen voices", lambda x: not x["seen_voice"]),
                             ("seen vocab", lambda x: x["vocab"] == "seen"), ("new vocab", lambda x: x["vocab"] == "new")):
                r = [x for x in d["rows"] if f(x)]
                if not r:
                    continue
                num = sum(all(x["elements"][e] for e in ("date", "time1", "vehicle", "amount", "time2")) for x in r)
                print(f"| {s} | {setname} | {label} | {len(r)} | {sum(x['exact'] for x in r)}/{len(r)} | "
                      f"{np.mean([x['wer'] for x in r]):.3f} | {num}/{len(r)} |")


def tts_tables() -> None:
    files = [p for p in sorted(F.glob("tts_*.json")) if p.name != "tts_reference_transcripts.json"]
    if not files:
        return
    print("\n### TTS - Tamil, round trip through unmodified base Whisper\n")
    print("| version | reference | slice | n | whole-sentence CER | audio s | " + " | ".join(f"{e} CER" for e in EL[:5]) + " |")
    print("|---|---|---|---|---|---|" + "---|" * 5)
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        for label, f in (("mandatory", lambda x: x["id"] == "fleet-mandatory"), ("held-out", lambda x: x["id"] != "fleet-mandatory")):
            r = [x for x in d["rows"] if f(x)]
            if not r:
                continue
            print(f"| {d['version']} | {d.get('reference', 'edge')} | {label} | {len(r)} | {np.mean([x['cer'] for x in r]):.3f} | "
                  f"{np.mean([x['seconds'] for x in r]):.1f} | "
                  + " | ".join(f"{np.mean([x['elements'][e]['cer'] for x in r]):.2f}" for e in EL[:5]) + " |")


if __name__ == "__main__":
    stt_tables()
    tts_tables()
