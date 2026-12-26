"""Project promotion gate for a Tamil-only candidate, against the live turbo version's Tamil rows.

  python scripts/gate_tamil_candidate.py SYSTEM[,SYSTEM...]     # indic_hotel | indic_hotel2 | ...

Same sets, metric, tolerances and paired bootstrap as `learning.assess_stt`, restricted to Tamil (the candidate
would serve Tamil only).  Writes results/hotel_tamil_stt/gate_<SYSTEM>.json.  Promotes nothing.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vaaksetu.config import ROOT, load_config, setup_console  # noqa: E402

setup_console()


def main() -> None:
    from eval_fleet_stt import make_engine

    from vaaksetu.data.seed_catalog import EVAL_SETS
    from vaaksetu.eval.evaluate import eval_real, eval_stt, load_manifest, real_speech_clips
    from vaaksetu.eval.metrics import wer
    from vaaksetu.learning import free_gpu, gate
    from vaaksetu.registry import Registry

    cfg = load_config("stt")
    clips = [c for c in load_manifest() if c["set"] in EVAL_SETS and c["lang"] == "ta"]
    real = [c for c in real_speech_clips() if c["lang"] == "ta"]
    live = Registry().active("stt")

    def rows_for(system: str, version: str) -> list[dict]:
        eng = make_engine(system)
        out = eval_stt(eng, version, clips, batch_size=4) + eval_real(eng, version, real, batch_size=4)
        del eng
        free_gpu()
        return out

    old = rows_for(live, live)
    for system in sys.argv[1].split(","):
        new = rows_for(system, "a")   # make_engine loads a candidate's adapter under the name "a"
        ok, reasons = gate(new, old, "wer", cfg["gate"]["max_general_wer_increase"],
                           cfg["gate"]["max_prev_corrections_wer_increase"], [s for s in EVAL_SETS if s != "general"],
                           n_boot=cfg["gate"].get("bootstrap_samples", 300),
                           extra_sets={"real_ta": cfg["gate"]["max_real_wer_increase"]})
        absolute = {}
        for s in sorted({r["set"] for r in new}):
            pair = [[r for r in rows if r["set"] == s] for rows in (old, new)]
            absolute[s] = [round(wer([r["ref"] for r in p], [r["hyp"] for r in p]), 4) for p in pair]
        out = ROOT / "results" / "hotel_tamil_stt" / f"gate_{system}.json"
        out.write_text(json.dumps({"candidate": system, "live": live, "pass": ok, "reasons": reasons,
                                   "wer_live_vs_candidate": absolute, "candidate_rows": new, "live_rows": old},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        print(system, "PASS" if ok else "FAIL", "| live", live)
        for s, (a, b) in absolute.items():
            print(f"  {s:12} live {a:.3f}  candidate {b:.3f}")


if __name__ == "__main__":
    main()
