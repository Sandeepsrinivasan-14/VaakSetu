"""Hard tests of a Tamil STT candidate on the hotel paragraph and around it.

  python scripts/stress_hotel_stt.py SYSTEM[,SYSTEM...]     # base | vNNN | indic | indic_lora | indic_hotel[2]

Sets    paragraph  30 clips of the ten segments, 3 voices not used in hotel training
        values     18 clips of the same carriers with other dates/amounts/codes (never trained)
        values2    54 further clips with random values, test voices (scripts/build_hotel_round2.py)
        other_tts  the segments spoken by the project's own MMS voice, a different synthesiser from the training voices
        real       60 clips of real human Tamil read speech (FLEURS test split), unrelated to hotels
        nospeech   silence / noise only: any output is a hallucination
Writes results/hotel_tamil_stt/stress_<SYSTEM>.json (resumable per set+condition).
Degradations are applied to the audio only; decoding is identical for every system.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vaaksetu.config import ROOT, SAMPLE_RATE, setup_console  # noqa: E402

setup_console()

OUT = ROOT / "results" / "hotel_tamil_stt"
TTS_DIRS = ["symbol-combined", "v005_hotel_pronunciation"]
PARA_CONDS = ["clean", "noise20", "noise10", "noise5", "noise0", "babble10", "phone", "phone_noise10",
              "reverb", "reverb_noise10", "slow", "fast", "quiet", "clipped", "padded"]
CONDS = {"paragraph": PARA_CONDS, "values": ["clean", "noise10", "phone", "reverb", "fast"],
         "values2": ["clean", "noise10", "phone", "reverb"], "other_tts": ["clean", "noise10", "phone"], "real": ["clean", "noise10", "phone", "reverb"]}


def conditions() -> dict:
    from stress_stt import COND, _snr

    return {**COND,
            "noise0": lambda y, r, p: _snr(y, 0, r),
            "phone_noise10": lambda y, r, p: COND["phone"](_snr(y, 10, r), r, p),
            "reverb_noise10": lambda y, r, p: _snr(COND["reverb"](y, r, p), 10, r)}


def load_sets() -> dict:
    from hotel_tamil_stt import clips, segments

    from vaaksetu.audio import load_audio

    sets = {"paragraph": [(r, load_audio(r["audio"])) for r in clips("test")],
            "values": [(r, load_audio(r["audio"])) for r in clips("values")]}
    fields = {r["segment"]: r["fields"] for r in clips("test")}
    other = []
    for folder in TTS_DIRS:
        for i, seg in enumerate(segments(), 1):
            path = ROOT / "results" / "hotel_tamil_tts" / folder / f"segment_{i:02d}.wav"
            if path.exists():
                other.append(({"segment": i, "voice": folder, "text": seg["text"], "fields": fields[i]},
                              load_audio(path)))
    sets["other_tts"] = other
    from hotel_tamil_stt import AUDIO

    if (AUDIO / "values2.jsonl").exists():
        sets["values2"] = [(r, load_audio(AUDIO / r["audio"]))
                           for r in map(json.loads, open(AUDIO / "values2.jsonl", encoding="utf-8"))]
    real = [json.loads(l) for l in open(ROOT / "data/real_fleurs/manifest.jsonl", encoding="utf-8")]
    sets["real"] = [({"segment": 0, "voice": "fleurs", "text": r["raw"] or r["text"], "fields": []},
                     load_audio(ROOT / r["audio"])) for r in real if r["lang"] == "ta"]
    return sets


def main() -> None:
    from hotel_tamil_stt import score, summary
    from eval_fleet_stt import make_engine

    from vaaksetu.audio import split_chunks
    from vaaksetu.learning import free_gpu

    cond = conditions()
    sets = load_sets()
    OUT.mkdir(parents=True, exist_ok=True)
    for system in sys.argv[1].split(","):
        path = OUT / f"stress_{system}.json"
        report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        free_gpu()
        eng = make_engine(system)
        for name, items in sets.items():
            for c in CONDS[name]:
                key = f"{name}/{c}"
                if key in report or not items:
                    continue
                rng = np.random.default_rng(1234)
                pool = [a for _, a in items]
                audios = [cond[c](a.copy(), rng, pool) for a in pool]
                groups = [split_chunks(a) for a in audios]
                pieces = iter(eng.transcribe([p for g in groups for p in g], "ta", batch_size=4))
                hyps = [" ".join(next(pieces) for _ in g).strip() for g in groups]
                rows = score([r for r, _ in items], hyps)
                report[key] = {**summary(rows), "rows": rows}
                print(system, key, summary(rows), flush=True)
                path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        if "nospeech" not in report:
            rng = np.random.default_rng(7)
            quiet = {"silence_5s": np.zeros(5 * SAMPLE_RATE, np.float32),
                     "hiss_5s": rng.normal(0, 0.003, 5 * SAMPLE_RATE).astype(np.float32),
                     "noise_5s": rng.normal(0, 0.05, 5 * SAMPLE_RATE).astype(np.float32)}
            out = eng.transcribe(list(quiet.values()), "ta", batch_size=3)
            report["nospeech"] = dict(zip(quiet, out))
            print(system, "nospeech", report["nospeech"], flush=True)
            path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        del eng


if __name__ == "__main__":
    main()
