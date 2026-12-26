"""STT on the Tamil hotel paragraph: render, measure, add training data.

  python scripts/hotel_tamil_stt.py render            # Edge neural voices (needs internet)
  python scripts/hotel_tamil_stt.py eval base,v007    # resumable
  python scripts/hotel_tamil_stt.py prepare           # training clips -> correction store
  python scripts/train.py stt --epochs 2 --unbalanced # train + promotion gate

Pools
  train    the ten paragraph segments, 5 voices x 3 speeds (memorisation data)
  test     the ten segments, 3 voices never used in hotel training
  values   the same carrier sentences with OTHER dates/codes/amounts, test voices only, never trained
The test pool also gets the whole paragraph as one long recording, read through the app's chunking path.
Spoken forms only render audio; nothing here rewrites model input or output.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vaaksetu.config import ROOT, SAMPLE_RATE, setup_console  # noqa: E402

setup_console()
DEMO = ROOT / "data" / "hotel_tamil_demo.json"
AUDIO = ROOT / "data" / "hotel_stt"
OUT = ROOT / "results" / "hotel_tamil_stt"

TRAIN_VOICES = ["ta-IN-PallaviNeural", "ta-IN-ValluvarNeural", "ta-SG-AnbuNeural",
                "ta-LK-SaranyaNeural", "ta-MY-KaniNeural"]
TEST_VOICES = ["ta-SG-VenbaNeural", "ta-LK-KumarNeural", "ta-MY-SuryaNeural"]
TRAIN_RATES = ["-15%", "+0%", "+15%"]

# written fields that must come out exactly (spaces and thousands commas ignored)
FIELDS = ["10-12-2026", "8:45", "HTL-2026-45892", "CN@7854", "₹2,500", "12%", "GST", "12:30 PM", "Check-in",
          "10:00 AM", "Check-out", "TN-39-AB-5678", "Taxi", "42.75 KM", "₹1,250.50", "Wi-Fi",
          "Air Conditioning", "Television", "Laundry", "Reception", "+91 98765 43210",
          "guest2026@gmail.com", "₹8,400", "UPI", "PAY#20261215089"]


def segments() -> list[dict]:
    return json.loads(DEMO.read_text(encoding="utf-8"))["segments"]


def value_variants() -> list[dict]:
    """Test-only sentences: the paragraph's carriers with values that are never trained."""
    from vaaksetu.numwords import code_to_words, ta_cardinal

    def amount(r: int, p: int = 0) -> str:
        return f"{ta_cardinal(r)} ரூபாய்" + (f" {ta_cardinal(p)} பைசா" if p else "")

    out = []
    for d, mon, month, y, h, m, veh, amt, ref in [
        (23, 3, "மார்ச்", 2027, 9, 15, "KA-05-MN-4821", (3750, 25), "20270323417"),
        (7, 8, "ஆகஸ்ட்", 2028, 7, 30, "MH-12-XY-9087", (980, 0), "20280807562"),
    ]:
        date = f"{d:02d}-{mon:02d}-{y}"
        money = f"₹{amt[0]:,}" + (f".{amt[1]:02d}" if amt[1] else "")
        out.append({"fields": [date, f"{h}:{m:02d}"],
                    "text": f"கடந்த {date} அன்று, காலை {h}:{m:02d} மணிக்கு ஒரு குடும்பம் ஹோட்டலில் அறைகளை முன்பதிவு செய்தது.",
                    "spoken": f"கடந்த {ta_cardinal(d)} {month} {ta_cardinal(y)} அன்று, காலை {ta_cardinal(h)} மணி "
                              f"{ta_cardinal(m)} நிமிடத்திற்கு ஒரு குடும்பம் ஹோட்டலில் அறைகளை முன்பதிவு செய்தது."})
        out.append({"fields": [veh, "Taxi"],
                    "text": f"விமான நிலையத்திலிருந்து ஹோட்டலுக்குச் செல்ல {veh} என்ற வாகன எண்ணைக் கொண்ட Taxi முன்பதிவு செய்யப்பட்டது.",
                    "spoken": f"விமான நிலையத்திலிருந்து ஹோட்டலுக்குச் செல்ல {code_to_words(veh.replace('-', ''), 'ta')} "
                              "என்ற வாகன எண்ணைக் கொண்ட டாக்ஸி முன்பதிவு செய்யப்பட்டது."})
        out.append({"fields": [money, "PAY#" + ref],
                    "text": f"இறுதியாக, {money} தொகை UPI மூலம் செலுத்தப்பட்டது; Payment Reference: PAY#{ref} எனப் பதிவு செய்யப்பட்டது.",
                    "spoken": f"இறுதியாக, {amount(*amt)} யு பி ஐ மூலம் செலுத்தப்பட்டது; பேமெண்ட் ரெஃபரன்ஸ்: பி ஏ ஒய் ஹாஷ் "
                              f"{code_to_words(ref, 'ta')} எனப் பதிவு செய்யப்பட்டது."})
    return out


def clips(pool: str) -> list[dict]:
    rows = []
    items = value_variants() if pool == "values" else segments()
    voices = TRAIN_VOICES if pool == "train" else TEST_VOICES
    rates = TRAIN_RATES if pool == "train" else ["+0%"]
    for i, item in enumerate(items, 1):
        fields = item.get("fields") or [f for f in FIELDS if f in item["text"]]
        for v in voices:
            for rate in rates:
                short = v[3:].replace("Neural", "")
                tag = "" if rate == "+0%" else "_" + rate.strip("%").replace("+", "p").replace("-", "m")
                rows.append({"segment": i, "text": item["text"], "spoken": item["spoken"], "fields": fields,
                             "voice": v, "rate": rate, "audio": AUDIO / pool / f"{i:02d}_{short}{tag}.wav"})
    return rows


async def render() -> None:
    from build_fleet_audio import render as render_one

    sem, jobs = asyncio.Semaphore(6), []
    for pool in ("train", "test", "values"):
        for row in clips(pool):
            if not row["audio"].exists():
                row["audio"].parent.mkdir(parents=True, exist_ok=True)
                jobs.append(render_one(row["spoken"], row["voice"], row["rate"], row["audio"], sem))
    print(f"{len(jobs)} clips to render", flush=True)
    for i, fut in enumerate(asyncio.as_completed(jobs), 1):
        await fut
        if i % 25 == 0:
            print(f"  rendered {i}/{len(jobs)}", flush=True)


def prepare() -> None:
    from vaaksetu.audio import load_audio
    from vaaksetu.data.store import DataStore
    from vaaksetu.learning import record_stt_correction

    store, kept, skipped = DataStore(), 0, 0
    for row in clips("train"):
        audio = load_audio(row["audio"])
        if len(audio) > 29 * SAMPLE_RATE:  # would be cut by Whisper's window
            skipped += 1
            continue
        record_stt_correction(store, audio=audio, lang="ta", model_output="", corrected=row["text"],
                              model_version="dataset", category="hotel-demo", batch="hotel-train",
                              source="synthetic-hotel")
        kept += 1
    print(f"hotel-train: {kept} clips stored, {skipped} too long")


def score(rows: list[dict], hyps: list[str]) -> list[dict]:
    import jiwer

    from vaaksetu.data.fleet_variants import _el_norm
    from vaaksetu.text import norm_for_scoring

    out = []
    for row, hyp in zip(rows, hyps):
        ref, got = norm_for_scoring(row["text"]), norm_for_scoring(hyp) or "∅"
        out.append({"segment": row["segment"], "voice": row["voice"], "ref": row["text"], "hyp": hyp,
                    "exact": ref == got, "wer": jiwer.wer(ref, got), "cer": jiwer.cer(ref, got),
                    "fields": {f: _el_norm(f) in _el_norm(hyp) for f in row["fields"]}})
    return out


def summary(rows: list[dict]) -> dict:
    hits = [v for r in rows for v in r["fields"].values()]
    return {"clips": len(rows), "exact": sum(r["exact"] for r in rows),
            "mean_wer": round(float(np.mean([r["wer"] for r in rows])), 4),
            "mean_cer": round(float(np.mean([r["cer"] for r in rows])), 4),
            "fields_hit": sum(hits), "fields_total": len(hits)}


def evaluate(systems: list[str]) -> None:
    from stress_stt import COND

    from vaaksetu.audio import load_audio, split_chunks
    from vaaksetu.learning import free_gpu
    from eval_fleet_stt import make_engine

    OUT.mkdir(parents=True, exist_ok=True)
    for system in systems:
        path = OUT / f"{system}.json"
        if path.exists():
            continue
        eng = None
        free_gpu()
        eng = make_engine(system)  # base | vNNN | indic | indic_lora
        report = {}
        for name, pool, cond in [("test_clean", "test", "clean"), ("test_noise10", "test", "noise10"),
                                 ("test_phone", "test", "phone"), ("test_reverb", "test", "reverb"),
                                 ("test_fast", "test", "fast"), ("values_clean", "values", "clean"),
                                 ("train_clean", "train", "clean")]:
            rows = clips(pool)
            if pool == "train":
                rows = [r for r in rows if r["rate"] == "+0%"]
            raw = [load_audio(r["audio"]) for r in rows]
            rng = np.random.default_rng(1234)
            audios = [COND[cond](y.copy(), rng, raw) for y in raw]
            groups = [split_chunks(a) for a in audios]
            pieces = iter(eng.transcribe([p for g in groups for p in g], "ta", batch_size=4))
            scored = score(rows, [" ".join(next(pieces) for _ in g).strip() for g in groups])
            report[name] = {**summary(scored), "rows": scored}
            print(f"{system} {name}: {summary(scored)}", flush=True)
        # the whole paragraph as one recording, per unseen voice
        joined_text = " ".join(s["text"] for s in segments())
        rows, hyps = [], []
        for voice in TEST_VOICES:
            parts = [load_audio(r["audio"]) for r in clips("test") if r["voice"] == voice]
            gap = np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
            long = np.concatenate([x for p in parts for x in (p, gap)])
            hyps.append(" ".join(eng.transcribe(split_chunks(long), "ta", batch_size=4)).strip())
            rows.append({"segment": 0, "voice": voice, "text": joined_text, "fields": FIELDS})
        scored = score(rows, hyps)
        report["paragraph"] = {**summary(scored), "rows": scored}
        print(f"{system} paragraph: {summary(scored)}", flush=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["render", "eval", "prepare"])
    ap.add_argument("systems", nargs="?", default="base,v007")
    a = ap.parse_args()
    if a.action == "render":
        asyncio.run(render())
    elif a.action == "prepare":
        prepare()
    else:
        evaluate(a.systems.split(","))


if __name__ == "__main__":
    main()
