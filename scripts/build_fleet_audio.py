"""Render the spoken forms of the fleet-alert sentence and its variants with Edge neural voices.

  python scripts/build_fleet_audio.py mandatory --voices all
  python scripts/build_fleet_audio.py heldout --n 40 --voices ta-IN-PallaviNeural,ta-IN-ValluvarNeural,ta-SG-AnbuNeural,ta-LK-SaranyaNeural
  python scripts/build_fleet_audio.py train --n 300 --voices ...

Writes data/fleet/audio/<pool>/<id>__<voice>[__<rate>].wav and data/fleet/<pool>.jsonl (one row per clip).
Only the pools' *spoken* forms are synthesised; the written text is the transcription target.
The two voices used by the seed catalogue (Pallavi, Valluvar) were seen by every trained STT version;
the SG / LK / MY voices were not, so they test voice generalisation.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import edge_tts  # noqa: E402

from vaaksetu.audio import load_audio, save_wav  # noqa: E402
from vaaksetu.config import ROOT, setup_console  # noqa: E402
from vaaksetu.data.fleet_variants import make_variants, mandatory_item  # noqa: E402

ALL_TA = ["ta-IN-PallaviNeural", "ta-IN-ValluvarNeural", "ta-SG-AnbuNeural", "ta-SG-VenbaNeural",
          "ta-LK-KumarNeural", "ta-LK-SaranyaNeural", "ta-MY-KaniNeural", "ta-MY-SuryaNeural"]
OUT = ROOT / "data" / "fleet"


async def render(text: str, voice: str, rate: str, out: Path, sem: asyncio.Semaphore) -> None:
    async with sem:
        for attempt in range(4):
            try:
                with tempfile.TemporaryDirectory() as td:
                    mp3 = Path(td) / "a.mp3"
                    await edge_tts.Communicate(text, voice, rate=rate).save(str(mp3))
                    save_wav(out, load_audio(mp3))
                return
            except Exception:  # noqa: BLE001  network hiccups
                if attempt == 3:
                    raise
                await asyncio.sleep(2 * (attempt + 1))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pool", choices=["mandatory", "heldout", "train"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--voices", default="ta-IN-PallaviNeural,ta-IN-ValluvarNeural")
    ap.add_argument("--rates", default="+0%", help="comma list, e.g. -15%%,+0%%,+25%%")
    ap.add_argument("--concurrency", type=int, default=6)
    a = ap.parse_args()
    voices = ALL_TA if a.voices == "all" else a.voices.split(",")
    items = [mandatory_item()] if a.pool == "mandatory" else make_variants(a.n, a.pool, a.seed)
    sem, jobs, rows = asyncio.Semaphore(a.concurrency), [], []
    for it in items:
        for v in voices:
            for rate in a.rates.split(","):
                tag = v.split("-")[1] + "-" + v.split("-")[2].replace("Neural", "") + ("" if rate == "+0%" else "__" + rate.replace("%", "p").replace("+", "").replace("-", "m"))
                out = OUT / "audio" / a.pool / f"{it['id']}__{tag}.wav"
                rows.append({**it, "voice": v, "rate": rate, "seen_voice": v in ALL_TA[:2],
                             "audio": str(out.relative_to(ROOT)).replace("\\", "/")})
                if not out.exists():
                    jobs.append(render(it["spoken"], v, rate, out, sem))
    print(f"{len(items)} sentences x {len(voices)} voices -> {len(rows)} clips ({len(jobs)} to render)", flush=True)
    for i, fut in enumerate(asyncio.as_completed(jobs), 1):
        await fut
        if i % 25 == 0:
            print(f"  rendered {i}/{len(jobs)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{a.pool}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("manifest ->", OUT / f"{a.pool}.jsonl")


if __name__ == "__main__":
    setup_console()
    asyncio.run(main())
