"""Round-2 data for the Tamil hotel candidate: the paragraph's carriers with random values.

  python scripts/build_hotel_round2.py        # needs internet (Edge voices); resumable

data/hotel_stt/vary.jsonl     training: random values, training voices, random speed
data/hotel_stt/values2.jsonl  test only: other random values (another seed), test voices
No value set in values2 or in the `values` test pool is ever in vary.  The spoken forms only render audio.
"""
from __future__ import annotations

import asyncio
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vaaksetu.config import ROOT, setup_console  # noqa: E402
from vaaksetu.numwords import code_to_words, ta_cardinal  # noqa: E402

setup_console()
from hotel_tamil_stt import AUDIO, TEST_VOICES, TRAIN_VOICES, value_variants  # noqa: E402

MONTHS = ["ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்",
          "ஜூலை", "ஆகஸ்ட்", "செப்டம்பர்", "அக்டோபர்", "நவம்பர்", "டிசம்பர்"]
STATES = ["TN", "KA", "KL", "AP", "TS", "MH", "DL", "GJ", "PY"]
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def read_code(rng: random.Random, code: str) -> str:
    """A code read aloud with English digit names (project convention) or Tamil ones (as the paragraph's spoken form)."""
    if rng.random() < 0.5:
        return code_to_words(code, "ta")
    return " ".join(("பூஜ்ஜியம்" if c == "0" else ta_cardinal(int(c))) if c.isdigit() else code_to_words(c, "ta")
                    for c in code)


def digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def money(rng: random.Random, paise: bool) -> tuple[str, str]:
    r = rng.choice([rng.randrange(100, 1000, 10), rng.randrange(1000, 10000, 50), rng.randrange(10000, 60000, 100)])
    p = rng.choice([25, 50, 75, 90]) if paise else 0
    written = f"₹{r:,}" + (f".{p:02d}" if p else "")
    return written, f"{ta_cardinal(r)} ரூபாய்" + (f" {ta_cardinal(p)} பைசா" if p else "")


def clock(rng: random.Random, hours: list[int]) -> tuple[str, str]:
    h, m = rng.choice(hours), rng.choice([0, 0, 5, 10, 15, 20, 30, 40, 45, 50])
    spoken = f"{ta_cardinal(h)} மணிக்கு" if m == 0 else f"{ta_cardinal(h)} மணி {ta_cardinal(m)} நிமிடத்திற்கு"
    return f"{h}:{m:02d}", spoken


def sentence(seg: int, rng: random.Random) -> tuple[str, str, list[str]]:
    """(written, spoken, checked fields) for paragraph segment `seg` with new values."""
    year = rng.randrange(2024, 2032)
    if seg == 1:
        d, mon, n = rng.randrange(1, 29), rng.randrange(1, 13), rng.randrange(1, 10)
        date = f"{d:02d}-{mon:02d}-{year}"
        t, ts = clock(rng, list(range(5, 12)))
        w = f"கடந்த {date} அன்று, காலை {t} மணிக்கு ஒரு குடும்பம் சுற்றுலா செல்வதற்காக ஹோட்டலில் {n} அறைகளை முன்பதிவு செய்தது."
        s = (f"கடந்த {ta_cardinal(d)} {MONTHS[mon - 1]} {ta_cardinal(year)} அன்று, காலை {ts} ஒரு குடும்பம் "
             f"சுற்றுலா செல்வதற்காக ஹோட்டலில் {ta_cardinal(n)} அறைகளை முன்பதிவு செய்தது.")
        return w, s, [date, t]
    if seg == 2:
        ref, cn = digits(rng, 5), digits(rng, 4)
        w = f"அவர்களுடைய Booking ID: HTL-{year}-{ref} மற்றும் Confirmation Number: CN@{cn} ஆகும்."
        s = (f"அவர்களுடைய புக்கிங் ஐடி: எச் டி எல் {ta_cardinal(year)} {read_code(rng, ref)} மற்றும் "
             f"கன்ஃபர்மேஷன் நம்பர்: சி என் அட் {read_code(rng, cn)} ஆகும்.")
        return w, s, [f"HTL-{year}-{ref}", f"CN@{cn}"]
    if seg == 3:
        a, c, d = rng.randrange(2, 10), rng.randrange(1, 8), rng.randrange(2, 15)
        w = f"அந்தக் குடும்பத்தில் {a} பெரியவர்கள் மற்றும் {c} குழந்தைகள் இருந்தனர்; அவர்கள் {d} நாட்கள் தங்குவதற்குத் திட்டமிட்டிருந்தனர்."
        s = (f"அந்தக் குடும்பத்தில் {ta_cardinal(a)} பெரியவர்கள் மற்றும் {ta_cardinal(c)} குழந்தைகள் இருந்தனர்; "
             f"அவர்கள் {ta_cardinal(d)} நாட்கள் தங்குவதற்குத் திட்டமிட்டிருந்தனர்.")
        return w, s, [str(a), str(c), str(d)]
    if seg == 4:
        amt, amts = money(rng, False)
        pc = rng.choice([5, 8, 10, 12, 15, 18, 28])
        w = f"ஒரு அறைக்கான வாடகை {amt} + {pc}% GST என நிர்ணயிக்கப்பட்டது, மேலும் காலை உணவு இலவசமாக வழங்கப்படும் என்று தெரிவிக்கப்பட்டது."
        s = (f"ஒரு அறைக்கான வாடகை {amts}, அதனுடன் {ta_cardinal(pc)} சதவீதம் ஜி எஸ் டி என நிர்ணயிக்கப்பட்டது, "
             "மேலும் காலை உணவு இலவசமாக வழங்கப்படும் என்று தெரிவிக்கப்பட்டது.")
        return w, s, [amt, f"{pc}%", "GST"]
    if seg == 5:
        t1, s1 = clock(rng, [12, 1, 2, 3])
        t2, s2 = clock(rng, list(range(6, 12)))
        w = f"விருந்தினர்கள் மதியம் {t1} PM மணிக்கு Check-in செய்து, மூன்றாவது நாள் காலை {t2} AM மணிக்கு Check-out செய்ய வேண்டும்."
        s = f"விருந்தினர்கள் மதியம் {s1} செக் இன் செய்து, மூன்றாவது நாள் காலை {s2} செக் அவுட் செய்ய வேண்டும்."
        return w, s, [f"{t1} PM", "Check-in", f"{t2} AM", "Check-out"]
    if seg == 6:
        st, dist = rng.choice(STATES), f"{rng.randrange(1, 100):02d}"
        ser, num = "".join(rng.choice(LETTERS) for _ in range(2)), digits(rng, 4)
        veh = f"{st}-{dist}-{ser}-{num}"
        w = f"விமான நிலையத்திலிருந்து ஹோட்டலுக்குச் செல்ல {veh} என்ற வாகன எண்ணைக் கொண்ட Taxi முன்பதிவு செய்யப்பட்டது."
        s = (f"விமான நிலையத்திலிருந்து ஹோட்டலுக்குச் செல்ல {read_code(rng, st + dist + ser + num)} "
             "என்ற வாகன எண்ணைக் கொண்ட டாக்ஸி முன்பதிவு செய்யப்பட்டது.")
        return w, s, [veh, "Taxi"]
    if seg == 7:
        whole, frac = rng.randrange(2, 200), digits(rng, 2)
        amt, amts = money(rng, rng.random() < 0.7)
        w = f"அந்தப் பயணத்தின் மொத்தத் தூரம் {whole}.{frac} KM ஆகும், அதற்கான கட்டணம் {amt} என ஓட்டுநர் தெரிவித்தார்."
        s = (f"அந்தப் பயணத்தின் மொத்தத் தூரம் {ta_cardinal(whole)} புள்ளி {read_code(rng, frac)} கிலோமீட்டர் ஆகும், "
             f"அதற்கான கட்டணம் {amts} என ஓட்டுநர் தெரிவித்தார்.")
        return w, s, [f"{whole}.{frac} KM", amt]
    if seg == 9:
        phone, tail = rng.choice("6789") + digits(rng, 9), digits(rng, 4)
        w = (f"விருந்தினர்கள் தங்களுடைய அடையாள அட்டையை Reception-ல் சமர்ப்பித்து, Mobile Number: +91 {phone[:5]} "
             f"{phone[5:]} மற்றும் Email ID: guest{tail}@gmail.com ஆகியவற்றைப் பதிவு செய்தனர்.")
        s = (f"விருந்தினர்கள் தங்களுடைய அடையாள அட்டையை ரிசெப்ஷனில் சமர்ப்பித்து, மொபைல் நம்பர்: பிளஸ் ஒன்பது ஒன்று, "
             f"{read_code(rng, phone)} மற்றும் ஈமெயில் ஐடி: கெஸ்ட் {read_code(rng, tail)} அட் ஜிமெயில் "
             "டாட் காம் ஆகியவற்றைப் பதிவு செய்தனர்.")
        return w, s, [f"+91 {phone[:5]} {phone[5:]}", f"guest{tail}@gmail.com", "Reception"]
    amt, amts = money(rng, False)
    ref = f"{year}{rng.randrange(1, 13):02d}{rng.randrange(1, 29):02d}{digits(rng, 3)}"
    w = (f"இறுதியாக, {amt} தொகை UPI மூலம் செலுத்தப்பட்டது; Payment Reference: PAY#{ref} எனப் பதிவு செய்யப்பட்டு, "
         "மீதமுள்ள தொகை Check-out நேரத்தில் செலுத்தப்படும் என்று உறுதி செய்யப்பட்டது.")
    s = (f"இறுதியாக, {amts} யு பி ஐ மூலம் செலுத்தப்பட்டது; பேமெண்ட் ரெஃபரன்ஸ்: பி ஏ ஒய் ஹாஷ் "
         f"{read_code(rng, ref)} எனப் பதிவு செய்யப்பட்டு, மீதமுள்ள தொகை செக் அவுட் நேரத்தில் செலுத்தப்படும் என்று "
         "உறுதி செய்யப்பட்டது.")
    return w, s, [amt, "UPI", f"PAY#{ref}", "Check-out"]


SEGMENTS = [1, 2, 3, 4, 5, 6, 7, 9, 10]


def plan() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    held = {f for v in value_variants() for f in v["fields"] if any(c.isdigit() for c in f)}
    for name, seed, per_seg, voices, rates in [
        ("values2", 911, 6, TEST_VOICES, ["+0%"]),
        ("vary", 2026, 45, TRAIN_VOICES, ["-15%", "+0%", "+15%", "+30%"]),
    ]:
        rng, rows = random.Random(seed), []
        for seg in SEGMENTS:
            for i in range(per_seg):
                while True:
                    w, s, fields = sentence(seg, rng)
                    taken = held | {f for r in out.get("values2", []) for f in r["fields"]}
                    specific = [f for f in fields if sum(c.isdigit() for c in f) >= 4]
                    if not set(specific) & taken:
                        break
                rows.append({"segment": seg, "text": w, "spoken": s, "fields": fields, "voice": voices[i % len(voices)],
                             "rate": rng.choice(rates), "audio": f"{name}/{seg:02d}_{i:03d}.wav"})
        out[name] = rows
    return out


async def main() -> None:
    from build_fleet_audio import render

    sem, jobs = asyncio.Semaphore(6), []
    data = plan()
    for name, rows in data.items():
        (AUDIO / name).mkdir(parents=True, exist_ok=True)
        jobs += [render(r["spoken"], r["voice"], r["rate"], AUDIO / r["audio"], sem)
                 for r in rows if not (AUDIO / r["audio"]).exists()]
        (AUDIO / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        print(name, len(rows), "clips", flush=True)
    print(f"{len(jobs)} to render", flush=True)
    for i, fut in enumerate(asyncio.as_completed(jobs), 1):
        await fut
        if i % 50 == 0:
            print(f"  rendered {i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
