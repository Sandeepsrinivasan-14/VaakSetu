"""Variants of the Tamil "fleet alert" sentence, for honest generalisation tests.

The sentence (seed_catalog TA["round3"]) is trained on and tested as one exact string, so a
perfect score on it is memorisation.  This module builds sentences with the *same structure* but other
dates, times, amounts, vehicle codes, cities and technical terms, in two disjoint pools:

  pool "train"    values used to build extra TRAINING data
  pool "heldout"  values that never appear in training data; used only for evaluation.  Its sentences
                  carry a `vocab` tag: "seen" (cities/terms from the train vocabulary, new numbers)
                  or "new" (cities/terms the train pool never uses either).

Each sentence also lists its `elements` (date, times, vehicle, amount, Tamil technical terms) so a
transcript can be scored per element - a date or amount counts only if it is exactly right.

Spoken forms use numwords.py and exist ONLY to render training / reference audio; nothing here is
applied to model input or output at inference time (context.md section 18).
"""
from __future__ import annotations

import random
import unicodedata

from ..numwords import code_to_words, ta_cardinal

from .seed_catalog import TA

MANDATORY = TA["round3"]["fleet_alert"]["terms"][0][0]

MONTHS = ["ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்", "ஜூலை", "ஆகஸ்ட்", "செப்டம்பர்",
          "அக்டோபர்", "நவம்பர்", "டிசம்பர்"]

# (nominative, "to <city>") - the dative is written out so no suffix rule is needed
CITIES_SEEN = [("மதுரை", "மதுரைக்கு"), ("திருச்சி", "திருச்சிக்கு"), ("சென்னை", "சென்னைக்கு"),
               ("சேலம்", "சேலத்துக்கு"), ("ஈரோடு", "ஈரோட்டுக்கு"), ("வேலூர்", "வேலூருக்கு")]
CITIES_NEW = [("கோயம்புத்தூர்", "கோயம்புத்தூருக்கு"), ("தஞ்சாவூர்", "தஞ்சாவூருக்கு"),
              ("திருநெல்வேலி", "திருநெல்வேலிக்கு"), ("திண்டுக்கல்", "திண்டுக்கல்லுக்கு")]
CARGO_SEEN = ["எல்பிஜி டேங்கர்", "டீசல் டேங்கர்"]
CARGO_NEW = ["சிஎன்ஜி டேங்கர்", "பெட்ரோல் டேங்கர்"]
SENSOR_SEEN = ["ஜிபிஎஸ் சென்சார்", "ஃப்யூயல் சென்சார்"]
SENSOR_NEW = ["டயர் பிரஷர் சென்சார்", "வெப்பநிலை சென்சார்"]

STATES_TRAIN = ["TN", "KA", "KL", "AP"]
STATES_HELDOUT = ["MH", "GJ", "TS", "DL"]

TAIL_TERMS = ["டிராப் ஸ்டேட்டஸை", "டாஷ்போர்டில்", "அப்டேட்", "டெலிவரி", "ஃப்ளீட் மேனேஜருக்குத்"]


def _time_spoken(h: int, m: int) -> str:
    return f"{ta_cardinal(h)} மணி" if m == 0 else f"{ta_cardinal(h)} {ta_cardinal(m)}"


def _amount_spoken(rupees: int, paise: int) -> str:
    s = f"{ta_cardinal(rupees)} ரூபாய்"
    return s + (f" {ta_cardinal(paise)} காசு" if paise else "")


def _build(date, times, veh, amt, c_from, c_near, cargo, sensor, vocab) -> dict:
    d, mo, y = date
    (h1, m1), (t2h, t2m) = times
    date_w = f"{d:02d}-{mo:02d}-{y}"
    time1_w = f"{h1:02d}:{m1:02d}"
    time2_w = f"{t2h:02d}:{t2m:02d}"
    amt_w = f"₹{amt[0]:,}.{amt[1]:02d}"
    # the sentence writes the near-city in its bare form ("திருச்சி அருகே") and the destination dative
    text = (f"{date_w} அன்று {time1_w} மணிக்குள் {c_from[1]} வரவிருந்த {cargo} {veh}, {sensor} பழுதாகி "
            f"{c_near[0]} அருகே தாமதமாக உள்ளது. ஓட்டுநர் அவசரகால பழுதுபார்ப்புக்கு {amt_w} செலவழித்துள்ளார். "
            f"தயவுசெய்து டிராப் ஸ்டேட்டஸை டாஷ்போர்டில் உடனடியாக அப்டேட் செய்துவிட்டு, தாமதம் {time2_w} "
            f"டெலிவரி நேரத்தை பாதிக்கும் என்று ஃப்ளீட் மேனேஜருக்குத் தெரிவிக்கவும்.")
    spoken = (f"{ta_cardinal(d)} {MONTHS[mo - 1]} {ta_cardinal(y)} அன்று {_time_spoken(h1, m1)} மணிக்குள் "
              f"{c_from[1]} வரவிருந்த {cargo} {code_to_words(veh, 'ta')}, {sensor} பழுதாகி {c_near[0]} அருகே "
              f"தாமதமாக உள்ளது. ஓட்டுநர் அவசரகால பழுதுபார்ப்புக்கு {_amount_spoken(*amt)} செலவழித்துள்ளார். "
              f"தயவுசெய்து டிராப் ஸ்டேட்டஸை டாஷ்போர்டில் உடனடியாக அப்டேட் செய்துவிட்டு, தாமதம் "
              f"{_time_spoken(t2h, t2m)} டெலிவரி நேரத்தை பாதிக்கும் என்று ஃப்ளீட் மேனேஜருக்குத் தெரிவிக்கவும்.")
    return {
        "text": text, "spoken": spoken, "vocab": vocab,
        "elements": {"date": date_w, "time1": time1_w, "vehicle": veh, "amount": amt_w, "time2": time2_w},
        "elements_spoken": {"date": f"{ta_cardinal(d)} {MONTHS[mo - 1]} {ta_cardinal(y)}",
                            "time1": _time_spoken(h1, m1), "time2": _time_spoken(t2h, t2m),
                            "vehicle": code_to_words(veh, "ta"), "amount": _amount_spoken(*amt)},
        "terms": [cargo, sensor, c_near[0]] + TAIL_TERMS,
    }


def make_variants(n: int, pool: str, seed: int = 7, new_vocab_frac: float = 0.25) -> list[dict]:
    """`n` distinct sentences from `pool` ('train' or 'heldout').  Reproducible for a given seed."""
    if pool not in ("train", "heldout"):
        raise ValueError(pool)
    rng = random.Random(f"{pool}-{seed}")
    states = STATES_TRAIN if pool == "train" else STATES_HELDOUT
    # train and held-out value ranges are disjoint where it matters: held-out years/amount ranges differ
    years = [2024, 2025, 2026, 2027] if pool == "train" else [2026, 2028, 2029, 2030]
    out, seen = [], {MANDATORY}
    while len(out) < n:
        new_vocab = pool == "heldout" and rng.random() < new_vocab_frac
        cities = CITIES_NEW if new_vocab else CITIES_SEEN
        c_from, c_near = rng.sample(cities, 2)
        date = (rng.randint(1, 28), rng.randint(1, 12), rng.choice(years))
        h = rng.randint(6, 22)
        m1 = rng.choice([0, 10, 15, 20, 30, 40, 45, 50])
        t2 = (rng.randint(min(h + 1, 23), 23), rng.choice([0, 0, 15, 30, 45]))
        veh = (f"{rng.choice(states)}{rng.randint(1, 99):02d}-"
               f"{''.join(rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ') for _ in range(2))}-{rng.randint(1000, 9999)}")
        if pool == "train":
            rupees = rng.choice([rng.randint(100, 999), rng.randint(1000, 9999), rng.randint(10_000, 99_999)])
        else:
            rupees = rng.choice([rng.randint(50, 999), rng.randint(1000, 9999), rng.randint(10_000, 99_999)])
        paise = rng.choice([0, 25, 50, 75, 10, 90, 5])
        item = _build(date, ((h, m1), t2), veh, (rupees, paise), c_from, c_near,
                      rng.choice(CARGO_NEW if new_vocab else CARGO_SEEN),
                      rng.choice(SENSOR_NEW if new_vocab else SENSOR_SEEN), "new" if new_vocab else "seen")
        if item["text"] in seen:
            continue
        seen.add(item["text"])
        item["id"] = f"fleet-{pool}-{len(out):03d}"
        out.append(item)
    return out


def mandatory_item() -> dict:
    """The exact sentence with the same element breakdown."""
    text, spoken = TA["round3"]["fleet_alert"]["terms"][0]
    return {"id": "fleet-mandatory", "text": text, "spoken": spoken, "vocab": "exact",
            "elements": {"date": "24-07-2026", "time1": "14:30", "vehicle": "TN88-AB-1234",
                         "amount": "₹5,850.50", "time2": "18:00"},
            "elements_spoken": {"date": f"{ta_cardinal(24)} ஜூலை {ta_cardinal(2026)}", "time1": _time_spoken(14, 30),
                                "time2": _time_spoken(18, 0), "vehicle": code_to_words("TN88-AB-1234", "ta"),
                                "amount": _amount_spoken(5850, 50)},
            "terms": ["எல்பிஜி டேங்கர்", "ஜிபிஎஸ் சென்சார்", "திருச்சி"] + TAIL_TERMS}


def _el_norm(s: str) -> str:
    """Strict form for element matching: NFKC + lower-case, whitespace and thousands commas removed.
    Hyphens, colons and decimal points are kept, so '14.30' does not match '14:30'."""
    import re
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return re.sub(r"\s+", "", s)


def element_hits(hyp: str, item: dict) -> dict[str, bool]:
    """Which elements of `item` appear exactly in `hyp`.  The amount tolerates the thousands comma only."""
    h = _el_norm(hyp)
    hits = {k: _el_norm(v) in h for k, v in item["elements"].items()}
    # a Tamil technical term counts only when it appears verbatim; the near-city is the bare stem
    hits["terms"] = all(_el_norm(t) in h for t in item["terms"])
    return hits
