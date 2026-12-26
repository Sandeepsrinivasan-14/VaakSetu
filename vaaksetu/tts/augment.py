"""Optional TTS training-data augmentation for number generalisation.

The documented weakness: TTS learns to read the *exact* digit sequences it
was corrected on, but a new, unseen amount ("₹4,250") does not reliably
generalise from a few corrected examples ("₹500", "₹2,500", ...).

This module does not change inference and adds no runtime rules - it only
generates additional (written text, target audio) TRAINING pairs, the same
way the existing self-distilled anchors work: a correctly computed spoken
form is read aloud by the frozen base voice, and the model later learns
written -> speech end-to-end from that pair, same as for a human correction.

English, Hindi and Tamil are supported through `vaaksetu/numwords.py`.  Its Hindi and Tamil
tables are cross-checked against the hand-written spoken forms of the seed catalogue
(tests/test_core.py), because a wrong converter would silently teach wrong pronunciations.
Every generated pair is stored with batch="augment-numbers" / source="synthetic-numbers",
so it can be audited or retired (soft-delete) at any time.
"""
from __future__ import annotations

import random

from ..numwords import WORDS, cardinal, currency_to_words, decimal_to_words, digits_to_words

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
        "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _below_100(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, rem = divmod(n, 10)
    return _TENS[tens] + (f"-{_ONES[rem]}" if rem else "")


def _below_1000(n: int) -> str:
    if n < 100:
        return _below_100(n)
    hundreds, rem = divmod(n, 100)
    s = f"{_ONES[hundreds]} hundred"
    return s + (f" and {_below_100(rem)}" if rem else "")


def number_to_words_en(n: int) -> str:
    """English cardinal, matching the seed catalogue's style
    ("seven hundred and fifty"). Supports 0-9,999,999: comfortably above any
    realistic currency amount in this project."""
    if n == 0:
        return "zero"
    if n < 0 or n > 9_999_999:
        raise ValueError(f"number_to_words_en supports 0-9,999,999, got {n}")
    parts = []
    for scale, name in ((1_000_000, "million"), (1_000, "thousand")):
        if n >= scale:
            count, n = divmod(n, scale)
            parts.append(f"{_below_1000(count)} {name}")
    if n:
        parts.append(_below_1000(n))
    return " ".join(parts)


def currency_amount_to_words_en(amount: int) -> str:
    return f"{number_to_words_en(amount)} rupees"


def augment_currency_corrections_en(n: int, *, lo: int = 100, hi: int = 99_999, step: int = 50,
                                    seed: int = 0) -> list[tuple[str, str]]:
    """`n` synthetic (written, spoken) English currency pairs, e.g.
    ("₹4,250.", "four thousand two hundred and fifty rupees"). Amounts are
    multiples of `step` since that is how the seed data's currency amounts
    look (real invoices round to 50/100), not because the model needs it."""
    rng = random.Random(seed)
    out: list[tuple[str, str]] = []
    seen: set[int] = set()
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        amount = rng.randrange(lo, hi, step)
        if amount in seen:
            continue
        seen.add(amount)
        out.append((f"₹{amount:,}.", currency_amount_to_words_en(amount)))
    return out


# ------------------------------------------------------------------ multilingual number corpus
# carrier sentences: {W} = written number, {S} = its spoken form.  Several per kind so the model
# sees each number in different contexts instead of memorising one template.
_CARRIERS = {
    "en": {"currency": ["The bill is {W} only.", "Please pay {W} at the counter.", "It costs {W} in the shop."],
           "count": ["There are {W} students in the class.", "We sold {W} tickets today.", "He bought {W} books."],
           "digits": ["My PIN code is {W}.", "Call me on {W}.", "The reference number is {W}."],
           "percent": ["The attendance was {W} this month.", "She scored {W} in the exam."],
           "temp": ["Today the temperature is {W}.", "The reading showed {W} this morning."],
           "decimal": ["The weight is {W} kilograms.", "The length is {W} metres."]},
    "hi": {"currency": ["कुल बिल {W} है।", "कृपया काउंटर पर {W} दीजिए।", "यह दुकान में {W} का है।"],
           "count": ["कक्षा में {W} बच्चे हैं।", "आज हमने {W} टिकट बेचे।", "उसने {W} किताबें खरीदीं।"],
           "digits": ["मेरा पिन कोड {W} है।", "मुझे {W} पर फ़ोन कीजिए।", "संदर्भ संख्या {W} है।"],
           "percent": ["इस महीने उपस्थिति {W} रही।", "उसे परीक्षा में {W} मिले।"],
           "temp": ["आज तापमान {W} है।", "आज सुबह रीडिंग {W} थी।"],
           "decimal": ["वज़न {W} किलोग्राम है।", "लंबाई {W} मीटर है।"]},
    "ta": {"currency": ["மொத்த பில் {W} ஆகும்.", "தயவுசெய்து கவுண்டரில் {W} செலுத்தவும்.", "இது கடையில் {W} விலை."],
           "count": ["வகுப்பில் {W} மாணவர்கள் உள்ளனர்.", "இன்று {W} டிக்கெட்டுகள் விற்றோம்.", "அவர் {W} புத்தகங்கள் வாங்கினார்."],
           "digits": ["என் பின் கோடு {W} ஆகும்.", "எனக்கு {W} எண்ணில் அழையுங்கள்.", "குறிப்பு எண் {W} ஆகும்."],
           "percent": ["இந்த மாதம் வருகை {W} ஆக இருந்தது.", "அவர் தேர்வில் {W} பெற்றார்."],
           "temp": ["இன்று வெப்பநிலை {W} ஆகும்.", "இன்று காலை அளவு {W} காட்டியது."],
           "decimal": ["எடை {W} கிலோகிராம்.", "நீளம் {W} மீட்டர்."]},
}
_KINDS = ["currency", "count", "digits", "percent", "temp", "decimal"]
_CATEGORY = {"currency": "currency", "count": "number", "digits": "number", "decimal": "number",
             "percent": "unit", "temp": "unit"}


def _number_pair(kind: str, lang: str, rng: random.Random) -> tuple[str, str]:
    """(written, spoken) for one number of the given kind."""
    w = WORDS[lang]
    if kind == "currency":
        amount = rng.choice([rng.randrange(10, 1000, 5), rng.randrange(100, 20_000, 50),
                             rng.randrange(1_000, 99_999, 25)])
        return f"₹{amount:,}", currency_to_words(amount, lang)
    if kind == "count":
        n = rng.choice([rng.randrange(2, 100), rng.randrange(100, 1000), rng.randrange(1000, 20_000)])
        return (f"{n:,}" if n >= 1000 and rng.random() < 0.5 else str(n)), cardinal(n, lang)
    if kind == "digits":
        d = "".join(rng.choice("0123456789") for _ in range(rng.choice([4, 6, 6, 10])))
        return d, digits_to_words(d, lang)
    if kind == "percent":
        n = rng.randrange(1, 100)
        return f"{n}%", f"{cardinal(n, lang)} {w['percent']}"
    if kind == "temp":
        n = rng.randrange(5, 48)
        return f"{n}°C", f"{cardinal(n, lang)} {w['degrees_c']}"
    whole = rng.randrange(1, 100)
    frac = str(rng.randrange(1, 100)) if rng.random() < 0.5 else str(rng.randrange(1, 10))
    return f"{whole}.{frac}", decimal_to_words(whole, frac, lang)


def augment_number_corrections(lang: str, n: int, *, seed: int = 0,
                               rotate: bool = True) -> list[tuple[str, str, str]]:
    """`n` synthetic (written sentence, spoken sentence, category) triples for `lang`.

    Mixes cardinals, currency, PIN/phone digit strings, percentages, temperatures and decimals
    in several carrier sentences.  Deterministic for a given seed; no duplicate sentences.
    `rotate=False` draws the kind at random, which allows more than ~500 unique sentences (the
    percent/temperature kinds have only a few hundred possible sentences)."""
    rng = random.Random(f"{lang}:{seed}")
    out: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    tries = 0
    while len(out) < n and tries < n * 30:
        tries += 1
        kind = _KINDS[len(out) % len(_KINDS)] if rotate else rng.choice(_KINDS)
        written, spoken = _number_pair(kind, lang, rng)
        carrier = rng.choice(_CARRIERS[lang][kind])
        sentence = carrier.replace("{W}", written)
        if sentence in seen:
            continue
        seen.add(sentence)
        out.append((sentence, carrier.replace("{W}", spoken), _CATEGORY[kind]))
    return out
