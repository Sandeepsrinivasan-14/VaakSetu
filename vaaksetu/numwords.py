"""Number -> words for English, Hindi and Tamil.

Used ONLY to
  * generate synthetic TRAINING pairs (written text, spoken form) for the TTS models
    (`vaaksetu/tts/augment.py`), and
  * give the Gemma correction assistant a verified number glossary, so its *suggestions*
    for the human are not hallucinated.

It is never applied to model input or output at inference time: the models themselves
must learn to read numbers (see docs/TECHNICAL.md).  The Hindi and Tamil tables are checked
against the hand-written spoken forms of the seed catalogue in tests/test_core.py.
"""
from __future__ import annotations

# ----------------------------------------------------------------------------- English
_EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
            "eighteen", "nineteen"]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _en_below_100(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    tens, rem = divmod(n, 10)
    return _EN_TENS[tens] + (f" {_EN_ONES[rem]}" if rem else "")


def _en_below_1000(n: int) -> str:
    if n < 100:
        return _en_below_100(n)
    hundreds, rem = divmod(n, 100)
    s = f"{_EN_ONES[hundreds]} hundred"
    return s + (f" and {_en_below_100(rem)}" if rem else "")


def en_cardinal(n: int) -> str:
    """English cardinal in the seed catalogue's style ("seven hundred and fifty")."""
    if n == 0:
        return "zero"
    if n < 0 or n > 9_999_999:
        raise ValueError(f"supports 0-9,999,999, got {n}")
    parts = []
    for scale, name in ((1_000_000, "million"), (1_000, "thousand")):
        if n >= scale:
            count, n = divmod(n, scale)
            parts.append(f"{_en_below_1000(count)} {name}")
    if n:
        parts.append(_en_below_1000(n))
    return " ".join(parts)


# ----------------------------------------------------------------------------- Hindi
_HI_0_99 = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस "
    "तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस "
    "चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास "
    "पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ "
    "साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
    "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी "
    "अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी "
    "नब्बे इक्यानवे बानवे तिरानवे चौरानवे पंचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे").split()
assert len(_HI_0_99) == 100


def hi_cardinal(n: int) -> str:
    if n < 0 or n > 99_999_999:
        raise ValueError(f"supports 0-99,999,999, got {n}")
    if n < 100:
        return _HI_0_99[n]
    parts = []
    for scale, name in ((10_000_000, "करोड़"), (100_000, "लाख"), (1_000, "हज़ार"), (100, "सौ")):
        count, n = divmod(n, scale)
        if count:
            parts.append(f"{_HI_0_99[count]} {name}")
    if n:
        parts.append(_HI_0_99[n])
    return " ".join(parts)


# ----------------------------------------------------------------------------- Tamil
_TA_UNITS = ["", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது"]
_TA_TEENS = ["பத்து", "பதினொன்று", "பன்னிரண்டு", "பதிமூன்று", "பதினான்கு", "பதினைந்து", "பதினாறு",
             "பதினேழு", "பதினெட்டு", "பத்தொன்பது"]
_TA_TENS = {2: "இருபது", 3: "முப்பது", 4: "நாற்பது", 5: "ஐம்பது", 6: "அறுபது", 7: "எழுபது",
            8: "எண்பது", 9: "தொண்ணூறு"}
# tens stem used when a unit follows (இருபது -> இருபத்), and the consonant that joins a vowel-initial unit
_TA_TENS_STEM = {2: "இருபத்", 3: "முப்பத்", 4: "நாற்பத்", 5: "ஐம்பத்", 6: "அறுபத்", 7: "எழுபத்",
                 8: "எண்பத்", 9: "தொண்ணூற்"}
_TA_JOIN = {2: "த", 3: "த", 4: "த", 5: "த", 6: "த", 7: "த", 8: "த", 9: "ற"}
# independent vowel -> dependent vowel sign (to fuse onto the joining consonant)
_TA_VOWEL_SIGN = {"அ": "", "ஆ": "ா", "இ": "ி", "ஈ": "ீ", "உ": "ு", "ஊ": "ூ", "எ": "ெ", "ஏ": "ே",
                  "ஐ": "ை", "ஒ": "ொ", "ஓ": "ோ", "ஔ": "ௌ"}
_TA_HUNDREDS = {1: ("நூறு", "நூற்று"), 2: ("இருநூறு", "இருநூற்று"), 3: ("முந்நூறு", "முந்நூற்று"),
                4: ("நானூறு", "நானூற்று"), 5: ("ஐநூறு", "ஐந்நூற்று"), 6: ("அறுநூறு", "அறுநூற்று"),
                7: ("எழுநூறு", "எழுநூற்று"), 8: ("எண்ணூறு", "எண்ணூற்று"),
                9: ("தொள்ளாயிரம்", "தொள்ளாயிரத்து")}
_TA_THOUSANDS = {1: "ஆயிரம்", 2: "இரண்டாயிரம்", 3: "மூன்றாயிரம்", 4: "நான்காயிரம்", 5: "ஐயாயிரம்",
                 6: "ஆறாயிரம்", 7: "ஏழாயிரம்", 8: "எட்டாயிரம்", 9: "ஒன்பதாயிரம்", 10: "பத்தாயிரம்"}


def _ta_below_100(n: int) -> str:
    if n < 10:
        return _TA_UNITS[n] if n else "பூஜ்ஜியம்"
    if n < 20:
        return _TA_TEENS[n - 10]
    tens, unit = divmod(n, 10)
    if not unit:
        return _TA_TENS[tens]
    word = _TA_UNITS[unit]
    sign = _TA_VOWEL_SIGN.get(word[0])
    if sign is None:                                    # consonant-initial: இருபத்து மூன்று
        return f"{_TA_TENS_STEM[tens]}து {word}"
    return _TA_TENS_STEM[tens] + _TA_JOIN[tens] + sign + word[1:]     # vowel-initial: இருபத்தைந்து


def _ta_with_suffix(count: int, one: str) -> str:
    """'<count> ஆயிரம்' / 'லட்சம்' style: irregular small forms, otherwise spaced words."""
    return one if count == 1 else f"{_ta_below_100(count)} {one}"


def ta_cardinal(n: int) -> str:
    """Tamil cardinal, e.g. 5850 -> ஐயாயிரத்து எண்ணூற்று ஐம்பது (the catalogue's own phrasing)."""
    if n < 0 or n > 9_999_999:
        raise ValueError(f"supports 0-9,999,999, got {n}")
    if n < 100:
        return _ta_below_100(n)
    parts: list[str] = []
    lakhs, n = divmod(n, 100_000)
    thousands, n = divmod(n, 1_000)
    hundreds, rest = divmod(n, 100)
    if lakhs:
        word = "லட்சத்து" if (thousands or hundreds or rest) else "லட்சம்"
        parts.append(f"{'ஒரு' if lakhs == 1 else _ta_below_100(lakhs)} {word}")
    if thousands:
        more = bool(hundreds or rest)
        if thousands in _TA_THOUSANDS:
            w = _TA_THOUSANDS[thousands]
        else:
            w = f"{_ta_below_100(thousands)} ஆயிரம்"
        parts.append(w[:-2] + "த்து" if more and w.endswith("ம்") else w)      # ஆயிரம் -> ஆயிரத்து
    if hundreds:
        parts.append(_TA_HUNDREDS[hundreds][1 if rest else 0])
    if rest:
        parts.append(_ta_below_100(rest))
    return " ".join(parts)


# ----------------------------------------------------------------------------- shared helpers
_DIGITS = {
    "en": "zero one two three four five six seven eight nine".split(),
    "hi": "शून्य एक दो तीन चार पाँच छह सात आठ नौ".split(),
    "ta": "பூஜ்ஜியம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது".split(),
}
WORDS = {"en": {"rupees": "rupees", "point": "point", "percent": "percent", "degrees_c": "degrees celsius"},
         "hi": {"rupees": "रुपये", "point": "दशमलव", "percent": "प्रतिशत", "degrees_c": "डिग्री सेल्सियस"},
         "ta": {"rupees": "ரூபாய்", "point": "புள்ளி", "percent": "சதவீதம்", "degrees_c": "டிகிரி செல்சியஸ்"}}
_CARDINAL = {"en": en_cardinal, "hi": hi_cardinal, "ta": ta_cardinal}


def cardinal(n: int, lang: str) -> str:
    return _CARDINAL[lang](n)


def digits_to_words(digits: str, lang: str) -> str:
    """Read a digit string one digit at a time (PIN codes, phone numbers)."""
    return " ".join(_DIGITS[lang][int(d)] for d in digits if d.isdigit())


def decimal_to_words(whole: int, frac: str, lang: str) -> str:
    return f"{cardinal(whole, lang)} {WORDS[lang]['point']} {digits_to_words(frac, lang)}"


def currency_to_words(amount: int, lang: str) -> str:
    return f"{cardinal(amount, lang)} {WORDS[lang]['rupees']}"


# ----------------------------------------------------------------------------- codes (vehicle / ID numbers)
# Convention of the seed catalogue: letters and digits of a code are spelled one by one, in the
# language's own script (Hindi/Tamil use the English letter and digit names transliterated).
_LETTERS = {
    "en": "a b c d e f g h i j k l m n o p q r s t u v w x y z".split(),
    "hi": "ए बी सी डी ई एफ़ जी एच आई जे के एल एम एन ओ पी क्यू आर एस टी यू वी डब्ल्यू एक्स वाई ज़ेड".split(),
    "ta": "ஏ பி சி டி ஈ எப் ஜி ஹெச் ஐ ஜே கே எல் எம் என் ஓ பீ கியூ ஆர் எஸ் டி யூ வி டபிள்யூ எக்ஸ் ஒய் இசட்".split(),
}
_CODE_DIGITS = {
    "en": _DIGITS["en"],
    "hi": "ज़ीरो वन टू थ्री फ़ोर फ़ाइव सिक्स सेवन एट नाइन".split(),
    "ta": "ஜீரோ ஒன் டூ த்ரீ போர் பைவ் சிக்ஸ் செவன் எய்ட் நைன்".split(),
}
assert all(len(v) == 26 for v in _LETTERS.values()) and all(len(v) == 10 for v in _CODE_DIGITS.values())


def code_to_words(code: str, lang: str) -> str:
    """Spell a code like TN09AB1234 / TN88-AB-1234 letter by letter and digit by digit."""
    out = []
    for ch in code:
        if ch.isascii() and ch.isalpha():
            out.append(_LETTERS[lang][ord(ch.upper()) - 65])
        elif ch.isdigit():
            out.append(_CODE_DIGITS[lang][int(ch)])
    return " ".join(out)
