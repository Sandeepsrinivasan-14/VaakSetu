"""Acoustic content checks for the supplied Tamil demonstration sentence."""
from __future__ import annotations

import re
import unicodedata


def phrase_chunks(text: str, words: int) -> list[str]:
    """Split on sentence boundaries first, keeping each written field intact."""
    if words < 1:
        raise ValueError("words must be positive")
    chunks = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        tokens = sentence.split()
        groups = [tokens[i:i + words] for i in range(0, len(tokens), words)]
        if len(groups) > 1 and len(groups[-1]) == 1 and words > 2:
            groups[-1].insert(0, groups[-2].pop())
        chunks.extend(" ".join(group) for group in groups)
    return chunks


def compact(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold()
        if unicodedata.category(c)[0] in "LMN" or c == "₹"
    )


# The recognizer can write a heard number as digits or as Tamil words. Each
# approved spelling below still requires the same value and ordering.
FIELD_PATTERNS = {
    "date": (r"(?:(?<!\d)24072026(?!\d)|(?:24|இருபத்த[ுி]நான்கு)"
             r"ஜூலை(?:2026(?!\d)|இரண்டாயிரத்த[ுி]இருபத்த[ாி]று|இரண்டாயிரத்த[ுி]இருபத்த[ுி]ஆறு))"),
    "time1": r"(?:(?<!\d)1430(?!\d)|பதினான்கு(?:மணி)?முப்பது)",
    "vehicle": (r"(?:(?<![a-z0-9])tn88ab1234(?![a-z0-9])|டிஎன்(?:எட்டு|எயிட்|எய்ட்){2}ஏபி"
                r"(?:ஒன்று|ஒன்னு|ஒன்)(?:இரண்டு|ரெண்டு|டூ)(?:மூன்று|த்ரீ)(?:நான்கு|போர்|ஃபோர்))"),
    "amount": (r"(?:₹585050(?!\d)|(?<!\d)5850ரூபாய்50(?:பைசா|காசு)|"
               r"(?:ஐந்துஆயிர|ஐந்தாயிர|ஐயாயிர)த்த[ுி]எண்ணூற்ற[ுி]ஐம்பதுரூபாய்ஐம்பது(?:பைசா|காசு))"),
    "time2": r"(?:(?<!\d)1800(?!\d)|பதினெட்டுமணி(?=டெலிவரி|திலிவரி|டெளிவரி|delivery|$))",
}
TERM_PATTERNS = {
    "LPG tanker": r"(?:எல்பிஜி|lpg)(?:டேங்கர்|டாங்கர்|tanker)",
    "GPS sensor": r"(?:ஜிபிஎஸ்|gps)(?:சென்சார்|சென்சர்|sensor)",
    "Trichy": r"திருச்சி",
    "drop status": r"(?:டிராப்|ட்ராப்|drop)(?:ஸ்டேட்டஸ[்ை]|status)",
    "dashboard": r"(?:டாஷ்போர்ட்?|dashbord|dashboard)",
    "update": r"(?:அப்டேட்|அப்டேட்டு|update)",
    "delivery": r"(?:டெலிவரி|திலிவரி|டெளிவரி|delivery)",
    "fleet manager": r"(?:ஃப்ளீட்|ஃப்லீட்|ப்ளீட்|பிலிட்|பிளீட்|fleet)(?:மேனேஜர|manager)",
}


def heard_content(transcript: str) -> tuple[dict[str, bool], dict[str, bool]]:
    heard = compact(transcript)
    return (
        {name: bool(re.search(pattern, heard)) for name, pattern in FIELD_PATTERNS.items()},
        {name: bool(re.search(pattern, heard)) for name, pattern in TERM_PATTERNS.items()},
    )
