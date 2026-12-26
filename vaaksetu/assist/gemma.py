"""Gemma correction assistant (local, via Ollama).

Gemma never changes model output on its own and is never used at inference
time.  It only *suggests* a correction that the human accepts or edits before
it is stored as training data:

  * STT: suggest a corrected transcript following the house conventions;
  * TTS: suggest the spoken form (how a written sentence should be read).

Because a small local model is unreliable (it loops, copies its own few-shot example,
romanises Hindi/Tamil, mangles numbers), every suggestion is
  1. given a verified number glossary computed from the sentence (`numwords.py`) so it does not
     have to invent Tamil/Hindi number words,
  2. validated (`check_*`) and retried once with a stricter prompt, and
  3. returned together with a list of problems, which the UI shows next to the suggestion.

Default model: `gemma3n:e2b` (runs on a 4 GB GPU / CPU).  Override with the
VAAKSETU_GEMMA_MODEL env var, e.g. a Gemma 4 tag once pulled into Ollama.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import urllib.error
import urllib.request

from ..config import LANGS
from ..numwords import WORDS, cardinal, code_to_words, digits_to_words

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
MODEL = os.environ.get("VAAKSETU_GEMMA_MODEL", "gemma3n:e2b")
# first call includes loading the model (slow on CPU / when the GPU is busy training)
TIMEOUT = float(os.environ.get("VAAKSETU_GEMMA_TIMEOUT", "600"))
# Whisper + VITS need the (small) GPU; Gemma runs on CPU by default so the two never fight
# for VRAM (that contention made the STT tab hang).  VAAKSETU_GEMMA_GPU_LAYERS=999 -> GPU.
GPU_LAYERS = int(os.environ.get("VAAKSETU_GEMMA_GPU_LAYERS", "0"))
KEEP_ALIVE = os.environ.get("VAAKSETU_GEMMA_KEEP_ALIVE", "60m")   # stay loaded between demo clicks

CONVENTIONS = """Target writing conventions:
- names: correct spelling in the sentence's own script
- Greek letters used as scientific terms: Unicode symbol (alpha -> α, beta -> β, gamma -> γ)
- money: ₹ followed by digits with thousands separators (₹2,500); decimal paise are kept
  as given (₹5,850.50)
- dates: DD/MM/YYYY (15/08/2024) or DD-MM-YYYY (24-07-2026) - use whichever separator the
  source already uses, don't rewrite one into the other
- times: 24-hour HH:MM (14:30, 18:00)
- vehicle numbers / IDs / codes: uppercase; no spaces, or hyphens exactly where the source
  has them (TN09AB1234 or TN88-AB-1234) - don't add or remove hyphens that weren't asked for
- PIN codes, phone numbers and account numbers: plain digits without ₹, separators or dates
- measurements: symbol form (37°C, 45%, 5 µg)
- technical/domain acronyms transliterated into the sentence's script (எல்பிஜி/LPG,
  ஜிபிஎஸ்/GPS) and code-mixed loanwords (டாஷ்போர்டு/dashboard, ஃப்ளீட் மேனேஜர்/fleet
  manager): keep the existing transliteration, don't translate or romanize it"""


_resolved: str | None = None


def _resolve_model() -> str | None:
    """Name of the installed Ollama model to use, or None if none matches.

    Prefers the configured tag; otherwise accepts any installed model of the same
    family (e.g. a `llamacpp:<sha>` import of gemma3n) so a renamed install still works.
    """
    global _resolved
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as r:
            models = json.loads(r.read())["models"]
    except (urllib.error.URLError, OSError, KeyError, ValueError):
        return _resolved
    family = MODEL.split(":")[0]
    names = [m["name"] for m in models]
    if MODEL in names:
        _resolved = MODEL
    else:
        _resolved = next((m["name"] for m in models
                          if m["name"].startswith(family)
                          or family in (m.get("details", {}).get("families") or [])
                          or m.get("details", {}).get("family") == family), None)
    return _resolved


_LABEL = re.compile(r"^\s*(corrected( transcript)?|spoken( form)?|transcript|sentence|output|answer)\s*:\s*",
                    re.IGNORECASE)


def _clean(text: str) -> str:
    """Model answers come wrapped in quotes / fences / labels and sometimes span several lines;
    keep *all* of the sentence (the old first-line-only version cut long answers short)."""
    text = re.sub(r"```[a-z]*", "", text or "")
    lines = [_LABEL.sub("", ln).strip() for ln in text.splitlines() if ln.strip()]
    return " ".join(lines).strip("`\"'“”‘’ \n")


def _generate(prompt: str, timeout: float | None = None, *, max_tokens: int = 200) -> str:
    model = _resolved or _resolve_model() or MODEL
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "keep_alive": KEEP_ALIVE,
                       "options": {"temperature": 0.1, "num_predict": max_tokens, "num_ctx": 4096,
                                   "repeat_penalty": 1.1, "num_gpu": GPU_LAYERS,
                                   "stop": ["\nSentence:", "\nTranscript:", "\n\n"]}}).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout or TIMEOUT) as r:
        return _clean(json.loads(r.read().decode("utf-8"))["response"])


def _budget(text: str, factor: float = 4.0) -> int:
    """Generous but bounded token budget that scales with the input (long sentences were cut off
    at a fixed 200 tokens; short ones were allowed to ramble)."""
    return int(min(1536, 120 + factor * len(text)))


def available() -> bool:
    return _resolve_model() is not None


# ------------------------------------------------------------------ number glossary
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_DATE = re.compile(r"\b(\d{1,2})([/-])(\d{1,2})\2(\d{4})\b")
_TIME = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
# vehicle numbers / IDs: capitals and digits mixed, optional hyphens (TN09AB1234, TN88-AB-1234)
_CODE = re.compile(r"\b(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d)[A-Z0-9]+(?:-[A-Z0-9]+)*\b")
_MONTHS = {
    "en": "january february march april may june july august september october november december".split(),
    "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
    "ta": "ஜனவரி பிப்ரவரி மார்ச் ஏப்ரல் மே ஜூன் ஜூலை ஆகஸ்ட் செப்டம்பர் அக்டோபர் நவம்பர் டிசம்பர்".split(),
}


def _time_words(h: int, m: int, lang: str) -> str:
    if lang == "ta":
        return f"{cardinal(h, lang)} மணி" if m == 0 else f"{cardinal(h, lang)} {cardinal(m, lang)}"
    if lang == "hi":
        return f"{cardinal(h, lang)} बजे" if m == 0 else f"{cardinal(h, lang)} बजकर {cardinal(m, lang)} मिनट"
    if m == 0:
        return f"{cardinal(h, lang)} hundred hours"
    return f"{cardinal(h, lang)} {'oh ' + cardinal(m, lang) if m < 10 else cardinal(m, lang)}"


_SYMBOLS = (("₹", "rupees"), ("%", "percent"), ("°C", "degrees_c"))


def readings(text: str, lang: str) -> list[tuple[str, str]]:
    """Verified (written, spoken) pairs for the dates, times, codes and numbers in `text`
    (currency, percent and temperature symbols attached to their number)."""
    out, covered = [], []
    for m in _DATE.finditer(text):
        d, mo, y = int(m.group(1)), int(m.group(3)), int(m.group(4))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            out.append((m.group(), f"{cardinal(d, lang)} {_MONTHS[lang][mo - 1]} {cardinal(y, lang)}"))
            covered.append(m.span())
    for m in _TIME.finditer(text):
        out.append((m.group(), _time_words(int(m.group(1)), int(m.group(2)), lang)))
        covered.append(m.span())
    for m in _CODE.finditer(text):
        if not any(a <= m.start() < b for a, b in covered):
            out.append((m.group(), code_to_words(m.group(), lang)))
            covered.append(m.span())
    seen = set()
    for m in _NUM.finditer(text):
        if any(a <= m.start() < b for a, b in covered):
            continue
        raw = m.group().rstrip(",.")
        plain = raw.replace(",", "")
        pre = text[max(m.start() - 1, 0):m.start()] == "₹"
        tail = text[m.start() + len(raw):]
        try:
            if "." in plain:
                whole, frac = plain.split(".", 1)
                words = f"{cardinal(int(whole), lang)} {WORDS[lang]['point']} {digits_to_words(frac, lang)}"
            elif len(plain) >= 5 and "," not in raw and not pre:
                words = digits_to_words(plain, lang)                      # phone number / PIN
            elif len(plain) <= 7 and not (len(plain) > 2 and plain[0] == "0"):
                words = cardinal(int(plain), lang)
            else:
                words = digits_to_words(plain, lang)
        except ValueError:
            continue
        src = raw
        if pre:
            src, words = "₹" + raw, f"{words} {WORDS[lang]['rupees']}"
        elif tail.startswith("%"):
            src, words = raw + "%", f"{words} {WORDS[lang]['percent']}"
        elif tail.startswith("°C"):
            src, words = raw + "°C", f"{words} {WORDS[lang]['degrees_c']}"
        if src not in seen:
            seen.add(src)
            out.append((src, words))
    return out


def number_glossary(text: str, lang: str) -> str:
    """Verified readings of the dates, times and numbers in `text`, so the model copies them
    instead of inventing Tamil/Hindi number words.  This only feeds the *suggestion* the human
    reviews - it is never applied to model input or output."""
    rows = readings(text, lang)
    if not rows:
        return ""
    return ("Verified readings (use these exact words):\n"
            + "\n".join(f"- {src} = {words}" for src, words in rows) + "\n")


def _squash(s: str) -> str:
    return "".join(_tokens(s))


def missing_readings(out: str, text: str, lang: str) -> list[str]:
    """Written items whose verified reading is absent from `out` (spacing/punctuation ignored)."""
    flat = _squash(out)
    return [src for src, words in readings(text, lang) if _squash(words) not in flat]


# ------------------------------------------------------------------ validation
_SCRIPT = {"en": ("English letters", r"[A-Za-z]"),
           "hi": ("Devanagari script", r"[ऀ-ॿ]"),
           "ta": ("Tamil script", r"[஀-௿]")}
_EXAMPLE = {"en": ("The fare is ₹35.", "the fare is thirty five rupees"),
            "hi": ("किराया ₹35 है।", "किराया पैंतीस रुपये है"),
            "ta": ("பேருந்து கட்டணம் ₹35.", "பேருந்து கட்டணம் முப்பத்தைந்து ரூபாய்")}


def script_ok(spoken: str, lang: str) -> bool:
    """True if the spoken form is written only in the language's script (no digits / other scripts)."""
    letters = [ch for ch in spoken if ch.isalpha()]
    pat = re.compile(_SCRIPT[lang][1])
    return bool(letters) and all(pat.match(ch) for ch in letters) and not any(ch.isdigit() for ch in spoken)


_PUNCT = ".,;:!?\"'()[]{}।॥…“”‘’-–—`"


def _tokens(text: str) -> list[str]:
    """Whitespace tokens, lower-cased, edge punctuation stripped (Python's \\w splits Tamil/Hindi
    words at their vowel signs, so a regex word-split is wrong for these scripts)."""
    return [t for t in (w.strip(_PUNCT).lower() for w in text.split()) if t]


def _looping(out: str) -> bool:
    """Small models fall into 'x, y, x, y, ...' loops: any word 4-gram repeated 3+ times
    (4, not 3, so legitimate runs like digit-by-digit 'zero zero zero' are not flagged)."""
    words = _tokens(out)
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return bool(grams) and max(grams.count(g) for g in set(grams)) >= 3


def _unchanged_words_kept(out: str, text: str) -> float:
    """Share of the source's plain words (no digits/symbols/Latin codes) that survive in `out`.
    Spoken-form and correction suggestions should only touch numbers/symbols/errors; a low score
    means the model reworded or misspelled the rest."""
    toks = _tokens(text)
    # in Tamil/Hindi text, Latin tokens are codes/acronyms that get spelled out - not "plain" words
    plain = [w for w in toks if not any(c.isdigit() for c in w) and len(w) >= 3
             and (text.isascii() or not w.isascii())]
    if not plain:
        return 1.0
    out_words = set(_tokens(out))
    return sum(w in out_words for w in plain) / len(plain)


def check_spoken(out: str, text: str, lang: str) -> list[str]:
    """Problems with a suggested spoken form (empty list = looks fine)."""
    issues = []
    if not out.strip():
        return ["empty answer"]
    if not script_ok(out, lang):
        issues.append(f"not pure {_SCRIPT[lang][0]} (digits / symbols / other scripts left in)")
    if _looping(out):
        issues.append("repeats itself (model got stuck in a loop)")
    miss = missing_readings(out, text, lang)
    if miss:
        issues.append("does not use the verified reading of: " + ", ".join(miss))
    ex_in, ex_out = _EXAMPLE[lang]
    if ex_out in out and ex_in not in text:
        issues.append("copied the prompt's example sentence")
    ratio = len(out) / max(len(text), 1)
    if ratio > 6 or ratio < 0.4:
        issues.append(f"length is implausible for this sentence ({ratio:.1f}x the written text)")
    kept = _unchanged_words_kept(out, text)
    if kept < 0.85:
        issues.append(f"changed or misspelled words that did not need changing (kept {kept:.0%}) - compare with the original")
    return issues


def check_transcript(out: str, asr_text: str, lang: str) -> list[str]:
    """Problems with a suggested corrected transcript."""
    issues = []
    if not out.strip():
        return ["empty answer"]
    if _looping(out) and not _looping(asr_text):
        issues.append("repeats itself (model got stuck in a loop)")
    # number words -> digits legitimately shortens/changes a lot ("two thousand" -> "2,000"), so only
    # flag answers that share almost nothing with the transcript
    sim = difflib.SequenceMatcher(None, asr_text.lower(), out.lower()).ratio()
    if sim < 0.2:
        issues.append(f"rewrites the transcript (only {sim:.0%} similar) - probably not a correction")
    ratio = len(out) / max(len(asr_text), 1)
    if ratio > 2.5 or ratio < 0.2:
        issues.append(f"length changed a lot ({ratio:.1f}x)")
    kept = _unchanged_words_kept(out, asr_text)
    if kept < 0.3:
        issues.append(f"changed or misspelled many words (kept {kept:.0%}) - compare with the original")
    if lang != "en" and not any(c.isdigit() for c in out):
        # Tamil/Hindi: with no number produced the only legitimate edit is punctuation, and a small
        # model otherwise just misspells a correct word (e.g. கோயம்புத்தூர் -> கோயம்புத்துர்)
        if _tokens(out) != _tokens(asr_text):
            issues.append("changed words that looked correct (small model misspells Tamil/Hindi) - ignored")
    if lang != "en":
        letters = [c for c in out if c.isalpha()]
        pat = re.compile(_SCRIPT[lang][1] + "|[A-Za-zαβγµ]")      # code-mixed Latin and Greek terms are fine
        if letters and sum(bool(pat.match(c)) for c in letters) / len(letters) < 0.9:
            issues.append(f"answer left {_SCRIPT[lang][0]}")
    return issues


# ------------------------------------------------------------------ suggestions
def suggest_transcript(asr_text: str, lang: str, hint: str = "") -> tuple[str, list[str]]:
    """Suggest a corrected transcript for an ASR output -> (suggestion, problems)."""
    ctx = f"Context from the user: {hint}\n" if hint else ""
    out, issues = "", []
    for attempt in range(2):
        strict = "" if attempt == 0 else (f"IMPORTANT: change as little as possible. Keep every word that is "
                                          f"already correct, keep {_SCRIPT[lang][0]}, do not add anything.\n")
        prompt = (f"You fix speech-recognition transcripts in {LANGS[lang]['name']}.\n{CONVENTIONS}\n{ctx}{strict}"
                  f"Rewrite the transcript applying the conventions and fixing obvious recognition "
                  f"errors. Keep the language and script. Output only the corrected transcript, "
                  f"on one line.\n\nTranscript: {asr_text}\nCorrected:")
        out = _generate(prompt, max_tokens=_budget(asr_text, 2.5))
        issues = check_transcript(out, asr_text, lang)
        if not issues:
            break
    if issues:                                                   # never put a wrong guess in the box
        return asr_text, issues
    return out, []


def suggest_spoken_form(text: str, lang: str) -> tuple[str, list[str]]:
    """Suggest how a written sentence should be read aloud, fully in words -> (suggestion, problems).

    Retries once with a stricter prompt when the answer fails validation (small models like to
    romanise Hindi/Tamil, leave digits in, or loop)."""
    script = _SCRIPT[lang][0]
    glossary = number_glossary(text, lang)
    out, issues = "", []
    for attempt in range(2):
        strict = ("" if attempt == 0 else
                  f"IMPORTANT: use ONLY {script}. No digits, no symbols, no other scripts. "
                  f"Say each part exactly once and stop. Copy every verified reading above "
                  f"letter for letter ({'; '.join(issues)}).\n")
        prompt = (f"Write exactly how this {LANGS[lang]['name']} sentence is read aloud by a native "
                  f"speaker. Expand every number, date, currency symbol, unit, Greek letter and "
                  f"abbreviation into words, using only {script} (letters of codes are spelled out "
                  f"one by one). Keep all other words unchanged. Output only the spoken sentence, "
                  f"on one line.\n{glossary}{strict}\n"
                  f"Sentence: {text}\nSpoken:")
        out = _generate(prompt, max_tokens=_budget(text, 5.0))
        issues = check_spoken(out, text, lang)
        if not issues:
            break
    return out, issues


def warmup() -> bool:
    """Load the model into memory now (first call otherwise costs ~30 s in front of the audience)."""
    if not available():
        return False
    try:
        _generate("Say OK.", timeout=300, max_tokens=8)
        return True
    except (urllib.error.URLError, OSError, KeyError, ValueError):
        return False
