"""VaakSetu web app - the human-in-the-loop correction UI.

  python app/app.py        ->  http://127.0.0.1:7860

Tabs
  0. About            : what the project is, how it learns, active versions, results, system status
  1. Speech -> Text   : record/upload, transcribe, correct (optionally with a Gemma suggestion), save
  2. Text -> Speech   : synthesize, give the spoken form or a recording, save
  3. Train & Versions : dataset stats, recent corrections (undo), train next version, rollback
  4. Compare          : same input through two versions side by side
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import setup_console  # noqa: E402

setup_console()
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from vaaksetu.assist import gemma  # noqa: E402
from vaaksetu.audio import _ffmpeg_exe, decode_audio_file, split_chunks  # noqa: E402
from vaaksetu.config import LANGS, ROOT, SAMPLE_RATE, load_config  # noqa: E402
from vaaksetu.data.store import DataStore  # noqa: E402
from vaaksetu.learning import (cycle_stt, cycle_tts, free_gpu, record_stt_correction,  # noqa: E402
                               record_tts_correction)
from vaaksetu.registry import Registry, model_dir  # noqa: E402


def _unknown_version_error(e: Exception, key: str, version: str) -> "gr.Error":
    known = ", ".join(["base"] + available_versions(key))
    return gr.Error(f"Can't load {key} version '{version}' ({e}). Versions on disk: {known}")


LANG_CHOICES = [(v["name"], k) for k, v in LANGS.items()]
DEFAULT_LANGUAGE = "ta"
TTS_SAMPLES = {
    "ta": (
        "24-07-2026 அன்று 14:30 மணிக்குள் மதுரைக்கு வரவிருந்த எல்பிஜி டேங்கர் "
        "TN88-AB-1234, ஜிபிஎஸ் சென்சார் பழுதாகி திருச்சி அருகே தாமதமாக உள்ளது. "
        "ஓட்டுநர் அவசரகால பழுதுபார்ப்புக்கு ₹5,850.50 செலவழித்துள்ளார். "
        "தயவுசெய்து டிராப் ஸ்டேட்டஸை டாஷ்போர்டில் உடனடியாக அப்டேட் செய்துவிட்டு, "
        "தாமதம் 18:00 டெலிவரி நேரத்தை பாதிக்கும் என்று ஃப்ளீட் மேனேஜருக்குத் தெரிவிக்கவும்."
    ),
    "hi": "टैंकर 18:00 बजे पहुँचेगा। मरम्मत पर ₹5,850.50 खर्च हुए।",
    "en": "The tanker will arrive at 18:00. The repair cost ₹5,850.50.",
}
FLEET_TAMIL_TEXT = TTS_SAMPLES["ta"]
HOTEL_TAMIL_SEGMENTS = [
    row["text"] for row in json.loads((ROOT / "data" / "hotel_tamil_demo.json").read_text(encoding="utf-8"))["segments"]
]
HOTEL_TAMIL_TEXT = " ".join(HOTEL_TAMIL_SEGMENTS)
TAMIL_DEMO_TEXTS = {"hotel": HOTEL_TAMIL_TEXT, "fleet": FLEET_TAMIL_TEXT}
TTS_SAMPLES["ta"] = HOTEL_TAMIL_TEXT
# Written for the English voice: it reads words and ₹ amounts well, but not dates, times or codes.
HOTEL_ENGLISH_TEXT = (
    "Last week a family booked two rooms at our hotel for a short holiday. "
    "The rent for each room is ₹2,500 per night, and breakfast is free. "
    "A taxi from the airport to the hotel costs ₹1,250. "
    "The rooms have wireless internet, air conditioning and a television. "
    "The guests showed their identity cards at the reception. "
    "They paid ₹8,400 online, and the balance will be paid when they leave."
)
TTS_SAMPLES["en"] = HOTEL_ENGLISH_TEXT
# name -> (label, language, text)
DEMO_PARAGRAPHS = {
    "hotel": ("Tamil · Hotel booking (new)", "ta", HOTEL_TAMIL_TEXT),
    "fleet": ("Tamil · Fleet alert (earlier)", "ta", FLEET_TAMIL_TEXT),
    "hotel_en": ("English · Hotel booking", "en", HOTEL_ENGLISH_TEXT),
}
DEMO_CHOICES = [(label, name) for name, (label, _, _) in DEMO_PARAGRAPHS.items()]
DEFAULT_PARAGRAPH = {"ta": "hotel", "en": "hotel_en"}      # what each language's text box starts with
CATEGORIES = ["name", "number", "currency", "date", "time", "alnum", "greek", "unit", "symbol",
              "general", "other"]
# The hosted demo (space_app.py) has this same interface but cannot store corrections, train or roll back.
PUBLIC = os.environ.get("VAAKSETU_PUBLIC_DEMO") == "1"
store = None if PUBLIC else DataStore()
PUBLIC_MAX_CHARS = 1500
PUBLIC_NOTE = ("*Public demo: corrections are not saved and training is switched off here. "
               "Those run in the local app.*")


def _public_summary() -> dict:
    """Counts and version history written by scripts/stage_space.py (no correction texts)."""
    path = ROOT / "data" / "public_training_summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"stats": [], "versions": []}


def _check_length(text: str) -> None:
    if PUBLIC and len(text) > PUBLIC_MAX_CHARS:
        raise gr.Error(f"The public demo reads up to {PUBLIC_MAX_CHARS} characters at a time.")
_lock = threading.Lock()            # one model-touching operation at a time (4 GB GPU)
_training = threading.Event()       # set while a training run owns the lock
_engines: dict = {}


@contextlib.contextmanager
def exclusive():
    """Serialise model use.  While training holds the GPU, say so immediately instead of leaving
    the click hanging (Gradio would otherwise just show a spinner for the whole training run)."""
    if _training.is_set():
        raise gr.Error("Training is running - speech models are unavailable until it finishes "
                       "(watch the log on the 'Train & Versions' tab).")
    if not _lock.acquire(timeout=120):
        raise gr.Error("The models are busy loading. Please try again in a moment.")
    try:
        yield
    finally:
        _lock.release()


def stt_engine():
    if "stt" not in _engines:
        from vaaksetu.stt.router import RoutedSTT
        _engines["stt"] = RoutedSTT()
    return _engines["stt"]


def tts_engine():
    if "tts" not in _engines:
        from vaaksetu.tts.engine import TTSEngine
        _engines["tts"] = TTSEngine()
    return _engines["tts"]


def checkpoint_on_disk(key: str, version: str) -> bool:
    path = model_dir(key, version)
    if key.startswith("stt"):
        adapter = path / "adapter"
        return (adapter / "adapter_config.json").is_file() and any(
            (adapter / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")
        )
    full = any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin"))
    compact = all((path / name).is_file() for name in ("overlay.safetensors", "base-checkpoint.json"))
    return all((path / name).is_file() for name in ("config.json", "vocab.json")) and (full or compact)


def available_versions(key: str) -> list[str]:
    return [v for v in Registry().versions(key) if checkpoint_on_disk(key, v)]


def versions(key: str) -> list[str]:
    installed = available_versions(key)
    active = Registry().active(key)
    choices = ["active"] if active == "base" or active in installed else []
    return choices + ["base"] + installed


def version_selection(key: str, selected: str = "active", **kwargs):
    choices = versions(key)
    return gr.Dropdown(choices=choices, value=selected if selected in choices else choices[0], **kwargs)


def rollback_selection(key: str, selected: str | None = None, **kwargs):
    choices = ["base"] + available_versions(key)
    return gr.Dropdown(choices=choices, value=selected if selected in choices else None, **kwargs)


def localized_sample(lang: str, text: str | None):
    if not text or text in TTS_SAMPLES.values() or text in TAMIL_DEMO_TEXTS.values():
        return TTS_SAMPLES.get(lang, "")
    return gr.skip()


def load_clip(path) -> np.ndarray:
    """Recording/upload (any format the browser produces) -> mono 16 kHz float32."""
    if not path:
        raise gr.Error("Record or upload audio first.")
    try:
        return decode_audio_file(path, SAMPLE_RATE)
    except RuntimeError as e:
        raise gr.Error(str(e))


# ---------------------------------------------------------------- STT tab
MAX_AUDIO_S = 180 if PUBLIC else 300
SILENCE_PEAK = 0.001


def transcribe_long(eng, wav, lang) -> str:
    if len(wav) < 1600:                                  # <0.1 s: nothing to transcribe
        raise gr.Error("Audio is too short / empty.")
    # Whisper hallucinates words on silence. The floor is -60 dBFS: real quiet recordings (FLEURS English
    # has clips peaking at 0.002) transcribe fine, and the older 0.005 floor wrongly rejected them.
    if not np.isfinite(wav).all() or float(abs(wav).max()) < SILENCE_PEAK:
        raise gr.Error("No speech detected - the audio is silent. Check the microphone / file.")
    if len(wav) > MAX_AUDIO_S * SAMPLE_RATE:
        raise gr.Error(f"Audio is longer than {MAX_AUDIO_S // 60} minutes - please use a shorter clip.")
    return " ".join(t for t in eng.transcribe(split_chunks(wav), lang, batch_size=4) if t).strip()


def do_transcribe(audio, lang, version):
    wav = load_clip(audio)
    with exclusive():
        eng = stt_engine()
        try:
            v = eng.use(version)
        except OSError as e:
            raise _unknown_version_error(e, "stt", version)
        text = transcribe_long(eng, wav, lang)
        v = eng.label(lang) if hasattr(eng, "label") else v
    if not text:
        gr.Warning("Nothing was recognised. Speak closer to the microphone or choose another language.")
    return text, text, v


def _gemma_ready() -> None:
    if not gemma.available():
        raise gr.Error(f"Ollama model '{gemma.MODEL}' not reachable at {gemma.OLLAMA_URL}. "
                       "Start Ollama (`ollama serve`) or write the correction by hand.")


def _gemma_note(issues: list[str]) -> str:
    if not issues:
        return "Gemma's suggestion looks plausible - still read it before saving."
    return "⚠️ **Check this suggestion before saving:** " + "; ".join(issues) + "."


def do_gemma_stt(text, lang, hint):
    if not (text or "").strip():
        raise gr.Error("Transcribe first (or type a transcript) so Gemma has something to correct.")
    _gemma_ready()
    try:
        out, issues = gemma.suggest_transcript(text, lang, hint)
    except (OSError, ValueError, KeyError) as e:
        raise gr.Error(f"Gemma request failed: {e}")
    return out, _gemma_note(issues)


def do_save_stt(audio, lang, model_out, corrected, used_version, category):
    if not (corrected or "").strip():
        raise gr.Error("Type the correct transcript first.")
    wav = load_clip(audio)
    if float(abs(wav).max()) < SILENCE_PEAK:
        raise gr.Error("The audio is silent - it can't be used as training data.")
    before = {r["uid"] for r in store.samples("stt", lang=lang, role="correction")}
    uid = record_stt_correction(store, audio=wav, lang=lang, model_output=model_out or "",
                                corrected=corrected, model_version=used_version or "unknown",
                                category=category)
    after = {r["uid"] for r in store.samples("stt", lang=lang, role="correction")}
    notes = []
    if uid in before:
        notes.append("an identical correction was already stored - nothing new added")
    if before - after:
        notes.append(f"replaced {len(before - after)} earlier correction(s) of the same audio "
                     "(kept in the database as retired - restorable)")
    if (model_out or "").strip() == corrected.strip():
        notes.append("transcript unchanged: stored as a verified-correct sample")
    return (f"Saved as training sample `{uid}`. It will be used in the next STT training run."
            + ("  \n" + "; ".join(notes) + "." if notes else ""))


# ---------------------------------------------------------------- TTS tab
# VITS is reliable on short utterances but becomes unstable on long Tamil paragraphs.
# The UI therefore treats long input as one utterance for the user, while synthesizing
# bounded sentence/phrase chunks and joining them with a short natural pause.
TTS_CHUNK_CHARS = 150


def _tts_chunks(text: str, limit: int = TTS_CHUNK_CHARS) -> list[str]:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return [text]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।॥])\s+", text) if s.strip()]
    chunks: list[str] = []
    for sentence in sentences or [text]:
        words = sentence.split()
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if current and len(candidate) > limit:
                chunks.append(current)
                current = word
            else:
                current = candidate
        if current:
            chunks.append(current)
    return chunks


def _clear_tts_chunks(tts, text: str, lang: str, limit: int = 65) -> list[str]:
    chunks: list[str] = []
    current = ""
    for word in text.split():
        proposed = f"{current} {word}".strip()
        if current and len(tts.prepare_text(proposed, lang)) > limit:
            chunks.append(current)
            current = word
        else:
            current = proposed
    if current:
        chunks.append(current)
    return chunks


def render_tts(tts, text, lang, version, clear=False):
    from vaaksetu.tts.vocab import unknown_chars

    parts = _clear_tts_chunks(tts, text, lang) if clear and lang == "ta" else _tts_chunks(text)
    version = tts.resolve(lang, version)
    try:
        rendered = []
        for part in parts:
            piece, sr = tts.synthesize(part, lang, version)
            if rendered:
                rendered.append(np.zeros(int((0.2 if clear else 0.12) * sr), dtype=np.float32))
            rendered.append(piece)
        _, tokenizer = tts.get(lang, version)
        prepared = [tts.prepare_text(part, lang) for part in parts]
        skipped = unknown_chars(tokenizer, prepared, load_config("tts")["vocab_skip_chars"])
    except OSError as e:
        raise _unknown_version_error(e, f"tts-{lang}", version)
    except ValueError as e:
        raise gr.Error(str(e))
    if skipped:
        gr.Warning(f"{version} skipped unsupported characters: {' '.join(skipped)}. "
                   "Spell out these characters if the reading is incomplete.")
    return (sr, np.concatenate(rendered)), version


def do_speak(text, lang, version, clear=False):
    if not (text or "").strip():
        raise gr.Error("Enter text.")
    _check_length(text)
    with exclusive():
        return render_tts(tts_engine(), text, lang, version, clear)


def do_gemma_tts(text, lang):
    if not (text or "").strip():
        raise gr.Error("Enter text first.")
    _gemma_ready()
    try:
        out, issues = gemma.suggest_spoken_form(text, lang)
    except (OSError, ValueError, KeyError) as e:
        raise gr.Error(f"Gemma request failed: {e}")
    return out, _gemma_note(issues)


def do_preview_spoken(spoken, lang):
    if not (spoken or "").strip():
        raise gr.Error("Write or generate the spoken form first.")
    _check_length(spoken)
    with exclusive():
        audio, _ = render_tts(tts_engine(), spoken, lang, "base")
    return audio


def do_save_tts(text, lang, spoken, recording, used_version, category):
    spoken = (spoken or "").strip()
    if not (text or "").strip() or not (spoken or recording):
        raise gr.Error("Need the text and either a spoken form or a recording.")
    rec = load_clip(recording) if recording else None
    if rec is not None and float(abs(rec).max()) < SILENCE_PEAK:
        raise gr.Error("The recording is silent - it can't be used as training data.")
    if spoken and not gemma.script_ok(spoken, lang):
        gr.Warning("The spoken form still contains digits, symbols or another script. The voice can only "
                   "learn from words it already knows how to read - spell numbers and symbols out.")
    before = {r["uid"] for r in store.samples("tts", lang=lang, role="correction")}
    with exclusive():
        uid = record_tts_correction(store, tts_engine(), lang=lang, text=text, spoken=spoken or None,
                                    recording=rec, model_version=used_version or "unknown", category=category)
    after = {r["uid"] for r in store.samples("tts", lang=lang, role="correction")}
    notes = []
    if uid in before:
        notes.append("an identical correction was already stored - nothing new added")
    if before - after:
        notes.append(f"replaced {len(before - after)} earlier correction(s) of the same text "
                     "(kept in the database as retired - restorable)")
    return (f"Saved as training sample `{uid}`. It will be used in the next {LANGS[lang]['name']} TTS training run."
            + ("  \n" + "; ".join(notes) + "." if notes else ""))


# ---------------------------------------------------------- training tab
def stats_table():
    if PUBLIC:
        return _public_summary()["stats"]
    return [[r["modality"], r["lang"], r["role"], r["batch"], r["n"], r["errors"]] for r in store.stats()]


def versions_table():
    if PUBLIC:
        return _public_summary()["versions"]
    rows = []
    reg = Registry()
    for key, e in reg.data.items():
        for v, m in e["versions"].items():
            on_disk = "base" if v == "base" else ("yes" if checkpoint_on_disk(key, v) else "unavailable")
            rows.append([key, v, m.get("parent"), "yes" if e["active"] == v else "", on_disk,
                         m.get("n_corrections"), m.get("train_seconds"), "\n".join(m.get("gate", []))])
        if e["active"] == "base" and "base" not in e["versions"]:
            rows.append([key, "base", None, "yes", "base", None, None, ""])
    return rows


def recent_table():
    if PUBLIC:                       # correction texts stay on the local machine
        return []
    return [[r["uid"], r["modality"], r["lang"], r["category"], r["text"] or "",
              r["spoken"] or "", r["status"]] for r in store.recent()]


def do_retire(uid, restore):
    uid = (uid or "").strip()
    known = {r["uid"] for r in store.recent(500)}
    if uid not in known:
        raise gr.Error("Paste the uid of one of the corrections in the table above.")
    (store.restore if restore else store.retire)(uid)
    return f"`{uid}` {'restored: it will be used in the next training run' if restore else 'retired: excluded from training (kept in the database)'}.", recent_table(), stats_table()


def do_train(what, force):
    """Generator: streams the log while training runs in a worker thread."""
    if _training.is_set() or not _lock.acquire(blocking=False):
        raise gr.Error("A model operation is already running.")
    _training.set()
    logs: list[str] = []
    result: dict = {}

    def work():
        try:
            if what == "stt":
                _engines.clear(); free_gpu()                 # training needs the GPU memory
                cycle_stt(store, force=force, log=logs.append)
            elif what == "stt-ta":                           # the Tamil route; the gate cannot be forced
                _engines.clear(); free_gpu()
                from vaaksetu.stt.tamil_route import cycle_stt_ta
                cycle_stt_ta(store, log=logs.append)
            else:
                lang = what.split("-")[1]
                tts = tts_engine(); tts.drop(lang)
                stt = stt_engine()
                cycle_tts(store, tts, stt, lang, force=force, log=logs.append)
                tts.drop(lang)
        except Exception as e:                               # shown in the log, not lost in the console
            import traceback
            traceback.print_exc()
            result["error"] = f"{type(e).__name__}: {e}"
            logs.append(f"FAILED - {result['error']}")
        finally:
            _engines.clear(); free_gpu()                     # reload fresh with the new registry state

    t = threading.Thread(target=work, daemon=True)
    try:
        t.start()
        logs.append(f"[{time.strftime('%H:%M:%S')}] started training {what} ...")
        while t.is_alive():
            yield "\n".join(logs), gr.skip(), gr.skip()
            time.sleep(1.5)
    finally:
        t.join()
        _training.clear()
        _lock.release()
    if "error" in result:
        gr.Warning(result["error"])
    yield "\n".join(logs), stats_table(), versions_table()


def do_rollback(key, version):
    version = (version or "").strip()
    if not version:
        raise gr.Error("Choose a version to activate.")
    if version != "base" and version not in available_versions(key):
        raise gr.Error(f"'{version}' is not on disk for {key}. Choose one of: "
                       f"{', '.join(['base'] + available_versions(key))}")
    with exclusive():
        Registry().rollback(key, version)
        _engines.pop("tts", None)                            # STT re-resolves 'active' on every call
    return f"{key} active -> {version}", versions_table()


# ----------------------------------------------------------- compare tab
def do_compare_stt(audio, lang, va, vb):
    wav = load_clip(audio)
    with exclusive():
        eng = stt_engine()
        out = []
        for v in (va, vb):
            try:
                eng.use(v)
            except OSError as e:
                raise _unknown_version_error(e, "stt", v)
            out.append(transcribe_long(eng, wav, lang))
    return out[0], out[1]


def do_compare_tts(text, lang, va, vb):
    if not (text or "").strip():
        raise gr.Error("Enter text.")
    _check_length(text)
    with exclusive():
        tts = tts_engine()
        a, _ = render_tts(tts, text, lang, va)
        b, _ = render_tts(tts, text, lang, vb)
    return a, b


# ------------------------------------------------------------------- about
ABOUT_DOCUMENTS = ("docs/RESULTS.md", "docs/TECHNICAL.md", "docs/DEMO.md", "docs/ROADMAP.md")


def status_md() -> str:
    if PUBLIC:
        return "Running on Hugging Face ZeroGPU."
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU - slow)"
    ff = "yes" if _ffmpeg_exe() else "**no** - browser recordings can't be decoded (`pip install imageio-ffmpeg`)"
    gm = f"yes ({gemma.MODEL})" if gemma.available() else "**no** - start Ollama to enable suggestions"
    return f"GPU: {gpu} · audio decoder (ffmpeg): {ff} · Gemma assistant: {gm}"


def about_md() -> str:
    reg = Registry()
    rows = []
    models = [("stt", "Speech → Text", load_config("stt")["base_model"])]
    if "stt-ta" in reg.data:
        entry = reg.data["stt-ta"]
        base = entry["versions"].get(entry["active"], {}).get("base_model", "not routed")
        models.append(("stt-ta", "Speech → Text · Tamil route", base))
    models += [
        (f"tts-{lang}", f"Text → Speech · {info['name']}", info["mms"])
        for lang, info in LANGS.items()
    ]
    for key, label, base in models:
        entry = reg.data.get(key, {})
        registered = entry.get("versions", {})
        active = entry.get("active", "base")
        available = sum(checkpoint_on_disk(key, version) for version in registered if version != "base")
        promoted = registered.get(active, {}).get("promoted")
        status = "Base selected" if active == "base" else "Available"
        if active != "base" and not checkpoint_on_disk(key, active):
            status = "Checkpoint unavailable"
        if promoted is False:
            status += " · evaluation did not promote this version"
        rows.append(f"| {label} | `{base}` | **{active}** | {available} | {status} |")
    n_corr = sum(row[4] for row in stats_table() if row[2] == "correction")
    return f"""
## What is VaakSetu?
VaakSetu transcribes speech and reads text in Tamil, Hindi and English. Review and save corrections
to include them in the next training run. Gemma suggestions are optional and editable.

## Models right now
| Model | Base checkpoint | Active version | Trained checkpoints available | Status |
|---|---|---|---:|---|
{chr(10).join(rows)}

**{n_corr} active corrections** in the training store.

{status_md()}

## Published evaluations
The results document identifies the tested checkpoints and datasets. The verified Tamil fleet demo
uses an Indic Tiny acoustic checkpoint for TTS. The speech tabs use MMS-VITS for live TTS.
Tamil live TTS also loads the trained `pronunciation-v002` checkpoint for dates, numbers,
codes and mixed English terms.
"""


# ------------------------------------------------------------------- UI
def build(gpu=lambda fn: fn) -> gr.Blocks:
    """`gpu` wraps every handler that runs a model (the hosted demo passes spaces.GPU)."""
    local = not PUBLIC
    with gr.Blocks(title="VaakSetu", css=(ROOT / "app" / "style.css").read_text(encoding="utf-8"),
                   delete_cache=(3600, 3600) if PUBLIC else None) as ui:
        gr.HTML("""
        <section class="vs-hero" aria-label="VaakSetu introduction">
          <div class="vs-hero-copy">
            <div class="vs-eyebrow"><span class="vs-live-dot"></span> THE SPEECH STUDIO</div>
            <h1>Vaak<span>Setu</span><span class="vs-title-mark">.</span></h1>
            <p>Give every word its voice. Transcribe, speak, correct, and train across Tamil, Hindi, and English.</p>
            <div class="vs-hero-pills"><span>தமிழ் Tamil</span><span>हिन्दी Hindi</span><span>English</span></div>
          </div>
          <div class="vs-sculpture" aria-hidden="true">
            <div class="vs-orbit vs-orbit-one"></div><div class="vs-orbit vs-orbit-two"></div>
            <div class="vs-core"><div class="vs-wave">
              <i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i>
            </div></div>
            <span class="vs-spark vs-spark-a"></span><span class="vs-spark vs-spark-b"></span>
          </div>
        </section>
        """)
        with gr.Tab("About") as about_tab:
            about = gr.Markdown(about_md())
            gr.Button("Refresh", size="sm").click(about_md, outputs=about)
            documents = [str(ROOT / name) for name in ABOUT_DOCUMENTS if (ROOT / name).is_file()]
            if documents:
                gr.File(value=documents, file_count="multiple", label="Documentation downloads", interactive=False)
            about_tab.select(about_md, outputs=about)
        with gr.Tab("Speech → Text"):
            with gr.Row():
                s_lang = gr.Dropdown(LANG_CHOICES, value=DEFAULT_LANGUAGE, label="Language")
                s_ver = version_selection("stt", label="Model version")
            # type="filepath": the browser's recording (WebM/Opus) is decoded by us, not by Gradio, which
            # needs a system ffmpeg+ffprobe for anything but WAV and failed without them
            s_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Speech")
            sample = ROOT / "samples" / "tamil-fleet-alert.wav"
            if PUBLIC and sample.is_file():
                gr.Examples([[str(sample)]], inputs=s_audio, label="Synthetic Tamil fleet alert")
            s_btn = gr.Button("Transcribe", variant="primary")
            s_out = gr.Textbox(label="Model output", interactive=False)
            s_used = gr.Textbox(label="Version used", interactive=False)
            s_fix = gr.Textbox(label="Correct transcript (edit this)", lines=2)
            with gr.Row():
                s_hint = gr.Textbox(label="Hint for Gemma (optional, e.g. 'the name is Sundaramoorthy')")
                s_gem = gr.Button("Suggest with Gemma", interactive=local)
            s_gem_msg = gr.Markdown()
            s_cat = gr.Dropdown(CATEGORIES, value="other", label="Category")
            if PUBLIC:
                gr.Markdown(PUBLIC_NOTE)
            s_save = gr.Button("Save correction → training data", variant="primary", interactive=local)
            s_msg = gr.Markdown()
            s_btn.click(gpu(do_transcribe), [s_audio, s_lang, s_ver], [s_out, s_fix, s_used])
            s_gem.click(do_gemma_stt, [s_out, s_lang, s_hint], [s_fix, s_gem_msg])
            stt_saved = s_save.click(do_save_stt, [s_audio, s_lang, s_out, s_fix, s_used, s_cat], s_msg)

        with gr.Tab("Text → Speech"):
            with gr.Row():
                t_lang = gr.Dropdown(LANG_CHOICES, value=DEFAULT_LANGUAGE, label="Language")
                t_ver = version_selection(f"tts-{DEFAULT_LANGUAGE}", label="Model version")
            t_demo = gr.Radio(DEMO_CHOICES, value="hotel", label="Test paragraph")
            t_section = gr.Dropdown(choices=[("Full paragraph", "all")] +
                                    [(f"Sentence {i}", str(i)) for i in range(1, len(HOTEL_TAMIL_SEGMENTS) + 1)],
                                    value="all", label="Listen to a hotel sentence")
            t_text = gr.Textbox(label="Text", lines=5, value=TTS_SAMPLES[DEFAULT_LANGUAGE])

            def pick_paragraph(name):
                _, lang, text = DEMO_PARAGRAPHS[name]
                return (lang, version_selection(f"tts-{lang}"), text,
                        gr.update(value="all", visible=name == "hotel"))

            t_demo.input(pick_paragraph, t_demo, [t_lang, t_ver, t_text, t_section])
            t_section.change(lambda section: HOTEL_TAMIL_TEXT if section == "all" else
                             HOTEL_TAMIL_SEGMENTS[int(section) - 1], t_section, t_text)
            t_btn = gr.Button("Speak", variant="primary")
            t_clear = gr.Checkbox(label="Short phrase reading for difficult numbers and email",
                                  value=False)
            t_audio = gr.Audio(label="Model speech", interactive=False)
            t_used = gr.Textbox(label="Version used", interactive=False)
            gr.Markdown("**Wrong pronunciation?** Write how it should be read (spoken form) "
                        "or record the correct reading.")
            with gr.Row():
                t_spoken = gr.Textbox(label="Spoken form", lines=2)
                t_gem = gr.Button("Suggest with Gemma", interactive=local)
            t_gem_msg = gr.Markdown()
            t_prev = gr.Button("Preview target (base voice reading the spoken form)")
            t_prev_audio = gr.Audio(label="Target pronunciation", interactive=False)
            t_rec = gr.Audio(sources=["microphone", "upload"], type="filepath",
                             label="…or your own recording (optional)")
            t_cat = gr.Dropdown(CATEGORIES, value="other", label="Category")
            if PUBLIC:
                gr.Markdown(PUBLIC_NOTE)
            t_save = gr.Button("Save correction → training data", variant="primary", interactive=local)
            t_msg = gr.Markdown()
            t_lang.input(lambda lang, text: (version_selection(f"tts-{lang}"), localized_sample(lang, text),
                                             gr.update(value=DEFAULT_PARAGRAPH.get(lang)),
                                             gr.update(value="all", visible=lang == "ta")),
                         [t_lang, t_text], [t_ver, t_text, t_demo, t_section])
            t_btn.click(gpu(do_speak), [t_text, t_lang, t_ver, t_clear], [t_audio, t_used])
            t_gem.click(do_gemma_tts, [t_text, t_lang], [t_spoken, t_gem_msg])
            t_prev.click(gpu(do_preview_spoken), [t_spoken, t_lang], t_prev_audio)
            tts_saved = t_save.click(do_save_tts, [t_text, t_lang, t_spoken, t_rec, t_used, t_cat], t_msg)

        with gr.Tab("Train & Versions") as train_tab:
            gr.Markdown("Training uses active corrections for the selected model plus replay data. "
                        "The promotion gate evaluates regressions against configured tolerances. "
                        "Speech inference pauses during training.")
            if PUBLIC:
                gr.Markdown(PUBLIC_NOTE)
            d_stats = gr.Dataframe(stats_table(), headers=["modality", "lang", "role", "batch", "n", "errors"],
                                   label="Active training data", interactive=False)
            gr.Markdown("**Your recent corrections** - made a mistake? Retire it (excluded from training, "
                        "kept in the database) and restore it any time.")
            d_recent = gr.Dataframe(recent_table(), label="Recent corrections", wrap=True, interactive=False,
                                   column_widths=["18%", "9%", "7%", "10%", "24%", "23%", "9%"], max_height=420,
                                    headers=["uid", "modality", "lang", "category", "text", "spoken", "status"])
            with gr.Row():
                rc_uid = gr.Textbox(label="uid (copy from the table)")
                rc_retire = gr.Button("Retire", interactive=local)
                rc_restore = gr.Button("Restore", interactive=local)
            rc_msg = gr.Markdown()
            rc_retire.click(lambda u: do_retire(u, False), rc_uid, [rc_msg, d_recent, d_stats])
            rc_restore.click(lambda u: do_retire(u, True), rc_uid, [rc_msg, d_recent, d_stats])
            d_vers = gr.Dataframe(versions_table(), label="Model versions", wrap=True, interactive=False,
                                  column_widths=["7%", "8%", "8%", "7%", "11%", "11%", "8%", "40%"], max_height=480,
                                  headers=["model", "version", "parent", "active", "on disk", "corrections",
                                           "train s", "gate"])
            with gr.Row():
                tr_what = gr.Dropdown(["stt", "stt-ta"] + [f"tts-{l}" for l in LANGS], value="stt", label="Train")
                tr_force = gr.Checkbox(label="Promote even if the gate fails")
                tr_btn = gr.Button("Train next version", variant="primary", interactive=local)
            tr_log = gr.Textbox(label="Training log", lines=12)
            trained = tr_btn.click(do_train, [tr_what, tr_force], [tr_log, d_stats, d_vers])
            trained.success(recent_table, outputs=d_recent)
            with gr.Row():
                rb_key = gr.Dropdown(["stt", "stt-ta"] + [f"tts-{l}" for l in LANGS], value="stt", label="Model")
                rb_ver = rollback_selection("stt", label="Version to activate")
                rb_btn = gr.Button("Set active / rollback", interactive=local)
            rb_msg = gr.Markdown()
            rb_key.input(rollback_selection, rb_key, rb_ver)
            rolled_back = rb_btn.click(do_rollback, [rb_key, rb_ver], [rb_msg, d_vers])

        with gr.Tab("Compare"):
            with gr.Row():
                c_lang = gr.Dropdown(LANG_CHOICES, value=DEFAULT_LANGUAGE, label="Language for STT and TTS")
            gr.Markdown("### STT")
            with gr.Row():
                c_va = version_selection("stt", "base", label="Version A")
                c_vb = version_selection("stt", label="Version B")
            c_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Speech")
            c_sbtn = gr.Button("Transcribe with A and B")
            with gr.Row():
                c_sa = gr.Textbox(label="A", interactive=False)
                c_sb = gr.Textbox(label="B", interactive=False)
            c_sbtn.click(gpu(do_compare_stt), [c_audio, c_lang, c_va, c_vb], [c_sa, c_sb])
            gr.Markdown("### TTS  (versions of the TTS model for the chosen language)")
            with gr.Row():
                c_tva = version_selection(f"tts-{DEFAULT_LANGUAGE}", "base", label="Version A")
                c_tvb = version_selection(f"tts-{DEFAULT_LANGUAGE}", label="Version B")
            c_demo = gr.Radio(DEMO_CHOICES, value="hotel", label="Test paragraph")
            c_text = gr.Textbox(label="Text", lines=5, value=TTS_SAMPLES[DEFAULT_LANGUAGE])

            def pick_compare_paragraph(name):
                _, lang, text = DEMO_PARAGRAPHS[name]
                return (lang, version_selection(f"tts-{lang}", "base"), version_selection(f"tts-{lang}"), text)

            c_demo.input(pick_compare_paragraph, c_demo, [c_lang, c_tva, c_tvb, c_text])
            c_lang.input(lambda lang, text: (version_selection(f"tts-{lang}", "base"),
                                              version_selection(f"tts-{lang}"), localized_sample(lang, text),
                                              gr.update(value=DEFAULT_PARAGRAPH.get(lang))),
                         [c_lang, c_text], [c_tva, c_tvb, c_text, c_demo])
            c_tbtn = gr.Button("Speak with A and B")
            with gr.Row():
                c_ta = gr.Audio(label="A", interactive=False)
                c_tb = gr.Audio(label="B", interactive=False)
            c_tbtn.click(gpu(do_compare_tts), [c_text, c_lang, c_tva, c_tvb], [c_ta, c_tb])

        def refresh_versions(stt, tts_lang, tts, stt_a, stt_b, compare_lang, tts_a, tts_b, rollback_key, rollback):
            return (version_selection("stt", stt), version_selection(f"tts-{tts_lang}", tts),
                    version_selection("stt", stt_a), version_selection("stt", stt_b),
                    version_selection(f"tts-{compare_lang}", tts_a), version_selection(f"tts-{compare_lang}", tts_b),
                    rollback_selection(rollback_key, rollback))

        def refresh_training_data():
            return stats_table(), recent_table()

        def refresh_training_tab():
            return *refresh_training_data(), versions_table()

        version_inputs = [s_ver, t_lang, t_ver, c_va, c_vb, c_lang, c_tva, c_tvb, rb_key, rb_ver]
        version_outputs = [s_ver, t_ver, c_va, c_vb, c_tva, c_tvb, rb_ver]
        # the design is dark only: without this a light system theme gives pale text on white
        ui.load(None, js="() => document.body.classList.add('dark')")
        ui.load(about_md, outputs=about)
        ui.load(refresh_versions, version_inputs, version_outputs)
        trained.success(refresh_versions, version_inputs, version_outputs)
        rolled_back.success(refresh_versions, version_inputs, version_outputs)
        train_tab.select(refresh_training_tab, outputs=[d_stats, d_recent, d_vers])
        for saved in (stt_saved, tts_saved):
            saved.success(refresh_training_data, outputs=[d_stats, d_recent])
    return ui


def warmup() -> None:
    """Load every model once at start-up so the first click in a demo is as fast as the rest."""
    t0 = time.time()
    try:
        with _lock:
            eng = stt_engine()
            eng.use("active")
            eng.transcribe([np.zeros(16000, dtype=np.float32)], "en")
            print(f"[warmup] STT ready ({time.time() - t0:.0f}s)", flush=True)
            tts = tts_engine()
            for lang in LANGS:
                tts.synthesize("a", lang, "active")
            print(f"[warmup] TTS ready ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:                               # warm-up must never stop the app
        print(f"[warmup] STT/TTS skipped: {e}", flush=True)
    print(f"[warmup] Gemma {'ready' if gemma.warmup() else 'unavailable (Ollama not running?)'} "
          f"({time.time() - t0:.0f}s)", flush=True)
    print(f"[warmup] audio decoder: {_ffmpeg_exe() or 'WAV/FLAC/OGG only (no ffmpeg)'}", flush=True)


if __name__ == "__main__":
    threading.Thread(target=warmup, daemon=True).start()
    # no fixed port: Gradio uses GRADIO_SERVER_PORT if set, otherwise the first free port from 7860 up;
    # show_error: surface real exceptions in the UI instead of a bare "Error"
    build().queue().launch(server_name="127.0.0.1", show_error=True)
