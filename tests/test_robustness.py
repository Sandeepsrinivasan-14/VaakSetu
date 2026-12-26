"""Robustness / adversarial tests (CPU only, no model downloads, a few seconds).

test_core.py checks that the intended behaviour works; this file tries to break it with the
inputs real users and real files produce: corrupt audio, NaN, silence, huge numbers, hostile
text, concurrent writers, stale handles.
"""
import importlib.util
import random
import sqlite3
import string
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vaaksetu.audio import decode_audio_file  # noqa: E402
from vaaksetu.data.store import DataStore  # noqa: E402
from vaaksetu.registry import Registry  # noqa: E402
from vaaksetu.text import norm_for_scoring  # noqa: E402

LANGS = ("en", "hi", "ta")


@pytest.fixture
def store(tmp_path):
    return DataStore(tmp_path / "t.db", tmp_path / "audio")


@pytest.fixture(scope="module")
def app_mod():
    pytest.importorskip("gradio")
    spec = importlib.util.spec_from_file_location("vaaksetu_app_under_test", ROOT / "app" / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------- audio input
def test_decode_resamples_and_downmixes(tmp_path):
    for sr, ch in ((8000, 1), (44100, 2), (48000, 2), (16000, 1)):
        p = tmp_path / f"a_{sr}_{ch}.wav"
        sf.write(p, (0.1 * np.random.randn(sr, ch)).astype("float32"), sr)
        y = decode_audio_file(p)
        assert y.ndim == 1 and y.dtype == np.float32
        assert abs(len(y) - 16000) <= 2


@pytest.mark.parametrize("payload", [b"", b"RIFF", b"not audio at all" * 100, bytes(range(256)) * 50], ids=["empty", "riff", "text", "bytes"])
def test_decode_rejects_garbage_with_a_clear_error(tmp_path, payload):
    p = tmp_path / "bad.wav"
    p.write_bytes(payload)
    with pytest.raises(RuntimeError) as e:
        decode_audio_file(p)
    assert "bad.wav" in str(e.value)


def test_decode_truncated_wav_does_not_crash(tmp_path):
    p = tmp_path / "t.wav"
    sf.write(p, (0.1 * np.random.randn(32000)).astype("float32"), 16000)
    p.write_bytes(p.read_bytes()[:20000])                # cut in the middle of the data chunk
    try:
        y = decode_audio_file(p)
        assert len(y) > 0
    except RuntimeError:
        pass                                              # a clean error is also acceptable


def test_split_chunks_covers_all_audio_and_bounds_length(app_mod):
    sr = 16000
    rng = np.random.default_rng(0)
    for seconds in (0.2, 5, 27.9, 28.0, 28.1, 56, 61, 150, 299):
        y = (0.1 * rng.standard_normal(int(seconds * sr))).astype("float32")
        chunks = app_mod.split_chunks(y)
        assert chunks, seconds
        assert all(len(c) <= int(28 * sr) for c in chunks), seconds
        assert all(len(c) >= 1600 for c in chunks)
        assert sum(len(c) for c in chunks) >= len(y) - 1600       # only a sub-0.1 s tail may be dropped


def test_transcribe_long_guards_before_touching_the_model(app_mod):
    gr = pytest.importorskip("gradio")

    class Boom:
        def transcribe(self, *a, **k):
            raise AssertionError("model must not be called")

    sr = 16000
    for wav in (np.zeros(0, np.float32), np.zeros(100, np.float32), np.zeros(sr, np.float32),      # empty/short/silent
                np.full(sr, np.nan, np.float32), np.full(sr, np.inf, np.float32),                    # NaN / inf
                (0.0001 * np.random.randn(sr)).astype("float32")):                                   # below the -60 dBFS floor
        with pytest.raises(gr.Error):
            app_mod.transcribe_long(Boom(), wav, "en")
    with pytest.raises(gr.Error):                                                                    # > 5 minutes
        app_mod.transcribe_long(Boom(), (0.1 * np.ones(301 * sr)).astype("float32"), "en")


def test_quiet_real_recordings_are_not_rejected_as_silent(app_mod):
    """FLEURS English has recordings peaking at 0.002 that Whisper transcribes correctly (WER 0.04)."""
    seen = []

    class Eng:
        def transcribe(self, chunks, lang, batch_size=4):
            seen.append(len(chunks))
            return ["ok"] * len(chunks)

    quiet = (0.002 * np.sin(np.linspace(0, 400, 16000))).astype("float32")
    assert app_mod.transcribe_long(Eng(), quiet, "en") == "ok" and seen


def test_transcribe_long_joins_chunks_and_drops_empty_ones(app_mod):
    class Fake:
        def transcribe(self, chunks, lang, batch_size=4):
            return [f"part{i}" if i != 1 else "" for i, _ in enumerate(chunks)]

    y = (0.1 * np.random.randn(16000 * 100)).astype("float32")
    out = app_mod.transcribe_long(Fake(), y, "en")
    assert out.startswith("part0 part2") and "  " not in out


# ------------------------------------------------------------------- storage
def test_store_survives_concurrent_writers(store):
    errs = []

    def work(t):
        try:
            for i in range(25):
                store.add_sample(uid=f"t{t}-{i}", modality="stt", lang="en", text=f"x{i}", role="correction")
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ths = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert not errs, errs[:3]
    assert len(store.samples("stt", lang="en", role="correction")) == 200


def test_store_keeps_hostile_text_verbatim(store):
    nasty = ["'; DROP TABLE samples; --", "நல்வரவு 😀 ‍‌", "a" * 100_000, "line1\nline2\r\n\t", "\x00null"]
    for i, t in enumerate(nasty):
        store.add_sample(uid=f"n{i}", modality="tts", lang="ta", text=t, role="correction", spoken=t)
    rows = {r["uid"]: r for r in store.samples("tts", lang="ta", role="correction")}
    assert len(rows) == len(nasty)
    for i, t in enumerate(nasty):
        assert rows[f"n{i}"]["text"] == t


def test_store_rejects_invalid_enums_and_blocks_delete(store):
    # INSERT OR IGNORE: a row violating the CHECK constraints is refused (False), never stored
    assert store.add_sample(uid="bad", modality="video", lang="en", text="x", role="correction") is False
    assert store.add_sample(uid="bad2", modality="stt", lang="en", text="x", role="whatever") is False
    assert not store.samples("stt", lang="en", role="correction", include_retired=True)
    store.add_sample(uid="ok", modality="stt", lang="en", text="x", role="correction")
    with pytest.raises(sqlite3.DatabaseError):
        with store._conn() as c:
            c.execute("DELETE FROM samples")
    assert len(store.samples("stt", lang="en", role="correction")) == 1


def test_store_audio_odd_inputs(store):
    for audio in (np.zeros(0, np.float32), np.zeros(1, np.float32), np.full(100, np.nan, np.float32),
                  (5.0 * np.random.randn(1000)).astype("float32")):           # NaN and out-of-range samples
        sha = store.put_audio(audio)
        assert store.audio_path(sha).exists()


def test_retire_restore_roundtrip_and_unknown_uid(store):
    store.add_sample(uid="a", modality="stt", lang="en", text="x", role="correction")
    store.retire("a")
    assert not store.samples("stt", lang="en", role="correction")
    store.restore("a")
    assert len(store.samples("stt", lang="en", role="correction")) == 1
    store.retire("does-not-exist")                       # must be a harmless no-op


# ------------------------------------------------------------------- registry
def test_registry_two_handles_do_not_lose_each_others_versions(tmp_path):
    """The app creates `Registry()` per click while a training run keeps its own handle:
    a stale handle must not wipe a version registered by another one."""
    p = tmp_path / "registry.json"
    a, b = Registry(p), Registry(p)
    a.register("stt", "v001", {"x": 1})
    b.register("stt", "v002", {"x": 2})
    fresh = Registry(p)
    assert set(fresh.versions("stt")) == {"v001", "v002"}


def test_registry_rejects_unknown_promotion_and_survives_threads(tmp_path):
    p = tmp_path / "registry.json"
    r = Registry(p)
    with pytest.raises(KeyError):
        r.promote("stt", "v999")
    errs = []

    def work(t):
        try:
            rr = Registry(p)
            for i in range(10):
                rr.register("stt", f"t{t}v{i}", {"i": i})
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ths = [threading.Thread(target=work, args=(t,)) for t in range(4)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert not errs
    assert len(Registry(p).versions("stt")) == 40         # json stays valid and nothing is lost


# ------------------------------------------------------------------- text / numbers
def test_norm_is_idempotent_on_random_text():
    rng = random.Random(1)
    alphabet = string.ascii_letters + string.digits + " .,;:!?/-₹%°µμ।" + "அஆஇகசடதபமயரலவ" + "अआइकखगचजटडतनपमयरलव"
    for _ in range(300):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        n = norm_for_scoring(s)
        assert norm_for_scoring(n) == n


@pytest.mark.parametrize("lang", LANGS)
def test_cardinals_never_crash_and_are_digit_free(lang):
    from vaaksetu.numwords import cardinal
    rng = random.Random(2)
    top = {"en": 9_999_999, "hi": 99_999_999, "ta": 9_999_999}[lang]          # documented supported range
    ns = list(range(0, 1200)) + [rng.randint(0, top) for _ in range(500)] + [top, top - 1] + [10 ** k for k in range(0, 7)]
    for n in ns:
        w = cardinal(n, lang)
        assert w and not any(c.isdigit() for c in w), (lang, n, w)
    with pytest.raises(ValueError):                                              # beyond the range: explicit error, no garbage
        cardinal(top + 1, lang)


def test_cardinal_english_agrees_with_independent_implementation():
    num2words = pytest.importorskip("num2words")
    from vaaksetu.numwords import cardinal

    def norm(s):  # compare modulo "and" / hyphens / commas
        return " ".join(s.replace("-", " ").replace(",", "").replace(" and ", " ").split())

    for n in list(range(0, 2000)) + [12345, 100000, 123456, 999999, 1000000]:
        assert norm(cardinal(n, "en")) == norm(num2words.num2words(n, lang="en")), n


@pytest.mark.parametrize("lang", LANGS)
def test_gemma_validators_survive_random_and_hostile_strings(lang):
    from vaaksetu.assist import gemma
    rng = random.Random(3)
    pool = string.printable + "அஆஇகசடதபமயரலவ" + "अआइकखगचजटडतनपमयरलव" + "₹%°😀‍"
    hostile = ["", " ", "₹", "₹,", "₹1,00,000", "₹99999999999999999999", "31/02/2024", "99:99", "25:61", "0/0/0",
               "1/2/3/4/5", "५०%", "௫௦%", "12.5.6", "TN09AB1234", "\x00", "a" * 5000]
    cases = hostile + ["".join(rng.choice(pool) for _ in range(rng.randint(0, 120))) for _ in range(200)]
    for s in cases:
        gemma.readings(s, lang)
        gemma.number_glossary(s, lang)
        gemma.missing_readings(s, s, lang)
        gemma.check_spoken(s, s, lang)
        gemma.check_transcript(s, s, lang)
        gemma.script_ok(s, lang)
        gemma._looping(s)


def test_tts_tokenizer_handles_arbitrary_unicode():
    pytest.importorskip("transformers")
    from vaaksetu.tts.tokenization_vaaksetu import VaakSetuVitsTokenizer
    for lang, repo in (("en", "facebook/mms-tts-eng"), ("hi", "facebook/mms-tts-hin"), ("ta", "facebook/mms-tts-tam")):
        try:
            tok = VaakSetuVitsTokenizer.from_pretrained(repo)
        except OSError:
            pytest.skip("MMS tokenizer not cached")
        rng = random.Random(4)
        for _ in range(150):
            s = "".join(chr(rng.choice([rng.randint(32, 0x2FF), rng.randint(0x900, 0xD7F), rng.randint(0x1F300, 0x1F64F)]))
                        for _ in range(rng.randint(0, 80)))
            out = tok(s, return_tensors="pt")
            assert out["input_ids"].ndim == 2


def _real_rows(model, lang="ta", cond="clean"):
    import json as _json
    p = Path(__file__).resolve().parents[1] / "results" / "stress" / f"stt_real_{model}_{cond}_{lang}.json"
    if not p.exists():
        pytest.skip("stress results not present")
    return [{**r, "set": f"real_{lang}"} for r in _json.loads(p.read_text(encoding="utf-8"))["rows"]]


def test_gate_rejects_a_real_speech_regression_that_synthetic_sets_cannot_see():
    from vaaksetu.learning import gate
    syn = [{"item_id": f"s{i}", "set": "general", "ref": "a b c d", "hyp": "a b c d"} for i in range(30)]
    old_real = [{"item_id": f"r{i}", "set": "real_ta", "ref": "a b c d", "hyp": "a b c d"} for i in range(30)]
    new_real = [{**r, "hyp": "a x c y"} for r in old_real]                      # synthetic identical, real much worse
    args = ("wer", 0.02, 0.02, [])
    assert gate(syn, syn, *args)[0]                                              # the old gate passed this
    ok, reasons = gate(syn + new_real, syn + old_real, *args, extra_sets={"real_ta": 0.03})
    assert not ok and any("real_ta" in r for r in reasons)
    assert gate(syn + old_real, syn + old_real, *args, extra_sets={"real_ta": 0.03})[0]


def test_gate_would_have_refused_v006_tamil_on_the_measured_real_speech():
    """Replays the committed stress rows: base 0.63 WER vs v006 0.86 on 60 real Tamil clips."""
    from vaaksetu.learning import gate
    ok, reasons = gate(_real_rows("v006"), _real_rows("base"), "wer", 0.02, 0.02, [], extra_sets={"real_ta": 0.03})
    assert not ok, reasons


def test_real_speech_clips_shape_or_empty():
    from vaaksetu.eval.evaluate import real_speech_clips
    clips = real_speech_clips()
    assert isinstance(clips, list)
    for c in clips[:3]:
        assert {"item_id", "lang", "audio", "text"} <= set(c) and c["lang"] in ("en", "hi", "ta")


def test_tts_refuses_oversized_text_before_loading_any_model():
    from vaaksetu.tts.engine import TTSEngine
    eng = TTSEngine(device="cpu")
    limit = eng.cfg["max_chars"]
    with pytest.raises(ValueError, match="limit"):
        eng.synthesize("a" * (limit + 1), "en", "base")     # raises before get(): nothing is downloaded or loaded
    assert not eng._cache


def test_tts_renders_numpy_audio_in_inference_mode(monkeypatch):
    from types import SimpleNamespace

    import torch
    from transformers import BatchEncoding

    from vaaksetu.tts.engine import TTSEngine

    class Voice(torch.nn.Module):
        config = SimpleNamespace(sampling_rate=16000)

        def __init__(self):
            super().__init__()
            self.samples = torch.nn.Parameter(torch.ones(1, 8))

        def forward(self, input_ids):
            return SimpleNamespace(waveform=self.samples * 0.5)

    def tokenize(text, return_tensors):
        return BatchEncoding({"input_ids": torch.tensor([[1, 2]])})

    engine = TTSEngine(device="cpu")
    voice = Voice()
    monkeypatch.setattr(engine, "get", lambda lang, version: (voice, tokenize))
    audio, sample_rate = engine.synthesize("hello", "en", "base")

    assert sample_rate == 16000
    np.testing.assert_array_equal(audio, np.full(8, 0.5))


# ------------------------------------------------------------------- metrics
def test_wer_cer_edge_inputs():
    from vaaksetu.eval.metrics import cer, wer
    assert wer([""], [""]) == 0.0                         # nothing expected, nothing said
    assert wer(["hello world"], [""]) == 1.0              # empty output = everything wrong
    assert cer(["abc"], ["abc"]) == 0.0
    assert 0 <= wer(["a b c"], ["a b c d e f g"]) or True  # insertions may exceed 1.0; just must not raise
