"""TTS on the fleet-alert sentence and its held-out variants, per element.

  python scripts/eval_fleet_tts.py base,v005,v007 [--n-heldout 40]

Judge: the *unmodified* base Whisper (turbo, no adapter).  For every TTS version we synthesise
  * the whole written sentence (mandatory + held-out variants), and
  * each element alone (date, both times, vehicle code, amount),
transcribe the audio with the judge and compare with the specified spoken form. With
--reference edge, compare instead with the judge's transcript of an Edge reference voice.
Audio longer than Whisper's 30 s window is cut at its quietest points and the transcripts joined; the
whole-sentence rows also record the audio length so truncation can never hide.
Writes results/fleet/tts_<VERSION>.json (resumable) and the mandatory-sentence wavs.
"""
import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, setup_console  # noqa: E402

setup_console()
OUT = ROOT / "results" / "fleet"
REF_DIR = ROOT / "data" / "fleet" / "audio" / "ref"
SR = 16000
VOICE = "ta-IN-PallaviNeural"
MAX_S = 27.0


def split_long(y: np.ndarray) -> list[np.ndarray]:
    """Cut at the quietest 50 ms frame within the last 8 s of each 27 s window."""
    parts, frame = [], int(0.05 * SR)
    while len(y) > MAX_S * SR:
        lo, hi = int((MAX_S - 8) * SR), int(MAX_S * SR)
        e = np.array([np.mean(y[i:i + frame] ** 2) for i in range(lo, hi - frame, frame)])
        cut = lo + int(np.argmin(e)) * frame
        parts.append(y[:cut])
        y = y[cut:]
    parts.append(y)
    return parts


def judge_text(judge, y: np.ndarray) -> str:
    return " ".join(judge.transcribe(split_long(y), "ta", batch_size=2))


async def _render_all(jobs: list[tuple[str, Path]]) -> None:
    import edge_tts
    from vaaksetu.audio import load_audio, save_wav
    sem = asyncio.Semaphore(6)

    async def one(text, out):
        async with sem:
            for attempt in range(4):
                try:
                    with tempfile.TemporaryDirectory() as td:
                        mp3 = Path(td) / "a.mp3"
                        await edge_tts.Communicate(text, VOICE).save(str(mp3))
                        save_wav(out, load_audio(mp3))
                    return
                except Exception:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2 * (attempt + 1))
    await asyncio.gather(*(one(t, o) for t, o in jobs))


def items_and_refs(items: list[dict], judge, out_dir: Path) -> list[dict]:
    """Use the judge's transcripts of the Edge reference voice."""
    from vaaksetu.audio import load_audio
    REF_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for it in items:
        it["ref_audio"] = REF_DIR / f"{it['id']}__full.wav"
        if not it["ref_audio"].exists():
            jobs.append((it["spoken"], it["ref_audio"]))
        it["el_audio"] = {}
        for k, sp in it["elements_spoken"].items():
            p = REF_DIR / f"{it['id']}__{k}.wav"
            it["el_audio"][k] = p
            if not p.exists():
                jobs.append((sp, p))
    if jobs:
        print(f"rendering {len(jobs)} reference clips", flush=True)
        asyncio.run(_render_all(jobs))
    cache = out_dir / "tts_reference_transcripts.json"
    ref = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    for it in items:
        key = it["id"]
        if key not in ref:
            ref[key] = {"full": judge_text(judge, load_audio(it["ref_audio"]))}
            for k, p in it["el_audio"].items():
                ref[key][k] = judge_text(judge, load_audio(p))
            cache.write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
        it["ref_text"] = ref[key]
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("versions", nargs="?", default="")
    ap.add_argument("--n-heldout", type=int, default=40)
    ap.add_argument("--reference", choices=("text", "edge"), default="text",
                    help="score against spoken text offline, or against Edge audio round-tripped through Whisper")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    ap.add_argument("--tiny", action="append", default=[], metavar="NAME=FOLDER",
                    help="add a direct-token Indic Tiny checkpoint")
    ap.add_argument("--tiny-stock", action="append", default=[], metavar="NAME=FOLDER",
                    help="add an Indic Tiny checkpoint with its original tokenizer")
    ap.add_argument("--pronunciation", type=Path, help="neural pronunciation checkpoint for Tiny TTS")
    ap.add_argument("--device", choices=("cpu", "cuda"))
    a = ap.parse_args()
    if a.n_heldout < 0:
        ap.error("--n-heldout must be nonnegative")
    import jiwer
    import librosa
    import torch
    from transformers.utils import logging as L
    L.set_verbosity_error()
    from vaaksetu.audio import save_wav
    from vaaksetu.data.fleet_variants import make_variants, mandatory_item
    from vaaksetu.stt.engine import STTEngine
    from vaaksetu.text import norm_for_scoring
    from vaaksetu.tts.engine import TTSEngine
    a.output_dir.mkdir(parents=True, exist_ok=True)
    items = [mandatory_item(), *make_variants(a.n_heldout, "heldout")]
    if a.device == "cpu":
        torch.set_num_threads(4)
    judge = STTEngine(device=a.device)
    judge.use("base")
    if a.reference == "edge":
        items_and_refs(items, judge, a.output_dir)
    else:
        for item in items:
            item["ref_text"] = {"full": item["spoken"], **item["elements_spoken"]}
    tts = TTSEngine(device=a.device)
    if a.pronunciation:
        from vaaksetu.tts.pronunciation import PronunciationModel
        pronunciation = PronunciationModel.load(a.pronunciation)
        tts._pronunciation = pronunciation
    else:
        pronunciation = None

    def cer(ref, hyp):
        return jiwer.cer(norm_for_scoring(ref), norm_for_scoring(hyp) or "∅")

    tiny = {}
    for specs, direct in ((a.tiny, True), (a.tiny_stock, False)):
        for spec in specs:
            name, sep, folder = spec.partition("=")
            if not sep or not name or Path(name).name != name:
                ap.error("Tiny sources must use NAME=FOLDER")
            tiny[name] = (Path(folder).resolve(), direct)
    for ver in [*filter(None, a.versions.split(",")), *tiny]:
        out = a.output_dir / f"tts_{ver}.json"
        score_data = {"version": ver, "reference": a.reference, "rows": []}
        if out.exists():
            previous = json.loads(out.read_text(encoding="utf-8"))
            if previous.get("reference") != a.reference:
                ap.error(f"{out} uses a different reference. Choose another --output-dir.")
            score_data = previous
        rows = score_data["rows"]
        done = {row["id"] for row in rows}
        if ver in tiny:
            from vaaksetu.tts.tiny import load_tiny
            folder, direct = tiny[ver]
            voice = load_tiny(folder, device=a.device, direct=direct)
        else:
            voice = None
        for it in items:
            if it["id"] in done:
                continue
            if voice:
                text = pronunciation.normalize(it["text"]) if pronunciation else it["text"]
                wav, sr = voice.synthesize(text, seed=0), voice.sample_rate
            else:
                wav, sr = tts.synthesize(it["text"], "ta", ver)
            if it["id"] == "fleet-mandatory":
                save_wav(a.output_dir / "tts_wavs" / f"mandatory_{ver}.wav", wav, sr)
            y = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=SR) if sr != SR else wav
            hyp = judge_text(judge, y)
            row = {"id": it["id"], "vocab": it["vocab"], "seconds": len(wav) / sr, "hyp": hyp,
                   "ref": it["ref_text"]["full"], "cer": cer(it["ref_text"]["full"], hyp), "elements": {}}
            for k, written in it["elements"].items():
                if voice:
                    text = pronunciation.normalize(written) if pronunciation else written
                    w, s2 = voice.synthesize(text, seed=0), voice.sample_rate
                else:
                    w, s2 = tts.synthesize(written, "ta", ver)
                y2 = librosa.resample(w.astype(np.float32), orig_sr=s2, target_sr=SR) if s2 != SR else w
                h2 = judge_text(judge, y2)
                row["elements"][k] = {"written": written, "hyp": h2, "ref": it["ref_text"][k],
                                      "cer": cer(it["ref_text"][k], h2)}
            rows.append(row)
            print(f"{ver} {it['id']} {row['seconds']:.1f}s cer={row['cer']:.3f} "
                  + " ".join(f"{k}={v['cer']:.2f}" for k, v in row["elements"].items()), flush=True)
            temp = out.with_suffix(".tmp")
            temp.write_text(json.dumps(score_data, ensure_ascii=False), encoding="utf-8")
            temp.replace(out)
        tts.drop()
        del voice
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
