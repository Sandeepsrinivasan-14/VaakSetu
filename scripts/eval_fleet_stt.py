"""STT on the fleet-alert sentence and its held-out variants, per element.

  python scripts/eval_fleet_stt.py SYSTEM[,SYSTEM...] [--conds clean,noise10,phone,reverb,fast]

SYSTEM  base | v006 | ...           project versions of the turbo base
        indic                       untrained vasista22 Tamil Whisper-medium
        indic_lora                  that model + results/exp/indic_ta_lora/adapter
        hf:DIR::NAME[::ADAPTER]     any other HF Whisper checkpoint (optionally with a LoRA adapter)
Sets    exact    the sentence, 8 Edge voices x 3 speeds (data/fleet/mandatory.jsonl)
        heldout  40 variants with other dates/times/amounts/vehicles/cities (data/fleet/heldout.jsonl)
Writes results/fleet/stt_<SYSTEM>_<SET>_<COND>.json (resumable).  Degradations are applied to the audio only;
decoding is identical for every system.  Build the audio first: scripts/build_fleet_audio.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vaaksetu.config import ROOT, setup_console  # noqa: E402

setup_console()
from stress_stt import COND  # noqa: E402

FILE = {"exact": "mandatory", "heldout": "heldout"}
OUT = ROOT / "results" / "fleet"
INDIC = "C:/Users/sndps/hf_local/whisper-tamil-medium"
INDIC_LORA = ROOT / "results" / "exp" / "indic_ta_lora" / "adapter"


def load_clips(name: str, degraded: bool) -> list[dict]:
    rows = [json.loads(l) for l in open(ROOT / "data" / "fleet" / f"{FILE[name]}.jsonl", encoding="utf-8")]
    if degraded:   # one speed, and for the 40 variants only the unseen SG male voice: keeps the sweep affordable
        rows = [r for r in rows if r["rate"] == "+0%" and (name == "exact" or "SG-Anbu" in r["audio"])]
    return rows


def make_engine(system: str, offload_encoder: bool = False):
    from peft import PeftModel

    from vaaksetu.stt.engine import STTEngine
    if system == "indic_hotel2":
        system = f"hf:{INDIC}::{system}::{ROOT / 'results' / 'exp' / 'indic_ta_hotel2' / 'adapter'}"
    if system == "indic_hotel3":
        system = f"hf:{INDIC}::{system}::{ROOT / 'results' / 'exp' / 'indic_ta_hotel3' / 'adapter'}"
    if system == "indic_hotel":  # alias: hf: specs contain ':' and cannot name a result file on Windows
        system = f"hf:{INDIC}::{system}::{ROOT / 'results' / 'exp' / 'indic_ta_hotel' / 'adapter'}"
    if system in ("indic", "indic_lora") or system.startswith("hf:"):
        if offload_encoder:
            raise ValueError("Encoder offload is supported for the project Whisper base and adapters")
        if system.startswith("hf:"):
            parts = system[3:].split("::")
            base, adapter = parts[0], (parts[2] if len(parts) > 2 else None)
        else:
            base, adapter = INDIC, (str(INDIC_LORA) if system == "indic_lora" else None)
        eng = STTEngine(base_model=base)
        gc, tk = eng.model.generation_config, eng.processor.tokenizer   # 2023 checkpoints: decoding configuration only
        if not getattr(gc, "lang_to_id", None):
            gc.lang_to_id = {f"<|{l}|>": tk.convert_tokens_to_ids(f"<|{l}|>") for l in ("en", "hi", "ta")}
            gc.task_to_id = {t: tk.convert_tokens_to_ids(f"<|{t}|>") for t in ("transcribe", "translate")}
            gc.is_multilingual = True
        gc.no_timestamps_token_id = tk.convert_tokens_to_ids("<|notimestamps|>")
        gc.use_cache = True
        if adapter:
            eng.model = PeftModel.from_pretrained(eng.model, adapter, adapter_name="a").to(eng.device).eval()
            eng.loaded.add("a")
            eng.use("a")
        return eng
    eng = STTEngine(offload_encoder=offload_encoder)
    eng.use(system)
    return eng


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("systems")
    ap.add_argument("--conds", default="clean,noise10,phone,reverb,fast")
    ap.add_argument("--sets", default="exact,heldout")
    ap.add_argument("--batch", type=int, default=4)
    audio_mode = ap.add_mutually_exclusive_group()
    audio_mode.add_argument("--full-audio", action="store_true", help="use the same long-audio chunking as the app")
    audio_mode.add_argument("--fit-window", action="store_true", help="time-stretch clips to fit one Whisper window")
    ap.add_argument("--offload-encoder", action="store_true", help="keep the frozen encoder on CPU")
    ap.add_argument("--limit", type=int, help="evaluate only the first N clips and label the resulting files")
    a = ap.parse_args()
    if a.limit is not None and a.limit < 1:
        ap.error("--limit must be positive")
    import jiwer
    import torch
    from transformers.utils import logging as L
    L.set_verbosity_error()
    from vaaksetu.audio import fit_whisper_window, load_audio, split_chunks
    from vaaksetu.data.fleet_variants import element_hits
    from vaaksetu.text import norm_for_scoring
    if a.offload_encoder:
        torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    for system in a.systems.split(","):
        tag = system.replace("hf:", "hf_").replace("/", "_").replace(":", "_")[-40:]
        mode = "_full" if a.full_audio else "_fit" if a.fit_window else ""
        if a.limit is not None:
            mode += f"_first{a.limit}"
        todo = [(s, c) for s in a.sets.split(",") for c in a.conds.split(",")
                if not (OUT / f"stt_{tag}_{s}_{c}{mode}.json").exists()]
        if not todo:
            continue
        eng = make_engine(system, a.offload_encoder)
        for sname, cond in todo:
            clips = load_clips(sname, degraded=cond != "clean")[:a.limit]
            raw = [load_audio(ROOT / c["audio"]) for c in clips]
            rng = np.random.default_rng(1234)
            audios = [COND[cond](y.copy(), rng, raw) for y in raw]
            t = time.time()
            if a.full_audio:
                groups = [split_chunks(audio) for audio in audios]
                pieces = iter(eng.transcribe([p for group in groups for p in group], "ta", batch_size=a.batch))
                hyps = [" ".join(next(pieces) for _ in group).strip() for group in groups]
            else:
                if a.fit_window:
                    audios = [fit_whisper_window(y) for y in audios]
                hyps = eng.transcribe(audios, "ta", batch_size=a.batch)
            rows = []
            for c, h in zip(clips, hyps):
                ref, hyp = norm_for_scoring(c["text"]), norm_for_scoring(h) or "∅"
                rows.append({"id": c["id"], "voice": c["voice"], "rate": c["rate"], "seen_voice": c["seen_voice"],
                             "vocab": c["vocab"], "ref": c["text"], "hyp": h, "exact": ref == hyp,
                             "wer": jiwer.wer(ref, hyp), "cer": jiwer.cer(ref, hyp),
                             "elements": element_hits(h, c)})
            (OUT / f"stt_{tag}_{sname}_{cond}{mode}.json").write_text(json.dumps(
                {"system": system, "set": sname, "cond": cond, "full_audio": a.full_audio,
                 "fit_window": a.fit_window,
                 "offloaded_encoder": a.offload_encoder, "limit": a.limit,
                 "seconds": time.time() - t, "rows": rows},
                ensure_ascii=False), encoding="utf-8")
            ex = sum(r["exact"] for r in rows)
            print(f"{system:12s} {sname:8s} {cond:8s} n={len(rows):3d} exact={ex:3d} "
                  f"meanWER={np.mean([r['wer'] for r in rows]):.3f} {time.time() - t:.0f}s", flush=True)
        del eng
        import gc
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
