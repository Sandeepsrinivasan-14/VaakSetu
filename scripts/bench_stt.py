"""STT benchmark on the project's seed evaluation clips (en/hi/ta).

  python scripts/bench_stt.py whisper v006   -> results/bench/stt_whisper_v006.json   (main env)
  python scripts/bench_stt.py whisper base   -> results/bench/stt_whisper_base.json
  python scripts/bench_stt.py hfwhisper DIR LANG NAME  -> results/bench/stt_NAME.json  (any HF Whisper checkpoint, one language)
  python scripts/bench_stt.py score FILE     -> re-print the WER/CER summary of any rows file

Other backends (e.g. IndicConformer in .venv-indic) write a JSON {"rows":[{item_id,set,lang,ref,hyp,...}],
"seconds":..} in the same format and are scored here with the identical metric code (`norm_for_scoring`).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import RESULTS_DIR, setup_console  # noqa: E402

setup_console()


def summary(rows):
    from vaaksetu.eval.metrics import summarize
    return summarize(rows, keys=("set", "lang"))


def main():
    mode = sys.argv[1]
    if mode in ("whisper", "hfwhisper"):
        import torch
        from transformers.utils import logging as L
        L.set_verbosity_error()
        from vaaksetu.eval.evaluate import eval_stt
        from vaaksetu.stt.engine import STTEngine
        if mode == "whisper":
            ver, name, eng, clips = sys.argv[2], f"whisper-{sys.argv[2]}", STTEngine(), None
        else:  # other checkpoint, same engine/decoding, one language
            from vaaksetu.eval.evaluate import load_manifest
            from vaaksetu.data.seed_catalog import EVAL_SETS
            d, lang, name = sys.argv[2], sys.argv[3], sys.argv[4]
            ver, eng = "base", STTEngine(base_model=d)
            gc, tk = eng.model.generation_config, eng.processor.tokenizer
            if not getattr(gc, "lang_to_id", None):  # pre-2023 community checkpoints ship an outdated generation config
                gc.lang_to_id = {f"<|{l}|>": tk.convert_tokens_to_ids(f"<|{l}|>") for l in ("en", "hi", "ta")}
                gc.task_to_id = {t: tk.convert_tokens_to_ids(f"<|{t}|>") for t in ("transcribe", "translate")}
                gc.is_multilingual = True
            gc.no_timestamps_token_id = tk.convert_tokens_to_ids("<|notimestamps|>")  # else the prefix token leaks into the output
            gc.use_cache = True  # these checkpoints were saved with use_cache=false (training setting)
            clips = [c for c in load_manifest() if c["set"] in EVAL_SETS and c["lang"] == lang]
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        rows = eval_stt(eng, ver, clips)
        secs = time.time() - t
        out = {"model": name, "seconds": secs, "n": len(rows),
               "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
               "rows": rows}
        p = RESULTS_DIR / "bench" / (f"stt_whisper_{ver}.json" if mode == "whisper" else f"stt_{name}.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {p}")
    else:
        out = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    print(f"MODEL {out['model']} n={out['n']} seconds={out['seconds']:.1f} "
          f"({out['seconds'] / out['n']:.3f} s/clip) peak_vram_mb={out.get('peak_vram_mb')}")
    print(json.dumps(summary(out["rows"]), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
