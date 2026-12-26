"""Experiment: the project's LoRA recipe on top of vasista22/whisper-tamil-medium, judged by the project gate.

  python scripts/exp_indic_ta_lora.py train      # train on the Tamil corrections + Tamil anchors (nothing is registered)
  python scripts/exp_indic_ta_lora.py eval       # held-out eval + gate vs the active turbo model (v006 Tamil rows)

Same data, same hyper-parameters and the same gate as `learning.cycle_stt`; only the base model differs and
only Tamil rows are used. Output stays in results/exp/indic_ta_lora (the live registry is never touched).
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, load_config, setup_console  # noqa: E402

setup_console()
BASE = "C:/Users/sndps/hf_local/whisper-tamil-medium"
OUT = ROOT / "results" / "exp" / "indic_ta_lora"


def train():
    from vaaksetu.data.store import DataStore
    from vaaksetu.learning import ensure_stt_anchors
    from vaaksetu.stt.train import train_stt

    store = DataStore()
    ensure_stt_anchors(store)
    to_row = lambda r: {"audio_path": str(store.audio_path(r["audio_sha"])), "text": r["text"],
                        "lang": r["lang"], "batch": r.get("batch")}
    corr = [to_row(r) for r in store.samples("stt", lang="ta", role="correction")]
    anch = [to_row(r) for r in store.samples("stt", lang="ta", role="anchor")]
    cfg = copy.deepcopy(load_config("stt"))
    cfg["base_model"] = BASE
    cfg["train"]["batch_size"], cfg["train"]["grad_accum"] = 4, 2     # medium on 4 GB: same effective batch of 8
    print(f"Tamil corrections {len(corr)}, anchors {len(anch)}")
    OUT.mkdir(parents=True, exist_ok=True)
    stats = train_stt(corr, anch, OUT, parent_adapter=None, cfg=cfg)
    (OUT / "train_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("steps", "loss_per_epoch", "train_seconds")}))


def evaluate():
    import torch
    from peft import PeftModel

    from vaaksetu.data.seed_catalog import EVAL_SETS
    from vaaksetu.eval.evaluate import eval_stt, load_manifest
    from vaaksetu.eval.metrics import summarize
    from vaaksetu.learning import free_gpu, gate
    from vaaksetu.stt.engine import STTEngine

    cfg = load_config("stt")
    clips = [c for c in load_manifest() if c["set"] in EVAL_SETS and c["lang"] == "ta"]
    eng = STTEngine()
    old_rows = eval_stt(eng, "active", clips)
    del eng
    free_gpu()

    eng = STTEngine(base_model=BASE)
    gc, tk = eng.model.generation_config, eng.processor.tokenizer      # 2023 checkpoint: decoding configuration only
    if not getattr(gc, "lang_to_id", None):
        gc.lang_to_id = {f"<|{l}|>": tk.convert_tokens_to_ids(f"<|{l}|>") for l in ("en", "hi", "ta")}
        gc.task_to_id = {t: tk.convert_tokens_to_ids(f"<|{t}|>") for t in ("transcribe", "translate")}
        gc.is_multilingual = True
    gc.no_timestamps_token_id = tk.convert_tokens_to_ids("<|notimestamps|>")
    gc.use_cache = True
    untrained = eval_stt(eng, "base", clips, batch_size=8)
    eng.model = PeftModel.from_pretrained(eng.model, str(OUT / "adapter"), adapter_name="indic_ta").to(eng.device).eval()
    eng.loaded.add("indic_ta")
    new_rows = eval_stt(eng, "indic_ta", clips, batch_size=8)
    ok, reasons = gate(new_rows, old_rows, "wer", cfg["gate"]["max_general_wer_increase"],
                       cfg["gate"]["max_prev_corrections_wer_increase"], [s for s in EVAL_SETS if s != "general"],
                       n_boot=cfg["gate"].get("bootstrap_samples", 300))
    # Real read speech (FLEURS, scripts/fetch_fleurs.py): the synthetic-only gate cannot see regressions here.
    import jiwer

    from vaaksetu.audio import load_audio
    from vaaksetu.text import norm_for_scoring
    real = [json.loads(l) for l in open(ROOT / "data/real_fleurs/manifest.jsonl", encoding="utf-8")]
    real = [r for r in real if r["lang"] == "ta"]
    audios = [load_audio(ROOT / r["audio"]) for r in real]
    refs = [norm_for_scoring(r["raw"] or r["text"]) for r in real]
    real_wer = {}
    for name, ver in (("indic_untrained", "base"), ("indic_lora", "indic_ta")):
        eng.use(ver)
        hyps = [norm_for_scoring(h) or "∅" for h in eng.transcribe(audios, "ta", batch_size=8)]
        real_wer[name] = {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps), "n": len(refs)}
    res = {"gate_pass": ok, "reasons": reasons, "active_turbo": summarize(old_rows),
           "indic_untrained": summarize(untrained), "indic_lora": summarize(new_rows),
           "fleurs_ta_clean_real_speech": real_wer,
           "rows": {"active_turbo": old_rows, "indic_untrained": untrained, "indic_lora": new_rows}}
    (OUT / "eval.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("GATE:", "PASS" if ok else "FAIL")
    for r in reasons:
        print("  ", r)
    for name in ("active_turbo", "indic_untrained", "indic_lora"):
        print(name, json.dumps(res[name], ensure_ascii=False)[:1500])
    torch.cuda.empty_cache()


if __name__ == "__main__":
    {"train": train, "eval": evaluate}[sys.argv[1]]()
