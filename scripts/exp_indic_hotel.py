"""Tamil-specific candidate for the hotel paragraph: continue the Tamil-medium LoRA on all Tamil corrections.

  python scripts/exp_indic_hotel.py [EPOCHS]        # round 1, default 5
  python scripts/exp_indic_hotel.py EPOCHS round2    # + random-value and extra real-speech clips, strong augmentation
  python scripts/exp_indic_hotel.py EPOCHS rehearse  # from round 2: repeat the older correction batches

Parent  results/exp/indic_ta_lora/adapter (never modified)
Output  results/exp/indic_ta_hotel/adapter        nothing is registered or promoted here
Measure with:  python scripts/hotel_tamil_stt.py eval indic_hotel
               python scripts/stress_hotel_stt.py indic_hotel
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, load_config, setup_console  # noqa: E402

setup_console()
BASE = "C:/Users/sndps/hf_local/whisper-tamil-medium"
PARENT = ROOT / "results" / "exp" / "indic_ta_lora" / "adapter"
OUT = ROOT / "results" / "exp" / "indic_ta_hotel"


def main() -> None:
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
    parent, out = PARENT, OUT
    mode = sys.argv[2] if len(sys.argv) > 2 else "round1"
    if mode in ("round2", "rehearse"):                  # extra clips are not stored in the shared database
        parent, out = OUT / "adapter", ROOT / "results" / "exp" / "indic_ta_hotel2"
        for line in open(ROOT / "data/hotel_stt/vary.jsonl", encoding="utf-8"):
            r = json.loads(line)
            corr.append({"audio_path": str(ROOT / "data/hotel_stt" / r["audio"]), "text": r["text"],
                         "lang": "ta", "batch": "hotel-vary"})
        real = [json.loads(l) for l in open(ROOT / "data/real_fleurs_train/manifest.jsonl", encoding="utf-8")]
        for r in [r for r in real if r["lang"] == "ta"][96:]:   # the first 96 are already in the store
            corr.append({"audio_path": str(ROOT / r["audio"]), "text": r["raw"] or r["text"], "lang": "ta",
                         "batch": "real-tamil-train-2"})
        cfg["train"]["augment"] = "strong"
    if mode == "rehearse":
        # Round 2 drowned the older writing convention (05/09/2025, MH12KT5678) under hyphenated hotel values.
        # One more pass from round 2 in which the older correction batches' training clips repeat.
        parent, out = out / "adapter", ROOT / "results" / "exp" / "indic_ta_hotel3"
        corr += [r for r in corr if r["batch"] in ("round1", "round2", "round3", "import", "ui")] * 5
        cfg["train"]["augment"] = True
    cfg["base_model"] = BASE
    tc = cfg["train"]
    tc["batch_size"], tc["grad_accum"] = 2, 4          # medium on 4 GB without spilling: effective batch of 8
    tc["epochs"] = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    tc["balance_batches"] = False                      # balancing would repeat the 1- and 2-clip batches 150x
    print(f"Tamil corrections {len(corr)}, anchors {len(anch)}, epochs {tc['epochs']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    stats = train_stt(corr, anch, out, parent_adapter=parent, cfg=cfg, log=lambda m: print(m, flush=True))
    (out / "train_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("steps", "loss_per_epoch", "train_seconds")}))


if __name__ == "__main__":
    main()
