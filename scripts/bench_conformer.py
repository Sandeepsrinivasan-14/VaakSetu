"""Run an AI4Bharat IndicConformer (NeMo) checkpoint on the project's STT eval clips.

Run with the isolated NeMo environment (NeMo pins conflict with the main env):

  .venv-nemo/Scripts/python scripts/bench_conformer.py ta C:/Users/sndps/hf_local/conformer_ta [ctc|rnnt]

Writes results/bench/stt_conformer_<lang>_<decoder>.json in the format scripts/bench_stt.py scores
(`python scripts/bench_stt.py score FILE`, main env, identical `norm_for_scoring` metric as Whisper).
Only clips of the given language are decoded; English has no AI4Bharat checkpoint and stays on Whisper.
"""
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
lang, ckpt = sys.argv[1], Path(sys.argv[2])
dec = sys.argv[3] if len(sys.argv) > 3 else "ctc"

import nemo.collections.asr as nemo_asr  # noqa: E402

nemo_file = next(ckpt.glob("*.nemo"))
model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(str(nemo_file), map_location="cuda" if torch.cuda.is_available() else "cpu")
model.eval()
model.change_decoding_strategy(decoder_type=dec)  # "ctc" (fast) or "rnnt"

EVAL_SETS = {"round1_train", "round1_test", "round2_train", "round2_test", "round3_train", "round3_test", "general"}
clips = [json.loads(l) for l in open(ROOT / "data/seed/manifest.jsonl", encoding="utf-8")]
clips = [c for c in clips if c["lang"] == lang and c["set"] in EVAL_SETS]

tmp = ROOT / "results" / "bench" / f"_conf_tmp_{lang}"
tmp.mkdir(parents=True, exist_ok=True)
paths = []
for c in clips:  # 16 kHz mono wavs (the Edge-TTS wavs are already 16 kHz; resample defensively)
    y, _ = librosa.load(ROOT / c["audio"], sr=16000, mono=True)
    p = tmp / (c["item_id"] + f"__v{c['voice_idx']}.wav")
    sf.write(p, y.astype(np.float32), 16000)
    paths.append(str(p))

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
t = time.time()
with torch.no_grad():
    out = model.transcribe(paths, batch_size=8)
secs = time.time() - t
hyps = out[0] if isinstance(out, tuple) else out  # hybrid models return (best, all) tuples
hyps = [h.text if hasattr(h, "text") else str(h) for h in hyps]

rows = [{"item_id": c["item_id"], "voice": c["voice_idx"], "set": c["set"], "lang": lang, "category": c["category"],
         "term": c["term"], "ref": c["text"], "hyp": h, "audio": c["audio"]} for c, h in zip(clips, hyps)]
# `correct` flag as in vaaksetu.eval.evaluate.eval_stt
sys.path.insert(0, str(ROOT))
from vaaksetu.text import norm_for_scoring  # noqa: E402

for r in rows:
    r["correct"] = norm_for_scoring(r["hyp"]) == norm_for_scoring(r["ref"])
res = {"model": f"indicconformer-{lang}-{dec}", "seconds": secs, "n": len(rows),
       "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None, "rows": rows}
outp = ROOT / "results" / "bench" / f"stt_conformer_{lang}_{dec}.json"
outp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", outp, f"{secs:.1f}s for {len(rows)} clips")
