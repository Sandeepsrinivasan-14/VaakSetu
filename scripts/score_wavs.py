"""Score a bench manifest (see bench_parler.py) with the unmodified Whisper judge.

  python scripts/score_wavs.py ta results/parler_ta

Two numbers (lower is better):
  vs_spoken_audio : CER(Whisper(written wav), Whisper(spoken wav))   - same metric as the MMS experiments
  vs_spoken_text  : CER(Whisper(written wav), spoken text)           - against the true target words
"""
import json
import sys
from pathlib import Path

import librosa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import setup_console  # noqa: E402

setup_console()
from transformers.utils import logging as L  # noqa: E402

L.set_verbosity_error()
from vaaksetu.eval.metrics import cer  # noqa: E402
from vaaksetu.stt.engine import STTEngine  # noqa: E402
from vaaksetu.text import norm_for_scoring  # noqa: E402

lang, out = sys.argv[1], Path(sys.argv[2])
man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
stt = STTEngine(); stt.use("base")
tx = lambda p: stt.transcribe([librosa.load(p, sr=16000)[0]], lang)[0]
a, b, rows = [], [], []
for m in man:
    hw, hs = norm_for_scoring(tx(m["written_wav"])), norm_for_scoring(tx(m["spoken_wav"]))
    ref = norm_for_scoring(m["spoken"])
    a.append(cer(hs, hw)); b.append(cer(ref, hw))
    rows.append({**m, "hyp_written": hw, "hyp_spoken": hs})
print(f"SCORE {lang} n={len(man)} vs_spoken_audio={sum(a)/len(a):.3f} vs_spoken_text={sum(b)/len(b):.3f}")
(out / "scores.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
