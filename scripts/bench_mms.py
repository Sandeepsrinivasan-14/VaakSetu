"""Write the same bench manifest as bench_parler.py for the current MMS-VITS voices (base or a version).

  python scripts/bench_mms.py ta base results/mms_base_ta [N] [general]

`general` benchmarks the ordinary (non-number) sentences instead of the held-out number sentences.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import setup_console  # noqa: E402

setup_console()
import soundfile as sf  # noqa: E402

from vaaksetu.tts.augment import augment_number_corrections  # noqa: E402
from vaaksetu.tts.engine import TTSEngine  # noqa: E402

lang, ver, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 24
out.mkdir(parents=True, exist_ok=True)
tts, man = TTSEngine(), []
if sys.argv[5:] == ["general"]:
    from vaaksetu.data.seed_catalog import build_items
    items = [(i["text"], i["text"], "general") for i in build_items() if i["lang"] == lang and i["set"] == "general"][:n]
else:
    items = augment_number_corrections(lang, 80, seed=999)[:n]
for i, (w, s, c) in enumerate(items):
    ww, sr = tts.synthesize(w, lang, ver)
    ss, _ = tts.synthesize(s, lang, "base")           # the spoken-form reference is always the base voice
    pw, ps = out / f"{i:02d}_written.wav", out / f"{i:02d}_spoken.wav"
    sf.write(pw, ww, sr); sf.write(ps, ss, sr)
    man.append({"i": i, "written": w, "spoken": s, "category": c, "written_wav": str(pw), "spoken_wav": str(ps)})
(out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", len(man))
