"""Fetch a small slice of real human read speech (Google FLEURS test split, CC-BY-4.0) for en/hi/ta.

Only the first row groups of each parquet are read over HTTP range requests (no 400 MB downloads).
Output: data/real_fleurs/<lang>/NNN.wav (16 kHz mono) + data/real_fleurs/manifest.jsonl
  python scripts/fetch_fleurs.py [N_PER_LANG=60]
"""
import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.audio import decode_audio_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CODES = {"en": "en_us", "hi": "hi_in", "ta": "ta_in"}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("n", nargs="?", type=int, default=60)
parser.add_argument("--split", choices=("test", "train"), default="test")
parser.add_argument("--langs", nargs="+", choices=list(CODES), default=list(CODES))
args = parser.parse_args()
fs = HfFileSystem()
out = ROOT / "data" / ("real_fleurs" if args.split == "test" else "real_fleurs_train")
man = []
for lang in args.langs:
    code = CODES[lang]
    (out / lang).mkdir(parents=True, exist_ok=True)
    with fs.open(f"datasets/google/fleurs@refs%2Fconvert%2Fparquet/{code}/{args.split}/0000.parquet", "rb") as f:
        pf = pq.ParquetFile(f)
        n = 0
        for rg in range(pf.num_row_groups):
            if n >= args.n:
                break
            for r in pf.read_row_group(rg).to_pylist():
                if n >= args.n:
                    break
                p = out / lang / f"{n:03d}.wav"
                p.write_bytes(r["audio"]["bytes"])           # original wav/flac bytes
                y = decode_audio_file(p, 16000)
                sf.write(p, y, 16000)
                man.append({"lang": lang, "audio": str(p.relative_to(ROOT)).replace("\\", "/"), "text": r["transcription"],
                            "raw": r.get("raw_transcription", ""), "gender": r.get("gender"), "seconds": round(len(y) / 16000, 2)})
                n += 1
    print(lang, n, flush=True)
(out / "manifest.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in man), encoding="utf-8")
print("done", len(man))
