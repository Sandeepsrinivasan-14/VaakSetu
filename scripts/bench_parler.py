"""Benchmark ai4bharat/indic-parler-tts on the same held-out number sentences used for MMS-VITS.

Run with the isolated environment (.venv-indic, transformers 4.46 + parler-tts):

  .venv-indic/Scripts/python scripts/bench_parler.py ta --n 24 --out results/parler_ta

It synthesises the *written* sentences (digits, ₹, %, ° as typed) and the *spoken-form* reference,
saves both as wavs, and writes a manifest so the main environment (Whisper judge) can score them
with scripts/score_wavs.py.  No text is rewritten at inference time.
"""
import argparse
import json
import sys
from pathlib import Path

import soundfile as sf
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.tts.augment import augment_number_corrections  # noqa: E402

DESC = {
    "en": "Rohit speaks in a clear, moderately paced voice with very clear audio and no background noise.",
    "hi": "Rohit speaks in a clear, moderately paced voice with very clear audio and no background noise.",
    "ta": "Jaya speaks in a clear, moderately paced voice with very clear audio and no background noise.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="ai4bharat/indic-parler-tts")
    ap.add_argument("--general", action="store_true", help="benchmark the general (non-number) sentences instead")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ParlerTTSForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
    tok = AutoTokenizer.from_pretrained(a.model)
    desc_tok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
    sr = model.config.sampling_rate
    if a.general:  # ordinary sentences (written == spoken): guards against "reads numbers but speaks worse"
        from vaaksetu.data.seed_catalog import build_items
        items = [(i["text"], i["text"], "general") for i in build_items()
                 if i["lang"] == a.lang and i["set"] == "general"][:a.n]
    else:
        items = [t for t in augment_number_corrections(a.lang, 80, seed=999)][:a.n]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    manifest = []

    def say(text, path):
        d = desc_tok(DESC[a.lang], return_tensors="pt").to(dev)
        p = tok(text, return_tensors="pt").to(dev)
        with torch.no_grad():
            g = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                               prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
        sf.write(path, g.cpu().float().numpy().squeeze(), sr)

    for i, (written, spoken, cat) in enumerate(items):
        w, s = out / f"{i:02d}_written.wav", out / f"{i:02d}_spoken.wav"
        say(written, w); say(spoken, s)
        manifest.append({"i": i, "written": written, "spoken": spoken, "category": cat,
                         "written_wav": str(w), "spoken_wav": str(s)})
        print(i, written, flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
