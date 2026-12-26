"""Standalone loader - proves saved models are reusable outside this project.

Uses ONLY transformers + peft + soundfile/librosa (no `vaaksetu` import), so the
same code runs on Kaggle/Colab/another PC after copying a model folder.

  python scripts/load_demo.py stt models/stt/v007 clip.wav --lang ta [--device cpu]
  python scripts/load_demo.py tts models/tts/ta/v007 "டிக்கெட் விலை ₹500." out.wav [--device cpu]
  python scripts/load_demo.py merge models/stt/v007 dist/whisper-vaaksetu-merged
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path


def load_stt(folder: str, device: str):
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    folder = Path(folder)
    base = json.loads((folder / "adapter" / "adapter_config.json").read_text())["base_model_name_or_path"]
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = WhisperForConditionalGeneration.from_pretrained(base, dtype=dtype)
    model = PeftModel.from_pretrained(model, str(folder / "adapter")).to(device).eval()
    proc = WhisperProcessor.from_pretrained(str(folder / "processor"))
    # same decoding setting as training/eval: allow the symbols our conventions use
    settings_path = folder / "decoding.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else {}
    gc = model.generation_config
    gc.forced_decoder_ids = None
    gc.suppress_tokens = [t for t in (gc.suppress_tokens or [])
                          if not any(s in proc.tokenizer.decode([t]) for s in settings.get("allow_symbols", "/@:+#-"))]
    gc.max_new_tokens = settings.get("max_new_tokens", 400)
    return model, proc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stt", "tts", "tiny", "merge"])
    ap.add_argument("model")
    ap.add_argument("inp")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--lang", default="ta")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pronunciation", type=Path, help="optional trained Tamil neural pronunciation component")
    a = ap.parse_args()
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to cp1252 (₹, α, Tamil)

    import torch
    if a.mode == "stt":
        import librosa
        model, proc = load_stt(a.model, a.device)
        wav, _ = librosa.load(a.inp, sr=16000)
        feats = proc(wav, sampling_rate=16000, return_tensors="pt").input_features.to(a.device, model.dtype)
        with torch.inference_mode():
            ids = model.generate(input_features=feats, language=a.lang, task="transcribe",
                                 num_beams=1, do_sample=False)
        print(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())

    elif a.mode == "tts":
        import soundfile as sf
        from transformers import AutoTokenizer, VitsModel
        tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
        model = VitsModel.from_pretrained(a.model).to(a.device).eval()
        torch.manual_seed(0)
        with torch.inference_mode():
            text = unicodedata.normalize("NFC", a.inp)
            wav = model(**tok(text, return_tensors="pt").to(a.device)).waveform[0].cpu().numpy()
        sf.write(a.out or "out.wav", wav, model.config.sampling_rate)
        print(f"wrote {a.out or 'out.wav'} ({len(wav) / model.config.sampling_rate:.2f}s)")

    elif a.mode == "tiny":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from vaaksetu.tts.tiny import load_tiny
        voice = load_tiny(Path(a.model).resolve(), device=a.device)
        text = a.inp
        if a.pronunciation:
            from vaaksetu.tts.pronunciation import PronunciationModel
            if voice.lang != "ta":
                ap.error("the pronunciation checkpoint expects Tamil input")
            text = PronunciationModel.load(a.pronunciation).normalize(text)
        wav = voice.synthesize(text, seed=0)
        output = Path(a.out or "out.wav")
        voice.save_wav(wav, output)
        print(f"wrote {output} ({len(wav) / voice.sample_rate:.2f}s)")

    else:  # merge LoRA into a plain Whisper checkpoint (no peft needed to use it)
        model, proc = load_stt(a.model, "cpu")
        merged = model.merge_and_unload()
        merged.save_pretrained(a.inp)
        proc.save_pretrained(a.inp)
        print(f"merged full model saved to {a.inp}")


if __name__ == "__main__":
    main()
