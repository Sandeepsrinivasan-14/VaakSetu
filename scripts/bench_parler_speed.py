"""Latency / VRAM of Indic-Parler-TTS on this machine (run in .venv-indic):
  .venv-indic/Scripts/python scripts/bench_parler_speed.py C:/Users/sndps/hf_local/indic-parler-tts
"""
import sys, time
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

path = sys.argv[1]
t0 = time.time()
m = ParlerTTSForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float16).to("cuda")
tok = AutoTokenizer.from_pretrained(path); dtok = AutoTokenizer.from_pretrained(m.config.text_encoder._name_or_path)
print(f"load {time.time()-t0:.0f}s  params={sum(p.numel() for p in m.parameters())/1e6:.0f}M  vram_after_load={torch.cuda.memory_allocated()/2**20:.0f}MB")
d = dtok("Jaya speaks in a clear, moderately paced voice with very clear audio and no background noise.", return_tensors="pt").to("cuda")
for text in ["இன்று சந்தையில் அதிக கூட்டம் இருந்தது.", "இரவில் வானத்தில் நட்சத்திரங்கள் மின்னின.", "மருத்துவர் ஓய்வெடுக்க அறிவுறுத்தினார்."]:
    p = tok(text, return_tensors="pt").to("cuda"); torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        g = m.generate(input_ids=d.input_ids, attention_mask=d.attention_mask, prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
    torch.cuda.synchronize(); dt = time.time() - t; sec = g.shape[-1] / m.config.sampling_rate
    print(f"synth {dt:.1f}s for {sec:.1f}s audio  (RTF {dt/sec:.1f}x)  peak_vram={torch.cuda.max_memory_allocated()/2**20:.0f}MB")
