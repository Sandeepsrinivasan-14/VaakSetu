# VaakSetu – Technical Documentation

VaakSetu (*vāk* "speech" + *setu* "bridge") is a speech-to-text (STT) and text-to-speech (TTS) system for **Tamil, Hindi and English (Indian)**. It improves from human corrections by training the models themselves: adapters and model weights change, not lookup tables or text-replacement rules.

```
Base model → incorrect output → human correction → training data (append-only store)
          → fine-tuning (adapter / partial) → new version → evaluation + promotion gate
          → retest → improved output → (repeat with new corrections, old ones kept)
```

---

## 1. Model selection

| | STT | TTS |
|---|---|---|
| **Base model** | `openai/whisper-large-v3-turbo` (809 M params, MIT) | `facebook/mms-tts-tam`, `-hin`, `-eng` (VITS, 36.3 M params each) |
| **Why** | Strongest open multilingual ASR that still runs on a 4 GB laptop GPU in bf16 (≈1.6 GB). Supports ta/hi/en natively. Mature LoRA tooling (PEFT). | One of the few open TTS families with **Tamil and Hindi** checkpoints that can be fully fine-tuned on a 4 GB GPU. End-to-end VITS: text → waveform with no separate vocoder. |
| **Capabilities** | Transcription in 99 languages. Handles code-mixed speech. Outputs arbitrary Unicode (α, ₹, °, µ). | Character-level input. The base vocabulary has no symbols, and English has only digits 0–6, so unknown characters are **silently dropped** (the main failure mode). |
| **Licence** | MIT | CC-BY-NC 4.0 (fine for research/evaluation; for commercial use swap in AI4Bharat Indic Parler-TTS (Apache-2.0), which needs a 16 GB GPU to train) |
| **Rejected** | Whisper-small (poor Tamil). IndicConformer (NeMo, fragile on Windows). Gemma 3n/4 as ASR (≥ 5 GB, cannot be fine-tuned on 4 GB). | XTTS-v2 (non-commercial licence, too heavy). Indic Parler-TTS (0.9 B, too big to train locally). |

**Gemma** (`gemma3n:e2b` via Ollama, configurable to Gemma 4 with `VAAKSETU_GEMMA_MODEL`) is used as a *correction assistant only*:
- It suggests a corrected transcript or the spoken form of a sentence.
- The human accepts or edits the suggestion before it is saved.
- It is never used at inference time and never writes training data on its own.
- Measured with `gemma3n:e2b`: English and Hindi suggestions were correct (`alpha particles` → `α particles`; `तीन हजार रुपए` → `₹3,000`; a correct spoken form for `₹2,500 … 15/08/2024`). The Tamil spoken form for `₹2,500` was wrong, so human confirmation is required. A larger Gemma is recommended for Tamil.

## 2. Input / output coverage

| Category | STT target convention | TTS example (written → spoken) |
|---|---|---|
| Names | correct spelling in the sentence's script (ஸ்ரீநிவாசன், श्रीनिवासन, Srinivasan) | – (native script is already handled) |
| Greek / Unicode | `α particles`, `β क्षय`, `γ கதிர்கள்` | `α` → "alpha / अल्फा / ஆல்பா" |
| Currency | `₹2,500`; decimal paise kept as given (`₹5,850.50`) | `₹2,500` → "two thousand five hundred rupees"; `₹5,850.50` → "ஐயாயிரத்து எண்ணூற்று ஐம்பது ரூபாய் ஐம்பது காசு" |
| Dates | `15/08/2024` (DD/MM/YYYY) or `24-07-2026` (DD-MM-YYYY) - whichever separator the source uses | → "fifteenth august twenty twenty four" / "இருபத்து நான்கு ஜூலை இரண்டாயிரத்து இருபத்தாறு" |
| Time (24h) | `14:30`, `18:00` | → "பதினான்கு முப்பது" / "பதினெட்டு மணி" |
| Alphanumeric | `TN09AB1234`, `ABCDE1234F`, or hyphenated `TN88-AB-1234` | → "t n zero nine a b one two three four" (hyphens ignored when spelling out) |
| Units / symbols | `37°C`, `45%`, `5 µg`, `98.6°F` | → "thirty seven degrees celsius" |
| Technical / code-mixed terms | `எல்பிஜி` (LPG), `ஜிபிஎஸ்` (GPS), `டாஷ்போர்டு` (dashboard), `ஃப்ளீட் மேனேஜர்` (fleet manager) - English loanwords already transliterated into the sentence's script | acronyms spelled letter-by-letter (`எல்பிஜி` → "எல் பி ஜி"); transliterated loanword phrases read as written |

## 3. Languages

| Language | STT | TTS | Tested |
|---|---|---|---|
| Tamil (ta) | ✔ Whisper `ta` | ✔ `mms-tts-tam` | ✔ all categories |
| Hindi (hi) | ✔ Whisper `hi` | ✔ `mms-tts-hin` | ✔ all categories |
| English, Indian (en) | ✔ Whisper `en` | ✔ `mms-tts-eng` | ✔ all categories |

Other Whisper and MMS languages can be added by adding a row to `LANGS` in `vaaksetu/config.py`. They have not been tested.

## 4. Error correction and learning

**STT** (app tab *Speech → Text*, or `scripts/train.py import`):
1. The model transcribes the audio.
2. The human edits the transcript. Gemma can suggest a correction; the human confirms it.
3. The (audio, corrected text, original output, model version) record is stored.

**TTS** (app tab *Text → Speech*): the human flags a bad reading and supplies either
- a **spoken form**: the **frozen base voice** reads it to produce the target audio, so the voice stays identical, or
- **their own recording** of the correct reading.

The training pair is (**original written text** → target speech). The model learns to read `₹500` correctly itself. No substitution happens at inference time.

## 5. Model-level training

### STT – LoRA on the Whisper decoder
| | |
|---|---|
| Trainable | LoRA r=32, α=64, dropout 0.05 on `q,k,v,out_proj` of self- and cross-attention and on `fc1,fc2` of all 4 decoder layers: **4.26 M params (0.52 %)** |
| Frozen | the whole 32-layer audio encoder, embeddings, all base weights (**≈ 809 M**) |
| Why decoder-only | The errors are in *what is written* (spelling, formatting, symbols), which is the decoder's job. The frozen encoder keeps acoustic robustness intact and is run under `no_grad`, so training fits in 4 GB. |
| Loss | token cross-entropy on the corrected transcript (forced language/task tokens masked). On replay clips it adds **Learning-without-Forgetting** KL(base ‖ adapted) on the token distributions: the frozen base is obtained by disabling the adapter, weight 1.0. |
| Decoding | Whisper's default `suppress_tokens` forbids `/ @ : + # -`, so `15/08/2024` or a hyphenated `24-07-2026` / `TN88-AB-1234` could never be produced. Those tokens are un-suppressed, with the same setting for base and all versions. `max_new_tokens` is 400 (Whisper's hard decoder limit is 448 total positions) so a long multi-clause sentence is never silently truncated mid-output. |
| Precision | base in bf16, adapters in fp32, autocast |
| Hyperparameters | lr 3e-4 (×0.5 when warm-starting from a previous adapter; cosine schedule, 10 % warm-up), 6 epochs, batch 8, AdamW wd 0.01, grad-clip 1.0, replay ratio 0.5, seed 42 |
| Augmentation | on-the-fly speed perturbation 0.9–1.1×, gain 0.6–1.2, Gaussian noise at 15–30 dB SNR |
| **EMA** | the saved adapter is an exponential moving average of the weights (decay 0.999), not the last step. Decay is warmup-corrected (`d = min(0.999, step/(step+10))`) so a ~200-step run still tracks a useful average instead of sitting near the random LoRA init. Smooths out noise from training on a few hundred clips. |
| **Per-language loss weight** | Tamil corrections are weighted ×1.4 in the token-level cross-entropy (`lang_loss_weight` in `configs/stt.yaml`); Hindi/English stay at ×1.0. Anchors are *never* reweighted, so the replay/LwF anti-forgetting balance is unaffected — only the correction loss for the language that needs the most help gets a bigger gradient share. |
| **Balanced batch replay** | Corrections are grouped by their collection batch (`round1`, `round2`, an import, the live app's `ui` batch, ...). Each batch contributes the *same* number of rows per epoch (resampled with replacement if it's smaller than the largest), instead of flat concatenation. This directly targets the mechanism behind the documented Tamil round-2 regression: a large later batch would otherwise dominate the epoch's gradient and quietly erode what a smaller, earlier batch taught. `balance_batches: true` in `configs/stt.yaml`; disable to reproduce the old behaviour. |

### TTS – partial fine-tuning of VITS
| | |
|---|---|
| Trainable | `text_encoder` (incl. new symbol embeddings; base-vocabulary rows frozen by a gradient mask) |
| Frozen | `duration_predictor`, `posterior_encoder`, `flow`, `decoder` (HiFi-GAN). The voice, timbre and rhythm cannot drift. |
| Objective | VITS prior-side losses: the frozen posterior encoder and flow map the target speech to latents. **Monotonic Alignment Search** aligns them to the characters. Loss = closed-form KL(posterior‖text prior), including the posterior variance term. No discriminator is needed. |
| New symbols | Each unseen character (α β γ ₹ ° % / µ, missing digits, Latin letters inside Tamil/Hindi text) and every digit becomes **4 learnable sub-token slots** (`α, α#1, α#2, α#3`). One VITS token has only one prior, so a multi-phoneme reading ("alpha") needs several positions. This is sub-word tokenisation; what each slot sounds like is learned. |
| Learning rates | new embeddings 2e-3, text encoder 2e-5. Adam β=(0.8, 0.99). |
| Other | 60 epochs, batch 8, grad-clip 5, dropout **and layerdrop off** during fine-tuning, posterior **mean** used as the target latent (lower variance) |
| **EMA** | same warmup-corrected exponential moving average (decay 0.999) as STT, applied to the trainable text-encoder weights (including the new symbol embeddings) before saving. |

**Why these choices (Tamil ablation, 21 corrections + 10 anchors, round-trip CER; base: corrected 0.364 / held-out 0.270 / general 0.133):**

| Variant | corrected | held-out | general |
|---|---|---|---|
| KL without posterior-variance term (first attempt) | 0.625 | 0.544 | 0.477 |
| text enc. + duration predictor, train mode (dropout + layerdrop 0.1) | 0.536 | 0.534 | 0.229 |
| same, dropout off | 0.483 | 0.288 | 0.237 |
| duration predictor + new embeddings only | 0.553 | 0.382 | 0.277 |
| new embeddings only | 0.312 | 0.244 | 0.133 |
| **text encoder + new embeddings, duration frozen (chosen)** | **0.217** | **0.234** | **0.131** |

Rows 2–4 were 30-epoch runs, the others 60. Fine-tuning the stochastic duration predictor on a few dozen sentences damaged *all* speech, so it stays frozen. (Ablation scripts are kept locally in `archive/tts-ablation/`.)

## 6. Training data persistence

```
data/vaaksetu.db            SQLite (schema in vaaksetu/data/store.py)
  samples                   uid, modality, lang, category, text, spoken, audio_sha,
                            model_output, model_version, was_error, role, batch, source,
                            status (active|retired), created_at
  training_runs             model_key, version, parent, base_model, snapshot file + SHA-256,
                            n_samples, hyper-parameters, metrics, promoted
  triggers                  DELETE is blocked on both tables. Retiring is a soft flag.
data/audio/ab/<sha256>.wav  content-addressed audio. Identical audio is stored once and
                            files are never overwritten.
data/snapshots/*.jsonl      exact training-set manifest of every run (reproducible)
data/exports/*.jsonl        full dataset export (`python scripts/train.py export`)
```

Inserts are idempotent (unique `uid`), so re-running a script never duplicates data. New training runs **read** the store and never modify existing samples.

## 7. Continued learning (retaining earlier behaviour)

1. **Cumulative data.** Every run trains on *all* active corrections (old and new), not just the latest batch.
2. **Warm start.** STT continues from the parent adapter. TTS continues from the parent weights, including previously learned symbols.
3. **Replay.** STT mixes in general-speech anchor clips with correct transcripts. TTS mixes in *self-distilled* anchors: the base voice reading general sentences.
4. **Stability controls.**
   - STT: the encoder is frozen, the adapters are low-rank, *Learning-without-Forgetting* distillation to the base model runs on replay clips, and the learning rate is halved for warm-started runs.
   - TTS: acoustic and duration modules are frozen, base-vocabulary embeddings are frozen, and the context layers use a low learning rate.
5. **Promotion gate.** A new version is evaluated against the active one on general speech *and* on every earlier correction set, both corrected and held-out. A set only fails the gate when its regression both exceeds the flat tolerance (0.02 WER / 0.03 CER) on the observed eval clips *and* survives a paired bootstrap over those clips — the 5th-percentile lower bound of the resampled regression must still exceed tolerance (`vaaksetu/learning.py:gate`, 300 resamples). This means a one-off unlucky eval clip can no longer flip a promotion decision on its own, while a real, consistent regression (like STT v004's Tamil WER jump from 50% to 60%) still fails easily. Otherwise the candidate stays unpromoted and can be inspected or force-promoted.
6. **Version history is kept, never rewritten.** Superseded experiments stay in the registry with a `round` tag such as `round1@recipe1` and a note:
   - `stt v001`/`v002`: first recipe, before LwF distillation and the `/` un-suppression;
   - `tts-ta v001`/`v002`: before the KL fix and the frozen duration predictor.
7. **Rollback.** `python scripts/train.py rollback stt v001`

`docs/RESULTS.md` demonstrates this with the original two rounds, plus a third added later:
- **Round 1:** names, Greek letters, currency.
- **Round 2:** dates, alphanumerics, units.
- **Round 3 (Tamil only):** a single real-world sentence (`vaaksetu/data/seed_catalog.py`,
  `TA["round3"]["fleet_alert"]`; trained via `scripts/round3_fleet_alert.py`) combining a
  hyphenated date, 24-hour time (a new category), a hyphenated vehicle registration, decimal-paise
  currency, and code-mixed English-in-Tamil technical terms (LPG, GPS, dashboard, fleet manager).
  The exact same sentence is used for training, testing, and the demo, so
  round3 is intentionally excluded from `tests/test_core.py::test_catalog_splits_are_disjoint`.

The report shows every earlier round's sets still evaluated after each new round's training, so a
regression in Tamil, English or Hindi from round1/round2 (or round3's own held-out audio) would be
caught by the promotion gate before the new version becomes active.

## 8. Model storage, versioning and reusability

```
models/registry.json          active versions, version metadata and promotion decisions
models/stt/v006/adapter/      adapter_model.safetensors + adapter_config.json (PEFT)
models/stt/v006/processor/    feature extractor + tokenizer
models/stt/v006/metadata.json parent, snapshot hash, hyperparameters, loss curve, parameter counts, gate
models/tts/ta/v005/           model.safetensors + config.json + vocab.json + tokenizer_config.json
                              + tokenization_vaaksetu.py (slot tokenizer, auto_map) + metadata.json
```

**Loading elsewhere** (only `transformers`, `peft` and `soundfile` needed; see `scripts/load_demo.py`):

```python
# STT
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel
base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo")
model = PeftModel.from_pretrained(base, "models/stt/v006/adapter")
proc = WhisperProcessor.from_pretrained("models/stt/v006/processor")

# TTS
from transformers import AutoTokenizer, VitsModel
tok = AutoTokenizer.from_pretrained("models/tts/ta/v005", trust_remote_code=True)
tts = VitsModel.from_pretrained("models/tts/ta/v005")
```

`python scripts/load_demo.py merge models/stt/v006 dist/whisper-merged` merges the LoRA into a plain Whisper checkpoint that needs no PEFT. The standalone loader applies the same symbol and token-budget settings used by the project.

## 8b. TTS number-reading generalisation (optional augmentation)

Round-trip CER on *unseen* numbers/dates does not reliably improve from a
handful of human-corrected examples (documented in RESULTS.md and section
10). `vaaksetu/tts/augment.py` adds an opt-in fix for English currency:
`python scripts/train.py augment-numbers --n 30` generates N synthetic
(written, spoken) pairs — e.g. `("₹4,250.", "four thousand two hundred and
fifty rupees")` — via a hand-verified English cardinal-number converter
(cross-checked against the seed catalogue's own hand-written phrasings in
`tests/test_core.py`), synthesises the target audio with the frozen base
voice (identical mechanism to the existing self-distilled anchors — no
inference-time rule is added), and stores them as corrections tagged
`batch="augment-numbers"`, `source="synthetic-numbers"` so they stay
distinguishable and reversible.

Hindi and Tamil are now covered too (`vaaksetu/numwords.py`: explicit 0-99
Hindi table, Tamil sandhi merging). They were cross-checked against every
hand-written number phrasing in the seed catalogue (all 18 alphanumeric
entries and the currency/unit entries match exactly), but they are still
machine-written: have a native speaker spot-check
`python scripts/train.py augment-numbers --lang ta` output (batch
`augment-numbers`, reversible) before trusting a promoted model.
`augment-numbers --lang <l> --kind mixed|currency --n N` covers currency,
counts, PIN/phone digit strings, percent, temperature and decimals.

**Measured result (24 held-out synthetic sentences per language, `scripts/eval_numbers.py`,
round-trip CER vs. base voice reading the spoken form; lower is better):**

| lang | base | previous active | new |
|---|---|---|---|
| en | 0.466 | v003 0.515 | v004 0.493 (active) |
| hi | 0.698 | v002 0.750 | v003 0.700 (active) |
| ta | 0.648 | v005 0.694 (selected during the benchmark) | v007 0.716 (failed the recorded gate) |

So the augmentation, with the text encoder only trained and the duration predictor frozen
(fine-tuning it degraded all speech, see `configs/tts.yaml`), does **not** yet beat the base
voice on unseen numbers. Whisper is also a weak judge for Tamil. The promoted versions are
no worse than base within noise (the gate guarantees no general regression); real gains need a
different mechanism (e.g. a phoneme-level front end or a decoder-side fine-tune), which is
future work. Do not claim number reading is solved.

Audio decoding: browser recordings arrive as WebM/Ogg. `vaaksetu/audio.py`
decodes them with soundfile, else ffmpeg (system `ffmpeg`, or the bundled
`imageio-ffmpeg`); no `ffprobe` is required.

## 8c. Number-reading experiments (English, trained from base, negative result)

`scripts/experiment_number_training.py` trains a variant with config overrides and scores
24 held-out number sentences (round-trip CER, base Whisper judge; base voice = 0.52) plus a
general-speech drift check (same sentences read by the new voice vs. the base voice).

| run | change | numbers CER | note |
|---|---|---|---|
| B | 512 sentences, text-encoder lr 2e-4 | 0.635 | worse than base |
| E | ~2,200 varied sentences, lr 2e-4, 8 slots/digit | 0.504 | only run better than base, but ordinary words garbled |
| F | E + duration predictor trained | 0.742 | much worse |
| G | lr 5e-5, 20 epochs | 0.526 | = base; general drift 0.47 |
| I | G + 444 general anchors | 0.565 | worse; general drift 0.46 |

Hindi and Tamil, same setup as run I-style (lr 5e-5, 8 slots, ~1,200 synthetic sentences, ~400
anchors, 15 epochs): Hindi numbers CER 0.709 vs base 0.673, general drift 0.51; Tamil 0.750 vs
base 0.742, general drift 0.39. Both worse than base on numbers and damaging general speech, so
neither was promoted.

Conclusion: with a 6-layer text encoder trained from a few thousand pairs, number reading and
general speech trade off - larger data or learning rate teaches some digits and damages normal
words, while the safe settings learn nothing new. The shipped recipe (lr 2e-5, gate) is
therefore kept. A real fix needs a different mechanism (e.g. decoder-side or full-model
fine-tuning on a large TTS corpus); it is not solved here.

## 8d. Alternative models benchmark (AI4Bharat Indic-Parler-TTS, IndicConformer)

Question: would a stronger, Indic-specific model remove the cap on reading numbers aloud and on
Tamil/Hindi STT? Everything below was run on this machine (RTX 3050, 4 GB) with the harnesses in
`scripts/bench_*.py`, `scripts/score_wavs.py` and `scripts/summarize_bench.py`; raw outputs are in
`results/bench/`. No text substitution or rule-based fix is used anywhere (context §18): the models
get the *written* text exactly as the current TTS does.

**Method.** Each TTS system synthesises the same held-out sentences; the unmodified base Whisper
judge transcribes them. `vs_text` = CER against the true spoken text. `vs_audio` = CER against the
judge's transcript of the target (spoken-form) audio; it is only meaningful for number sentences
(for general sentences written == spoken, so it is trivially ~0). Per-item CER is clipped at 1.0
because the judge occasionally hallucinates repetition loops; medians are in `summarize_bench.py`.

### TTS: Indic-Parler-TTS (938 M params) vs the MMS-VITS voices

Unseen number/currency/unit sentences (24 per language, mean CER vs spoken text, lower is better):

| lang | MMS base | MMS active (fine-tuned) | Indic-Parler |
|---|---|---|---|
| en | 0.457 | 0.592 (v004) | 0.573 |
| hi | 0.635 | 0.722 (v003) | 0.703 |
| ta | 0.662 | 0.729 (v005) | 0.742 |

General sentences (10 per language, CER vs the sentence, lower is better):

| lang | MMS base | MMS active | Indic-Parler |
|---|---|---|---|
| en | 0.053 | 0.053 | 0.000 |
| hi | 0.529 | 0.639 | 0.446 |
| ta | 0.619 | 0.479 | 0.717 |

Cost on this card: 116 s load, 1.8 GB VRAM after load, 11-16 s to synthesise about 2 s of audio
(roughly 5-7x slower than real time); MMS-VITS is near-instant.

**Verdict: hypothesis not supported.** Parler does not read written digits/₹/% better than MMS
(its transcripts show digits garbled even in English, where its ordinary sentences are perfect).
It is better on English and Hindi ordinary speech, worse than the fine-tuned Tamil voice, and far
too slow for the interactive correction loop. TTS stays on MMS-VITS; nothing was restructured.

### STT: Whisper large-v3-turbo (project, LoRA) baselines

Held-out sets, WER / CER (`scripts/bench_stt.py whisper VERSION`, 688 clips, 195 s, 0.28 s/clip,
2.5 GB peak VRAM). Train sets are in-distribution and not a fair comparison.

| set | lang | base WER/CER | v006 WER/CER |
|---|---|---|---|
| round1_test | en | 0.161 / 0.073 | 0.004 / 0.001 |
| round1_test | hi | 0.272 / 0.111 | 0.106 / 0.047 |
| round1_test | ta | 0.674 / 0.205 | 0.538 / 0.180 |
| round2_test | en | 0.378 / 0.200 | 0.106 / 0.033 |
| round2_test | hi | 0.470 / 0.259 | 0.292 / 0.103 |
| round2_test | ta | 0.840 / 0.364 | 0.451 / 0.204 |
| general | en | 0.000 / 0.000 | 0.000 / 0.000 |
| general | hi | 0.102 / 0.026 | 0.094 / 0.021 |
| general | ta | 0.636 / 0.200 | 0.636 / 0.200 |

Tamil is the weak language for every model measured.

### STT: ungated Indic Whisper fine-tunes (vasista22/whisper-{tamil,hindi}-medium)

Because IndicConformer is gated (below), the ungated community Whisper-medium fine-tunes were
run through the *same* `STTEngine` decoding (greedy, same language token, same clips, same metric)
via `scripts/bench_stt.py hfwhisper`. These are **off-the-shelf, with none of this project's
corrections** - compare them with the *base* column for "does a better starting point exist" and
with v006 only as a reference for what correction training achieves. WER / CER:

| set | lang | project base (turbo) | project v006 | Indic Whisper-medium |
|---|---|---|---|---|
| general (20 clips) | ta | 0.636 / 0.200 | 0.636 / 0.200 | **0.000 / 0.000** |
| round1_test (40) | ta | 0.674 / 0.205 | 0.538 / 0.180 | 0.225 / 0.145 |
| round2_test (24) | ta | 0.840 / 0.364 | **0.451 / 0.204** | 1.222 / 0.864 |
| general (20) | hi | 0.102 / 0.026 | 0.094 / 0.021 | 0.070 / 0.015 |
| round1_test (40) | hi | 0.272 / 0.111 | **0.106 / 0.047** | 0.164 / 0.089 |
| round2_test (24) | hi | 0.470 / 0.259 | **0.292 / 0.103** | 0.488 / 0.398 |

Cost: 0.65 s/clip (Tamil) and 0.63 s/clip (Hindi) vs 0.28 s/clip for turbo; peak VRAM 4.2 GB (Tamil)
and 3.9 GB (Hindi) at batch 16 on a 4 GB card - no headroom, so a smaller batch is needed in practice.

Reading:
- On **ordinary Tamil speech** the Indic fine-tune is far better than the turbo model (WER 0.64 → 0.00
  on 10 distinct sentences x 2 voices). This is the one clearly positive result of the whole benchmark.
- On the correction targets (dates, currency, codes) it writes numbers as *words*
  ("இருபது டிசம்பர் இரண்டாயிரத்து …" instead of `20/12/2024`), which scores badly against our digit
  targets; the trained v006 wins there. That is the behaviour correction-training exists to change,
  not a defect of the model, but it means the Indic model cannot simply replace v006 untrained.
- Hindi: slightly better on general speech, worse than v006 on corrections.
- **Caveats:** the clips are synthetic Edge-TTS audio; the general set is only 10 sentences per
  language; the checkpoints ship a 2023 generation config, so `bench_stt.py` sets the language/task
  tokens, `no_timestamps_token_id` and `use_cache=True` (decoding configuration only; an earlier
  run without the timestamp fix leaked a literal `<|notimestamps|>` into the text and was discarded).
- **Not done:** the correction-training recipe (LoRA + promotion gate) has not been applied on top
  of the Indic Tamil checkpoint. That is the experiment the numbers justify; it needs a memory
  check (medium + LoRA on 4 GB) and the normal gate, and is not claimed here.

### STT: IndicConformer - **not measured**

`ai4bharat/indic-conformer-600m-multilingual` and the per-language
`indicconformer_stt_{ta,hi}_hybrid_ctc_rnnt_large` checkpoints are gated: the model cards are
public but the weights return HTTP 403 until the account accepts the terms on Hugging Face.
`scripts/bench_conformer.py` is written (NeMo, same clips, same metric) but has never been run, so
no IndicConformer number is reported. English has no AI4Bharat checkpoint and stays on Whisper.

## 8e. Stress and robustness testing (synthetic degradations, real speech, edge cases, the app)

Goal: find where the system breaks, not to show it working. Everything is reproducible:
`scripts/fetch_fleurs.py` (real speech), `scripts/stress_stt.py`, `scripts/stress_tts.py`,
`scripts/stress_app.py`, `scripts/summarize_stress.py`, `tests/test_robustness.py` (31 tests; with
`tests/test_core.py` 49 pass); raw per-clip outputs are in `results/stress/` and the summary tables in
`results/stress/summary_{seed,real}.md`. Perturbations are applied to the audio only; decoding is
identical for every model and no text is rewritten (context §18). WER is corpus WER and can exceed 1.0
when a model hallucinates repetition loops; CER is the mean of per-item CER clipped at 1.0.

### STT under degradation, seed (synthetic-voice) test clips

84 held-out clips per language (round1_test + round2_test + general), WER; the other conditions
(noise 20 dB, slow 0.8x, clipped, padded with 3 s silence) are in the summary file.

| lang | model | clean | noise 10 dB | noise 5 dB | babble 10 dB | fast 1.25x | phone band | quiet -30 dB | reverb |
|---|---|---|---|---|---|---|---|---|---|
| en | base | 0.19 | 0.19 | 0.20 | 0.20 | 0.23 | 0.19 | 0.19 | 0.21 |
| en | v006 | 0.03 | 0.07 | 0.08 | 0.06 | 0.10 | 0.03 | 0.03 | 0.08 |
| hi | base | 0.29 | 0.31 | 0.35 | 0.32 | 0.55 | 0.28 | 0.28 | 0.37 |
| hi | v006 | 0.15 | 0.16 | 0.18 | 0.16 | 0.41 | 0.14 | 0.13 | 0.21 |
| ta | base | 0.72 | 0.80 | 0.98 | 1.08 | 1.84 | 1.80 | 1.53 | 2.13 |
| ta | v006 | 0.54 | 0.60 | 0.75 | 0.63 | 0.86 | 0.57 | 0.50 | 0.73 |

- v006 beats the base in every condition, and degrades gracefully (English stays 0.02-0.10).
- The **base Tamil model collapses** under phone-band, reverberant, fast or quiet audio (WER 1.5-2.1):
  repetition-loop hallucinations. v006 removes most of that (0.50-0.86). Hindi base also degrades on fast speech (0.55).
- The phone-band condition was first run without gain control before 8-bit quantisation and produced
  nonsense on quiet recordings; it was fixed (peak-normalise, quantise, restore) and every model re-run.

### STT on real human speech (Google FLEURS test split, CC-BY-4.0)

The same models on 60 real read-speech clips per language (`raw_transcription` as reference). **This is
the table that contradicts the synthetic one.** WER / CER:

| lang | model | clean | noise 10 dB | babble 10 dB | phone band | quiet -30 dB | reverb |
|---|---|---|---|---|---|---|---|
| en | base | 0.04 / 0.02 | 0.08 / 0.05 | 0.08 / 0.06 | 0.06 / 0.03 | 0.08 / 0.05 | 0.07 / 0.04 |
| en | v006 | 0.05 / 0.02 | 0.09 / 0.05 | 0.09 / 0.06 | 0.06 / 0.03 | 0.09 / 0.04 | 0.08 / 0.05 |
| hi | base | 0.31 / 0.11 | 0.51 / 0.20 | 0.40 / 0.16 | 0.34 / 0.12 | 0.32 / 0.11 | 0.41 / 0.19 |
| hi | v006 | 0.33 / 0.13 | 0.46 / 0.23 | 0.40 / 0.19 | 0.36 / 0.15 | 0.35 / 0.14 | 0.52 / 0.23 |
| hi | Indic Whisper-medium (untrained) | **0.10 / 0.04** | 0.18 / 0.10 | 0.14 / 0.07 | 0.12 / 0.06 | 0.11 / 0.04 | 0.19 / 0.11 |
| ta | base | 0.63 / 0.17 | 0.81 / 0.31 | 0.72 / 0.23 | 0.69 / 0.21 | 0.69 / 0.19 | 0.96 / 0.37 |
| ta | v006 | 0.86 / 0.41 | 1.00 / 0.57 | 1.00 / 0.51 | 0.86 / 0.39 | 0.92 / 0.44 | 1.04 / 0.68 |
| ta | Indic Whisper-medium (untrained) | **0.18 / 0.05** | 0.31 / 0.11 | 0.23 / 0.08 | 0.29 / 0.09 | 0.19 / 0.05 | 0.36 / 0.13 |

1. **In this benchmark, v006 scored worse than the untrained base on real Tamil** (clean WER 0.86
   vs 0.63, CER 0.41 vs 0.17), although it is much better on synthetic Tamil (0.54 vs 0.72). The
   correction training taught the decoder the synthetic voices' acoustics and lost robustness on real
   ones. The promotion gate evaluated only synthetic audio, so it could not see this. The gate now also
   checks each language on the real clips (`real_en/hi/ta`, `gate.max_real_wer_increase` 0.03, same paired
   bootstrap); `tests/test_robustness.py` replays these measured rows and confirms it would have rejected
   v006 Tamil. v006 itself was promoted before that check existed and is unchanged: nothing was rolled back,
   because the registry has one base and one adapter lineage for all languages (rolling back would also
   discard the English and Hindi corrections).
2. v006 is **not better than the base on real English or Hindi read speech** (0.05 vs 0.04; 0.33 vs 0.31)
   and is worse in Hindi reverb (0.52 vs 0.41). The FLEURS sentences contain none of the correction
   targets (₹ amounts, dates, codes), so this says the training did no harm to ordinary speech, not
   that the corrections do not work (they are measured in §8d and RESULTS.md on the correction sets).
3. The ungated **Indic Whisper-medium fine-tunes have 2.2-3.6x lower WER than the base on real Hindi and
   Tamil** in every condition measured (clean: 0.31 to 0.10 and 0.63 to 0.18; against v006 Tamil it is
   about 5x lower). English has no Indic checkpoint and the base is already good (0.04).
4. Limits: 60 clips per language with no confidence intervals; read speech of news-like sentences, not
   conversation; one speaker per clip; conditions are simulated, not recorded in rooms or over phones.

### TTS edge cases (150 cases = 25 inputs x 6 voices: base and active for en/hi/ta, GPU)

No crash, NaN, clipping (peak > 1) or hang in the final run (`results/stress/tts_edge.json`). Findings:
- **Defect found and fixed.** A 5,100-character input synthesised 333 s of audio (96 s of compute), and
  on the next voice ended in a CUDA out-of-memory error that left the process unusable (101 of 150 cases
  failed after it; kept as `tts_edge_before_length_cap.json`). The engine now refuses text over
  `inference.max_chars` (1,500) with a clear message; the app shows it; a unit test covers it. In the
  final run the refusals are exactly the cases above the limit (Tamil strings count 1,500+ characters
  sooner), and the next case synthesises normally.
- Text with nothing speakable (spaces, newlines, punctuation only, emoji, Arabic) returns 0.3 s of
  silence, and unsupported characters in a sentence are skipped, as designed; the app warns about them.
  English cannot read a bare digit or other scripts (the MMS English vocabulary), which is the known
  number-reading limit of §8b, not a new fault.
- Slowest accepted case: 1,450 characters of Hindi, 22 s on the GPU for about 119 s of audio.

### The app (`scripts/stress_app.py`, 59 cases, throw-away database)

Real speech in all three languages (CER thresholds), mp3 / ogg / flac / m4a / webm / opus, stereo and
44.1 kHz, None / silence / 0.05 s / NaN / corrupt / unknown version, wrong language, 100 s and 4.5 min
audio, > 5 min refusal, every TTS voice, empty / emoji / over-length text, compare tabs, save / duplicate /
re-correct / empty / silent corrections, retire and restore, rollback to a missing version, 8 concurrent
mixed requests, the training lock, and Gemma (all languages, empty and 4,000-character input).
**Final run: 59 cases, 0 failed** (`results/stress/app.json`; the Gemma 4,000-character case alone
takes about 4 minutes on the CPU). The first run had 3 flags, 2 of them real defects, both fixed:
(1) the silent-audio guard rejected genuinely quiet real recordings in the concurrency test (peak 0.002;
Whisper transcribes them fine), now `SILENCE_PEAK = 0.001`; (2) the unbounded TTS length above (that case now
expects, and gets, a clear refusal). The third flag was a test artifact (NaN written into a 16-bit WAV is not
NaN). The first run is kept as `results/stress/app_first_run.json`.

### Fixed earlier in this pass (unit tests in `tests/test_robustness.py`)

- The model registry lost updates when two handles wrote at once and raised `PermissionError` on
  Windows during concurrent `replace`: now file-locked with refresh-before-mutate.
- SQLite `database is locked` under concurrent writers: connections now wait (timeout 60 s).

### Open items checked

- "Hindi run segfaults at exit" (earlier note): **not reproducible** in the main environment. Hindi TTS + STT,
  every Hindi stress run, and the app all exit with code 0. The original run was not identified, so this is
  closed as "could not reproduce", not "fixed".
- Gradio UI: started the real app and drove its HTTP API (transcribe in three languages, base vs active
  compare, speak, empty / over-length / missing-audio errors, tables). Not a rendered-browser check: the
  Playwright tool failed to connect in this session.

### Not measured

No real telephone, room or microphone recordings; no conversational or spontaneous speech; no
multi-speaker diarisation; no accent/age breakdown; TTS naturalness (needs native listeners,
`docs/native_review_hi_ta.md`); no soak test beyond 8 concurrent requests.

## 8f. Experiment: the correction-training recipe on the Indic Tamil Whisper-medium

Question left open by §8d: does LoRA + the promotion gate, applied to the much better Indic Tamil
starting point, keep the corrections *and* the better base? `scripts/exp_indic_ta_lora.py` trains
the project's own recipe (same `train_stt`, same hyper-parameters, same replay and distillation) on
vasista22/whisper-tamil-medium using only the Tamil rows of the store (148 corrections + 20 anchors),
batch 4 x 2 accumulation steps to fit 4 GB (6 epochs, 324 steps, 80 minutes, 20.4 M trainable of
784 M parameters; the card sat at 3.95 GB). It then runs the project `gate()` against the active
turbo/v006 model on the Tamil seed eval sets. Nothing was registered or promoted: the live registry
has one base model for all languages, so using this model needs per-language bases (roadmap).

Tamil WER (CER, exact-term accuracy where the set has terms), synthetic held-out sets:

| set | turbo + v006 | Indic, untrained | Indic + LoRA (this experiment) |
|---|---|---|---|
| general | 0.636 (0.200) | 0.000 (0.000) | 0.034 (0.004) |
| round1_test | 0.538 (0.180), 65 % | 0.225 (0.145), 40 % | **0.047 (0.009), 100 %** |
| round2_test | 0.451 (0.204), 29 % | 1.215 (0.862), 0 % | **0.125 (0.033), 67 %** |
| round1_train / round2_train | 0.040 / 0.007 | 0.334 / 1.078 | 0.000 / 0.000 |

**Gate: PASS** (every set improved or unchanged; bootstrap 5th-percentile differences all below
tolerance).

Real human speech (Google FLEURS Tamil test split, 60 clips, clean, WER / CER):

| | WER | CER |
|---|---|---|
| project base (turbo) | 0.63 | 0.17 |
| v006 (turbo + LoRA) | 0.86 | 0.41 |
| Indic, untrained | **0.18** | **0.05** |
| Indic + LoRA | 0.25 | 0.10 |

Reading:
- The Indic model plus correction training beats the active Tamil path on every set we have,
  including real speech (0.25 vs 0.86 WER), and keeps the corrected terms.
- Correction training is **not free on real speech**: against the untrained Indic model WER rose
  0.18 to 0.25 and CER doubled. The synthetic gate cannot see this (it is one of the reasons the
  roadmap adds real speech to the gate). With only 60 clips and no confidence interval the size of
  the loss is uncertain. The LoRA model was scored on clean real speech only; the noisy/phone/reverb
  conditions of §8e were run for the untrained Indic model but not for this one.
- Caveats: Tamil seed test sentences share templates with the training sentences (held-out values,
  not held-out structure) and are synthetic voices; one run, one seed; the gate compares against the
  existing (weak) Tamil path, so passing it is a low bar.

## 8g. Fleet training and permissively licensed TTS experiments

The fleet STT training pool contains 128 clips covering 64 generated Tamil sentences and two voices. The Tamil FLEURS training split contributes 96 additional human-read clips. The original correction database and its audio are retained. The preparation command excludes held-out fleet text and existing FLEURS test transcripts. Clips longer than 28 seconds are time-compressed for training so Whisper sees the complete target. Full-audio inference and evaluation also support the app's quiet-point splits.

The reproduction run used Python 3.11, PyTorch 2.12 with CUDA 13, Transformers 5.16.1, and PEFT 0.21.0. The archive includes both FLEURS slices. Regenerating them with the fetch script also requires `pyarrow`.

```bash
python scripts/build_fleet_audio.py train --n 64 --voices ta-IN-PallaviNeural,ta-IN-ValluvarNeural
python scripts/fetch_fleurs.py 96 --split train --langs ta
python scripts/prepare_fleet_stt.py --real-train data/real_fleurs_train/manifest.jsonl
python scripts/train.py stt --epochs 1 --unbalanced
```

Indic Tiny TTS is a compact Matcha acoustic model with a Vocos vocoder. The upstream acoustic weights are CC BY 4.0, the vocoder is MIT, and the bundled upstream runtime includes its third-party notices. Tamil, Hindi, and English had independent runs. The untrained and fine-tuned checkpoints use the same direct written-character tokenizer. The acoustic encoder, duration predictor and token embeddings train against target mel spectrograms using monotonic alignment, prior likelihood and conditional flow matching. Conditioning embeddings, the flow decoder and the vocoder stay frozen. For symbols absent from the base character vocabulary, the tokenizer expands those characters to learned embedding slots. This step assigns token IDs and preserves the underlying input values.

The Tamil run used 339 pairs, including the fleet sentence's clauses, isolated fields, earlier corrections and replay data. It trained for 12 epochs with batch size 4, learning rates 0.003 for embeddings and 0.00012 for the other encoder parameters, and seed 42. The Hindi and English runs used five epochs each. The acoustic targets are saved beside their written and spoken forms. A supplied human recording takes precedence for human UI corrections. Other targets use the pinned upstream voice reading the corrected spoken form.

The optional Tamil pronunciation module is a bidirectional GRU encoder, a GRU decoder and learned attention over input characters. It finds written spans using their character classes. The mapping from each span to spoken Tamil resides in trained weights. The first run trained for 2,000 steps from the synthetic written-to-spoken pairs. The second initialized from those weights and added 900 steps with date-component and vehicle-character examples. The optimizer uses a 0.003 learning rate and batch size 64. Each benchmark keeps the complete held-out values out of training. The second run recognizes date components and vehicle characters by structure and passes them to the same learned model. The training CLI accepts additional corrected written-to-spoken field pairs and can resume from the previous pronunciation checkpoint.

The fleet-demo pronunciation checkpoint continued for 240 steps with `data/fleet/demo-pronunciation-corrections.jsonl`. The new rows teach the native Tamil digit names and the rupee-and-paise reading. The trainer retains the previous rows, samples the new rows explicitly, and stores the new weights and snapshot. The demo keeps the acoustic model fixed, synthesizes complete written fields within short phrases, and checks the saved WAV with a separate Tamil Whisper-medium recognizer. The verification script requires exact STT, all five spoken field values, all eight tracked terms, and at most 10% round-trip CER on the synthesized speech.

Upstream checkpoints and attribution. [Tamil](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-tamil) · [Hindi](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-hindi) · [English](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-english) · [FLEURS](https://huggingface.co/datasets/google/fleurs)

## 9. Adding new corrections later

```bash
python app/app.py                              # collect corrections in the browser, or
python scripts/train.py import my_fixes.jsonl  # bulk import (format in the script docstring)
python scripts/train.py status                 # what is stored / which versions exist
python scripts/train.py stt                    # train → evaluate → gate → promote
python scripts/train.py tts --lang ta
```

Each run creates the next version (`v003`, …) warm-started from the active one, trained on the cumulative data, snapshotted and gated.

## 10. Evaluation methodology

- **Seed data** (`vaaksetu/data/seed_catalog.py`, `scripts/build_seed_audio.py`): 372 sentences, rendered as 744 clips with two neural voices per language.
  - **Held-out** sets use different carrier sentences, and for rule-like categories different values (new amounts, dates and codes), so a retest is never the clip that was corrected.
  - The human corrector is simulated by the curated ground truth, so the run is reproducible. The app runs the identical loop with a real person.
- **STT metrics:** WER and CER after normalisation (case, punctuation and thousands separators ignored; symbols kept), plus **exact-term accuracy** (whether the required name, ₹ amount, date, code or symbol appears exactly).
- **TTS metric:** round-trip CER. The TTS output is transcribed by the **base** Whisper (independent of the STT adapters) and compared with the transcript of the target pronunciation; the general set is compared with the sentence itself. The report also lists the fraction of characters the tokenizer silently drops.
- **Limitations**
  - The seed recordings are synthetic (neural TTS voices), not field recordings.
  - Round-trip ASR is a proxy for listening tests.
  - TTS reading of *unseen* number values generalises only partially from a few examples. Symbols seen in training (α, ₹, °) transfer to new sentences much better.
  - STT v004 (round 2) was rejected by the gate. Round-1 held-out WER rose from 17.2% to 20.7%, almost entirely from Tamil (49.6% → 59.8%; Hindi 9.2% → 11.1%; English unchanged), while exact-term accuracy stayed at 81–82%.
  - Currency corrections make STT over-apply number formats: a PIN code came out as "₹6,000" with v003 and "6/04/2024" with v004. More varied number corrections (see `examples/new_corrections.jsonl`) are the remedy.
