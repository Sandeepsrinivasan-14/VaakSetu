# Roadmap: from "fixes what a human corrected" to a natural voice assistant

It separates what is **measured**, what is **possible on this laptop** (RTX 3050, 4 GB),
and what **needs more compute or data**. Nothing here is claimed as achieved unless a result file backs it.

## 0. How this compares with commercial voice assistants

Those products are not one model. They are a pipeline of large systems:

| Part | Commercial voice assistant | VaakSetu today |
|---|---|---|
| Ears (STT) | multi-billion-parameter model trained on millions of hours, robust to noise and accents | Whisper-large-v3-turbo (809 M) + small LoRA, tuned on ~1.2 k corrected clips |
| Brain | frontier LLM | Gemma 3n e2b, CPU, suggestions only |
| Mouth (TTS) | large neural codec / diffusion / LM voice, expressive, streaming, many speakers | MMS-VITS, one flat voice per language, CC-BY-NC |
| Conversation | streaming both ways, interruption, ~300 ms turn latency | none (click, record, click) |

On a 4 GB GPU the realistic target is **not** to train a commercial-class voice model from scratch. That needs thousands of GPU-hours and
tens of thousands of hours of speech. The realistic targets are:

1. **A strong, honest, correctable STT/TTS pair for Tamil / Hindi / English** that gets better from human corrections (what exists).
2. **Move the base models up the quality ladder** with better open checkpoints and real speech data (affordable: rented GPU, tens of dollars).
3. **Add a conversation layer** (VAD, streaming, a small LLM) so it *feels* like a voice assistant.
4. Training from scratch is a separate, funded project; this repo's data loop, gate and registry would carry over to it.

## 1. Where the quality limits actually are (from our own measurements)

* **STT, synthetic clips**: strong on corrected terms (v006 beats the base in every degradation tested), but this is
  the test the model was trained against.
* **STT, real human speech (measured, `docs/TECHNICAL.md` §8e)**: the picture reverses. On 60 FLEURS clips per language,
  v006 is on par with the base for English and Hindi, and **worse than the base for Tamil** (WER 0.86 vs 0.63). The
  promotion gate cannot see this because it only evaluates synthetic voices. The untrained Indic Whisper-medium models
  are 2.2-3.6x better than the base on real Hindi and Tamil (Tamil 0.18, Hindi 0.10 WER).
* **STT, Indic base plus our correction recipe (measured, §8f)**: passes the project gate with large gains
  (Tamil round-1 held-out WER 0.54 to 0.05) and reads real Tamil at 0.25 WER versus 0.86 for the active model, but
  loses some of the untrained model's real-speech accuracy (0.18 to 0.25). Correction training has a measurable cost
  on real audio.
* **TTS**: MMS-VITS reads *words* fine, but the text encoder cannot be taught to read *unseen numbers* from a few hundred pairs
  (three negative experiments, §8b / §8c). Indic-Parler-TTS did not beat it on numbers either and is 5-7x slower than real time (§8d).
* **Judge weakness**: our TTS metric uses Whisper round trips. It cannot hear prosody, naturalness or accent. Only people can.

## 2. STT: ordered steps

| # | Step | Where it runs | Why it helps | Status |
|---|---|---|---|---|
| S0 | **Put real speech into the promotion gate** (a held-out FLEURS-style set per language; reject a version that regresses it) | laptop | the active Tamil model regressed on real speech and the synthetic gate passed it | **done**: `learning.cycle_stt` now checks `real_en/hi/ta` (tolerance `gate.max_real_wer_increase` 0.03, same bootstrap rule); replaying the measured rows, it rejects v006 Tamil (0.86 vs 0.63). It protects *future* versions; the active v006 was promoted before this check existed and is unchanged. If `data/real_fleurs` is missing the check logs a loud warning and is skipped. |
| S1 | Real-speech test set per language (FLEURS now; add Common Voice, Kathbath, IndicVoices once terms are accepted) | laptop | stops us tuning to synthetic voices | FLEURS done (`scripts/fetch_fleurs.py`) |
| S2 | Degradation suite (noise, phone, reverb, speed, clipping, quiet) | laptop | finds fragile conditions | done (`scripts/stress_stt.py`) |
| S3 | **Per-language base models**: Indic Whisper-medium for Hindi and Tamil, turbo for English; registry keyed per language; load a language's model on demand (two medium models plus turbo do not fit in 4 GB together) | laptop | measured: 2.2-3.6x lower WER on real Hindi/Tamil | numbers in; architecture change not started, needs approval because it changes the live registry |
| S3b | Real speech in the *training* mix (FLEURS train split, CC-BY) so correction training stops costing real-speech accuracy | laptop | §8f: LoRA on synthetic corrections raised real Tamil WER 0.18 to 0.25 | to do |
| S4 | Add noise/channel augmentation to training (already speed + gain + Gaussian noise; add babble, phone band, reverb) | laptop | robustness | to do (config change, then gate) |
| S5 | Train on **real** corrected speech: every real correction the app collects. 5 k+ hours is not needed; 20-50 h of varied real Tamil already moves WER a lot | laptop LoRA / rented GPU for full fine-tune | the real fix for Tamil | needs data collection |
| S6 | Full decoder (or encoder+decoder) fine-tune on a rented 24 GB GPU, then distil/LoRA back to the laptop model | cloud, ~US$20-60 | LoRA r=32 on the decoder cannot fix acoustic errors in the encoder | plan |
| S7 | Faster serving: faster-whisper / CTranslate2 int8, Silero VAD, chunked streaming | laptop | latency (needed for conversation) | plan |
| S8 | Inverse text normalisation (numbers, dates, ₹) taught through training data, never by runtime rules (context.md section 18) | data | formats | partially done; over-application seen in v003/v004 |
| S9 | IndicConformer 600 M (AI4Bharat, trained on IndicVoices) as an alternative base | needs the Hugging Face terms accepted | likely better Indic acoustics than Whisper | blocked, see section 6 |

## 3. TTS: ordered steps

| # | Step | Notes |
|---|---|---|
| T1 | Native-speaker listening review (`docs/native_review_hi_ta.md`) | the only valid naturalness and number-reading judge; blocks every TTS claim |
| T2 | Keep MMS-VITS as the shipping engine; keep the correction loop for pronunciations | measured: Parler is slower and not better on numbers |
| T3 | Try **IndicF5** (AI4Bharat, flow-matching, zero-shot voice cloning, Hindi/Tamil/English) | the most promising naturalness upgrade; gated, needs terms accepted; likely needs CPU offload or int8 on 4 GB |
| T4 | Train a new VITS/StyleTTS-class voice **from a clean single-speaker corpus** (10-30 h per language, licensed for commercial use) on a rented GPU | fixes the flat-voice and CC-BY-NC licence at once; Rasa / IndicTTS / Common Voice are candidates |
| T5 | Number reading by data: millions of (digits to spoken words) pairs in the training corpus of a model trained from scratch, not 300 pairs fine-tuned into a frozen model | this is why three fine-tuning experiments failed |
| T6 | Streaming synthesis, sentence by sentence | needed for conversation |

## 4. The conversation layer (hands-free use)

1. Voice activity detection (Silero) so the user does not click.
2. Streaming STT (faster-whisper with partial results).
3. A better local LLM for replies (Gemma 3n e2b is for corrections; a 4-8 B model quantised, or a cloud API if allowed, for answers).
4. Sentence-level streaming TTS; barge-in (user can interrupt).
5. Target latency under 1.5 s from end of speech to first audio; measure it.

## 5. Experiment queue run through the promotion gate

* E1 (**done**, `scripts/exp_indic_ta_lora.py`, TECHNICAL §8f): LoRA on vasista22 Tamil Whisper-medium with the same data
  and the project gate. Gate passed; fits on 4 GB (3.95 GB peak) but takes 80 minutes for 324 steps; not promoted.
* E1b: the same for Hindi; and repeat E1 with real speech in the training mix (S3b) to see whether the real-speech cost goes away.
* E2: noise/channel augmentation on top of the current recipe (S4).
* E3: real-speech fine-tune once real corrections exist (S5).
Each result is recorded in `docs/TECHNICAL.md` whether it wins or not.

## 6. Open items that need a person

* Accept terms on Hugging Face (logged in as the account that owns the token) for:
  `ai4bharat/indic-conformer-600m-multilingual`, `ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large`,
  `ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large`, `ai4bharat/IndicF5`, `ai4bharat/Kathbath`,
  `ai4bharat/IndicVoices`, `ai4bharat/Rasa`. All returned 403 when checked.
* Arrange native Tamil and Hindi speakers for `docs/native_review_hi_ta.md`.
* Decide on a budget for rented GPU time (S6, T4).
* Record or collect real speech (consent, varied speakers, devices, rooms).

## 7. Rough effort (honest estimate)

| Goal | Laptop only | With a rented GPU |
|---|---|---|
| Robust, correctable STT with better Tamil | weeks of corrections plus S3-S5 | days |
| Natural-sounding Tamil/Hindi/English TTS | not reachable with MMS-VITS | 1-2 weeks including data cleaning (T3/T4) |
| Hands-free voice assistant (VAD, streaming, LLM) | feasible, 1-2 weeks | same |
| Commercial-class voice from scratch | not feasible | a funded multi-month research project |
