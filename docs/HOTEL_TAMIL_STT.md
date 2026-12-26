# Tamil hotel paragraph: speech-to-text result (26 Dec 2026)

Speech-to-text training and testing on a Tamil hotel-booking paragraph. Voice (TTS) side: [HOTEL_TAMIL_TTS.md](HOTEL_TAMIL_TTS.md).

## What the app does now

Tamil audio is transcribed by a Tamil-specific Whisper-medium (`vasista22/whisper-tamil-medium`) with a project
LoRA, registered as `stt-ta v001`. English and Hindi stay on the shared turbo model (`stt v008`).

- Turn the Tamil route off: `python scripts/train.py rollback stt-ta base`
- Undo v008: `python scripts/train.py rollback stt v007`
- A full training cycle was run as a check (`stt-ta v002`): it passed its gate and was not promoted; v001 is the hard-tested one.
- Train the next Tamil version from new corrections: `python scripts/train.py stt-ta` (or **stt-ta** in the app's Train tab)

## Results through the app's own code path

Word error rate (WER, lower is better). "Fields" are the dates, codes, amounts and names that must come out exactly.
All hotel audio is synthetic (Edge TTS); the test voices were not used in hotel training.

| Test | Clips | WER | Fields right | Whole clips exact |
|---|---:|---:|---:|---:|
| Paragraph, clean | 30 | 0.0% | 78/78 | 30 |
| Paragraph, noise (10 dB) / phone line / room echo | 30 each | 0.0% | 78/78 | 30 |
| Same sentences, new values (set 1) | 18 | 5.6% | 36/36 | 12 |
| Same sentences, new values (set 2, built after set 1 was seen) | 54 | 2.4% | 141/149 | 45 |
| A different voice engine (the project's own TTS) | 20 | 4.6% | 48/52 | 12 |
| Real human Tamil, unrelated to hotels (FLEURS) | 60 | 23.7% | - | 3 |

Harder conditions (`results/hotel_tamil_stt/stress_indic_hotel2.json`): speech-level noise (0 dB) 76/78 fields,
echo plus noise 74/78, 25% faster speech 77/78. New values degrade more than the paragraph: fast speech 24/36,
echo 27/36.

## Before and after (clean)

| Model | Paragraph WER | New values, set 1 (fields) | Real human Tamil WER |
|---|---:|---:|---:|
| v007 (live before this work) | 77% | - | not re-measured |
| v008 (turbo, retrained) | 2.9% | 13/36 | 67% |
| Tamil base + LoRA, round 1 | 0.0% | 23/36 | 22% |
| **Tamil base + LoRA, round 2 (live)** | 0.0% | 36/36 | 23% |
| Tamil base + LoRA, round 3 (rejected) | 0.0% | 30/36 | 25% |

Round 2 passed the project's promotion gate against v008 on the Tamil sets and on real speech
(`results/hotel_tamil_stt/gate_indic_hotel2.json`).

## Earlier fleet-alert sentence (checked because the route serves all Tamil)

App-style chunking, clean audio; whole-sentence exact matches and mean WER
(`python scripts/eval_fleet_stt.py indic_hotel2,v008,v007 --conds clean --full-audio`).

| Model | Required sentence, 24 clips | 40 variants, 160 clips |
|---|---:|---:|
| v007 | 2/24, 14.2% | 0/160, 26.8% |
| v008 | 2/24, 11.6% | 0/160, 22.8% |
| **Tamil route (live)** | 18/24, 0.8% | 6/160, 6.1% |

## Read this before the demo

- **The paragraph itself was trained on.** 0% on it shows the model learned it, not that it would do as well on
  other text. The new-value and real-speech rows are the honest measure of generalisation.
- **No human has read the paragraph into it.** Record one real reading and check it before the demo.
- **The untrained Tamil base is better on general real speech** (18.5% WER on the same 60 clips, measured earlier)
  than the trained one (23.7%). The add-on trades some general accuracy for the demo conventions.
- **One older test set got worse than round 1** (`round2_test`: 35% vs 18%). It writes dates as `05/09/2025` and
  vehicle numbers without hyphens; the hotel paragraph writes `10-12-2026` and `TN-39-AB-5678`. The model now
  follows the hotel style. It is still better than v008 there (40%).
- **Long digit strings can lose digits**, especially with numbers not in the paragraph.
- **Noise with no speech produces invented words.** Fully silent audio is rejected by the app.
- **Speed (RTX 3050, 4 GB):** the first Tamil transcription takes about 45 s while the model loads; afterwards the
  2-minute paragraph takes 15-20 s and a short clip 4-5 s. Click through one transcription before presenting.
- The route needs the Tamil base model on disk or from Hugging Face; the adapter file is not stored in git.

## How it was trained

| Step | Script | Notes |
|---|---|---|
| Hotel clips (150 train, 30 test, 18 new-value) | `scripts/hotel_tamil_stt.py` | 150 training corrections are in the database (batch `hotel-train`) |
| v008 | `scripts/train.py stt --epochs 2 --unbalanced` | promoted by the gate |
| Round 1 | `scripts/exp_indic_hotel.py 5` | Tamil corrections |
| Round 2 data | `scripts/build_hotel_round2.py` | 405 random-value clips; no test value is in it |
| Round 2 | `scripts/exp_indic_hotel.py 3 round2` | plus about 300 more real Tamil clips, noise/echo/phone augmentation |
| Hard tests | `scripts/stress_hotel_stt.py`, `scripts/gate_tamil_candidate.py` | |
