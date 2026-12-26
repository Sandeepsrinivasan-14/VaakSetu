# VaakSetu – Before / After Results

## Tamil route and hotel paragraph (26 December 2026)

Active models changed after the sections below were written: `stt v008` (English, Hindi), `stt-ta v001` (Tamil),
`pronunciation-v002`. See [HOTEL_TAMIL_STT.md](HOTEL_TAMIL_STT.md) and [HOTEL_TAMIL_TTS.md](HOTEL_TAMIL_TTS.md).

## Tamil fleet alert

**The fixed automated demo passed.** Whisper base matched 0/2 synthetic fixtures and the active `v007` matched 2/2 verbatim. With the same Indic Tiny acoustic model and phrase boundaries, the independently transcribed TTS audio improved from 4/5 to **5/5 numeric fields**, retained **8/8 technical terms**, and reduced round-trip CER from **10.5% to 4.3%**. The changed component was the neural Tamil pronunciation checkpoint, continued for 240 steps using explicitly reviewed registration-digit and currency targets. The two audio files and recorded checks are under `results/fleet/fleet-demo/`. [Run the demo](DEMO.md#verified-demo-run).

The pass applies to the fleet sample and the fixed synthetic recordings. The broader and human-speech benchmarks below describe separate conditions. The fleet sample itself has no human recording result.

The fleet alert is part of the training and evaluation for both modalities. The original STT benchmark uses four synthetic clips of that exact text. In the expanded benchmark the text stays the same for 24 clips from eight synthetic voices at three speeds. A separate 160-clip synthetic set uses 40 held-out alerts with new values. WER and CER are lower-is-better measures.

| STT pair | Evaluation | Before | After |
|---|---|---:|---:|
| Whisper base → v006 | Original four clips, exact matches | 0/4 | 4/4 |
| Whisper base → v006 | Expanded clean single-window test, exact matches | 0/24 | 15/24 |
| Whisper base → v006 | Expanded clean single-window test, mean WER | 184.3% | 8.5% |
| Whisper base → v006 | Held-out variants, mean WER | 162.2% | 40.9% |
| Whisper base → v006 | Tamil FLEURS test, WER | 63% | 86% |

On the 24 clean clips, v006 reproduced the written date, first time, vehicle registration and amount in all 24. It reproduced the final `18:00` in 17. Its held-out variant outputs scored zero exact sentences and zero correct dates, vehicle registrations or amounts. The single-window test includes clips above Whisper's 30-second input window. The full-audio test uses the same quiet-point splits as the app. A human reading of this exact sentence is unavailable.

The promoted `v007` continued from `v006` with 661 correction/training samples and 60 source replay anchors. It retained all four original exact-sentence matches and improved WER on the 60 real Tamil FLEURS test clips by **16.9 percentage points**. Held-out fleet mean WER improved from **40.9% to 19.1%**. Whole-sentence exact matches rose from 0/160 to 2/160. Dates rose from 0/160 to 35/160, vehicle registrations from 0/160 to 32/160, amounts from 0/160 to 36/160, and technical-term hits from 7/160 to 93/160. On the broader exact-sentence single-window test the candidate dropped from 15/24 to 12/24 exact matches. The separate full-audio and time-stretched evaluations measure what happens when the entire recording reaches Whisper. The full promotion record is `results/fleet/gate_stt_v007.json`.

With pitch-preserving time-stretch applied identically before decoding, the 24 fleet-sentence clips scored 0/24 exact for Whisper base, 18/24 for `v006`, and 7/24 for `v007`. The trained mean WERs were 1.1% and 2.4%. App-style chunking scored 0/24 for base and 4/24 for `v006`. The evaluation records specify which preprocessing was used.

| Tamil TTS system | Fleet sentence round-trip CER | Four held-out alerts, mean CER |
|---|---:|---:|
| MMS base | 41.3% | 54.3% |
| MMS v005 | 73.1% | — |
| MMS v007, rejected | 41.5% | — |
| Indic Tiny before training, direct tokenizer | 71.4% | 48.6% |
| Indic Tiny after acoustic training, same direct tokenizer | 42.7% | 52.5% |

The acoustic fine-tune improved the fleet sentence under the same tokenizer and judge. Its held-out mean CER increased and its required pronunciation fields still contain errors. Whisper's output can also use a different representation for the same spoken value, so per-field CER is an intelligibility proxy. The reference, actual transcripts and isolated readings are retained in `results/fleet/`. The WAVs under `results/fleet/tts_wavs/` support direct listening. The new candidate's technical recipe and licenses are in [Technical documentation](TECHNICAL.md#8g-fleet-training-and-permissively-licensed-tts-experiments).

The first Tamil neural pronunciation run produced the exact supervised spoken text for all five fields of the fleet sentence. The next run warm-started from that model and added training examples for date components and registration characters. It retained all five fleet pronunciations and matched 160 of 178 held-out fields, up from 113. Complete held-out values are excluded from training. Date and registration components are shared between training and evaluation.

| Pronunciation text before synthesis | First run | Continued run |
|---|---:|---:|
| Fleet sentence fields | 5/5 | 5/5 |
| Held-out dates | 23/39 | 32/39 |
| Held-out times | 52/59 | 50/59 |
| Held-out vehicle registrations | 0/40 | 40/40 |
| Held-out amounts | 38/40 | 38/40 |

Those scores measure the pronunciation model's text output. The acoustic model and its round-trip transcripts are measured separately.

Applying the first neural pronunciation model to both acoustic checkpoints gave **42.1% CER before** and **42.3% CER after** on the fleet sentence, measured on CPU with the same independent Whisper judge. The after waveform's isolated readings still had errors. Round-trip CER was 0.64 for the date, 0.12 for the first time, 0.97 for the registration, 0.59 for the amount, and 0.54 for the second time. The direct tokenizer experiment and the pronunciation-assisted experiment use different frontends.

A follow-up acoustic run used 225 training pairs, including eight local reference recordings of the fleet clauses and fields, and held the second pronunciation checkpoint fixed. It improved isolated date CER from 0.64 to 0.18 and the first time from 0.59 to 0.18. Whole-sentence CER regressed from 46.1% to 80.0%. The checkpoints and audio are saved as experimental evidence. The later verified demo above uses the improved pronunciation checkpoint on the baseline acoustic model.

The companion English and Hindi Indic Tiny checks used one held-out example per category. English date CER went from 54.3% to 40.0%, alphanumeric from 41.8% to 38.8%, and units from 40.4% to 30.8%. The English general sentence remained at 0%. Hindi improved on the sampled Greek symbol, currency amount, alphanumeric code and unit. Its date output had a repetition failure, and the general sentence rose from 7.7% to 11.5% CER. The raw transcripts are in `results/fleet/review_tiny-en-corrections.json` and `results/fleet/review_tiny-hi-corrections.json`.

_Generated by `scripts/make_report.py` from `results/*.json` (produced by `scripts/run_pipeline.py`)._

## Speech-to-Text (Whisper large-v3-turbo + LoRA)

Evaluation: 684 clips, two voices per language. Lower WER is better; *exact-term* = the target term (name, ₹ amount, date, code, symbol) appears exactly as required.

- **round1**: 216 utterances reviewed, 200 corrected → trained **v003** (parent base, 490s) → promoted
- **round2**: 216 utterances reviewed, 184 corrected → trained **v004** (parent v003, 1004s) → NOT promoted

### All languages

| Evaluation set | base WER | v003 WER | v004 WER | v005 WER | base exact-term | v003 exact-term | v004 exact-term | v005 exact-term |
|---|---|---|---|---|---|---|---|---|
| Round-1 corrected utterances | 44.8% | 1.5% | 0.6% | 0.6% | 18.5% | 97.7% | 99.1% | 99.1% |
| Round-1 held-out | 34.2% | 17.2% | 20.7% | 20.8% | 21.7% | 82.5% | 80.8% | 81.7% |
| Round-2 corrected utterances | 52.4% | 55.9% | 0.2% | 0.8% | 21.8% | 20.8% | 99.5% | 97.7% |
| Round-2 held-out | 54.5% | 53.7% | 28.1% | 26.4% | 22.2% | 16.7% | 37.5% | 48.6% |
| General speech (regression) | 19.8% | 17.6% | 17.9% | 17.6% | – | – | – | – |

### Tamil

| Evaluation set | base WER | v003 WER | v004 WER | v005 WER | base exact-term | v003 exact-term | v004 exact-term | v005 exact-term |
|---|---|---|---|---|---|---|---|---|
| Round-1 corrected utterances | 92.0% | 5.5% | 2.1% | 2.1% | 1.4% | 93.1% | 97.2% | 97.2% |
| Round-1 held-out | 66.1% | 49.6% | 59.8% | 61.4% | 5.0% | 60.0% | 60.0% | 60.0% |
| Round-2 corrected utterances | 88.5% | 90.6% | 0.5% | 2.1% | 1.4% | 1.4% | 98.6% | 93.1% |
| Round-2 held-out | 84.7% | 77.1% | 47.2% | 43.8% | 16.7% | 12.5% | 12.5% | 33.3% |
| General speech (regression) | 64.8% | 61.4% | 61.4% | 56.8% | – | – | – | – |

| Category (held-out + corrected) | base exact-term | v003 exact-term | v004 exact-term | v005 exact-term |
|---|---|---|---|---|
| name | 6.0% | 88.0% | 88.0% | 90.0% |
| greek | 0.0% | 80.0% | 86.7% | 83.3% |
| currency | 0.0% | 71.9% | 75.0% | 75.0% |
| date | 0.0% | 0.0% | 75.0% | 71.9% |
| alnum | 15.6% | 12.5% | 78.1% | 81.3% |
| unit | 0.0% | 0.0% | 78.1% | 81.3% |

### Hindi

| Evaluation set | base WER | v003 WER | v004 WER | v005 WER | base exact-term | v003 exact-term | v004 exact-term | v005 exact-term |
|---|---|---|---|---|---|---|---|---|
| Round-1 corrected utterances | 36.1% | 0.2% | 0.2% | 0.2% | 25.0% | 100.0% | 100.0% | 100.0% |
| Round-1 held-out | 27.2% | 9.2% | 11.1% | 10.3% | 30.0% | 87.5% | 82.5% | 85.0% |
| Round-2 corrected utterances | 47.0% | 55.0% | 0.2% | 0.4% | 22.2% | 19.4% | 100.0% | 100.0% |
| Round-2 held-out | 46.4% | 48.2% | 25.0% | 24.4% | 29.2% | 20.8% | 50.0% | 62.5% |
| General speech (regression) | 11.7% | 7.8% | 8.6% | 10.9% | – | – | – | – |

| Category (held-out + corrected) | base exact-term | v003 exact-term | v004 exact-term | v005 exact-term |
|---|---|---|---|---|
| name | 60.0% | 100.0% | 100.0% | 100.0% |
| greek | 0.0% | 93.3% | 100.0% | 100.0% |
| currency | 0.0% | 90.6% | 78.1% | 81.2% |
| date | 0.0% | 0.0% | 75.0% | 75.0% |
| alnum | 71.9% | 59.4% | 87.5% | 96.9% |
| unit | 0.0% | 0.0% | 100.0% | 100.0% |

### English (Indian)

| Evaluation set | base WER | v003 WER | v004 WER | v005 WER | base exact-term | v003 exact-term | v004 exact-term | v005 exact-term |
|---|---|---|---|---|---|---|---|---|
| Round-1 corrected utterances | 21.1% | 0.0% | 0.0% | 0.0% | 29.2% | 100.0% | 100.0% | 100.0% |
| Round-1 held-out | 16.4% | 0.4% | 0.0% | 0.0% | 30.0% | 100.0% | 100.0% | 100.0% |
| Round-2 corrected utterances | 26.4% | 26.6% | 0.0% | 0.0% | 41.7% | 41.7% | 100.0% | 100.0% |
| Round-2 held-out | 37.8% | 40.0% | 15.6% | 14.4% | 20.8% | 16.7% | 50.0% | 50.0% |
| General speech (regression) | 0.0% | 0.0% | 0.0% | 0.0% | – | – | – | – |

| Category (held-out + corrected) | base exact-term | v003 exact-term | v004 exact-term | v005 exact-term |
|---|---|---|---|---|
| name | 66.0% | 100.0% | 100.0% | 100.0% |
| greek | 0.0% | 100.0% | 100.0% | 100.0% |
| currency | 0.0% | 100.0% | 100.0% | 100.0% |
| date | 0.0% | 0.0% | 75.0% | 75.0% |
| alnum | 78.1% | 75.0% | 87.5% | 87.5% |
| unit | 31.2% | 31.2% | 100.0% | 100.0% |

### Examples (held-out sentences, unseen voice)

- **Tamil / name** — target: `கடந்த வாரம் எல்லோரும் ஸ்ரீநிவாசன் பற்றி பேசினார்கள்.`
  - base: `கழந்த வாரம் எல்லோரும் சரினிவாசன் பற்றி பேசினார்கள்`
  - v003: `கடந்தவாரம் எல்லோரும் ஸ்ரீநிவாசன் பற்றி பேசினார்கள்.`
  - v004: `கடந்தப்பு எல்லோரும் ஸ்ரீநிவாசன் பற்றி பேசினார்கள்.`
  - v005: `கடந்தவாரம் எல்லோரும் ஸ்ரீநிவாசன் பற்றி பேசினார்கள்.`
- **Tamil / name** — target: `கடந்த வாரம் எல்லோரும் ஐஸ்வர்யா பற்றி பேசினார்கள்.`
  - base: `கணந்த வாரம் எல்லோரும் ஐச்வரியா பற்றித் பேசினார்கள்`
  - v003: `கடந்தவாரம் எல்லோரும் ஐஸ்வர்யா பற்றி பேசினார்கள்.`
  - v004: `கடந்தவாரம் எல்லோரும் ஐஸ்வர்யா பற்றி பேசினார்கள்.`
  - v005: `கடந்தவாரம் எல்லோரும் ஐஸ்வர்யா பற்றி பேசினார்கள்.`
- **Tamil / greek** — target: `தேர்வுக்கு முன் மாணவர்கள் α கதிர்கள் பற்றி படிக்க வேண்டும்.`
  - base: `தேர்வக்கும் முன் மானவர்கள் ஆல்பா கதரிகள் பத்றிப்படிக்க வேண்டும்`
  - v003: `தேர்வக்கும் மானவர்கள் α கதிர்கள் பற்றி படிக்க வேண்டும்`
  - v004: `தேர்வக்கும் மானவர்கள் α கதிர்கள் பற்றி படிக்க வேண்டும்.`
  - v005: `தேர்வக்கும் மானவர்கள் α கதிர்கள் பற்றி படிக்க வேண்டும்.`
- **Tamil / greek** — target: `தேர்வுக்கு முன் மாணவர்கள் β சிதைவு பற்றி படிக்க வேண்டும்.`
  - base: `தேருவுக்கு முன் மானவர்கள் βீட்டா சிதைவு பற்றி படிக்க வேண்டும்`
  - v003: `தேருவக்கு முன் மானவர்கள β சிதைவு பற்றி படிக்க வேண்டும்.`
  - v004: `தேருவக்கும் மானவர்கள் β சிதைவு பற்றி படிக்க வேண்டும்.`
  - v005: `தேருவுக்கும் 15% β சிதைவு பற்றி படிக்க வேண்டும்.`
- **Tamil / unit** — target: `திரையில் இப்போது 42°C காட்டப்படுகிறது.`
  - base: `திரையில் இப்போது 42டிகரி செல்சியஸ் காட்டப்படுகிறது`
  - v003: `திரையில் இப்போது ₹4,200 செல்சியஸ் காட்டப்படிக்கிறது.`
  - v004: `திரையில் இப்போது 42°C காட்டப்பட்டது.`
  - v005: `திரையில் இப்போது 42°C காட்டப்பட்டது.`
- **Tamil / unit** — target: `திரையில் இப்போது 80% காட்டப்படுகிறது.`
  - base: `திரையல் இப்போது 80 சதுவீதன் காட்டப்படுகரது`
  - v003: `திரையில் இப்போது 80 சதுவிதன் காட்டப்படிக்கிறது.`
  - v004: `திரையில் இப்போது 80% காட்டப்பட்டது.`
  - v005: `திரையில் இப்போது 80% காட்டப்பட்டுக்கிறது.`
- **Hindi / name** — target: `पिछले हफ़्ते सब लोग सुंदरमूर्ति के बारे में बात कर रहे थे।`
  - base: `पिछले हफ़ते सब लोग सुन्दर मूर्ती के बारे में बात कर रहे थे।`
  - v003: `पिछले हफते सब लोग सुंदरमूर्ति के बारे में बात कर रहे थे।`
  - v004: `पिछले हफ़ते सब लोग सुंदरमूर्ति के बारे में बात कर रहे थे।`
  - v005: `पिछले हफ़ते सब लोग सुंदरमूर्ति के बारे में बात कर रहे थे।`
- **Hindi / name** — target: `क्या आप ऐश्वर्या का विवरण देख सकते हैं?`
  - base: `क्या आप एश्वर्या का विवर्ण देख सकते हैं?`
  - v003: `क्या आप ऐश्वर्या का विवर्ण देख सकते हैं।`
  - v004: `क्या आप ऐश्वर्या का विवर्ण देख सकते हैं।`
  - v005: `क्या आप ऐश्वर्या का विवर्ण देख सकते हैं।`
- **Hindi / greek** — target: `परीक्षा से पहले छात्रों को α कण समझना चाहिए।`
  - base: `परीक्षा से पहले छात्रों को अलफा कंड समझना चाहिए।`
  - v003: `परीक्षा से पहले छात्रों को α कण समझना चाहिए।`
  - v004: `परीक्षा से पहले छात्रों को α कण समझना चाहिए।`
  - v005: `परीक्षा से पहले छात्रों को α कण समझना चाहिए।`
- **Hindi / greek** — target: `परीक्षा से पहले छात्रों को β क्षय समझना चाहिए।`
  - base: `परीक्षा से पहले छात्रों को बीटाक्षय समझना चाहिए।`
  - v003: `परीक्षा से पहले छात्रों को β समझना चाहिए।`
  - v004: `परीक्षा से पहले छात्रों को β क्षय समझना चाहिए।`
  - v005: `परीक्षा से पहले छात्रों को β क्षय समझना चाहिए।`
- **Hindi / currency** — target: `कुल बिल ₹3,000 का आया।`
  - base: `कुल बिल तीन हजार रुपए का आया`
  - v003: `कुल बिल ₹3,000 का आया।`
  - v004: `कुल बिल ₹3,000 का आया।`
  - v005: `कुल बिल ₹3,000 का आया।`
- **Hindi / alnum** — target: `पार्सल पर MH12KT5678 लिखा था।`
  - base: `पार्सल पर एम 812 के T5678 लिखा था।`
  - v003: `पार्सल पर AIMH1,2KT5,6,7,8 लिखा था।`
  - v004: `पार्सल पर AEM812KT5678 लिखा था।`
  - v005: `पार्सल पर AIMH12KT5678 लिखा था।`
- **English (Indian) / name** — target: `Everyone was talking about Srinivasan last week.`
  - base: `Everyone was talking about Shrinivasan last week.`
  - v003: `Everyone was talking about Srinivasan last week.`
  - v004: `Everyone was talking about Srinivasan last week.`
  - v005: `Everyone was talking about Srinivasan last week.`
- **English (Indian) / name** — target: `Everyone was talking about Sundaramoorthy last week.`
  - base: `Everyone was talking about Sundar Murti last week.`
  - v003: `Everyone was talking about Sundaramoorthy last week.`
  - v004: `Everyone was talking about Sundaramoorthy last week.`
  - v005: `Everyone was talking about Sundaramoorthy last week.`
- **English (Indian) / greek** — target: `Students must learn about α particles before the exam.`
  - base: `Students must learn about alpha particles before the exam.`
  - v003: `Students must learn about α particles before the exam.`
  - v004: `Students must learn about α particles before the exam.`
  - v005: `Students must learn about α particles before the exam.`
- **English (Indian) / greek** — target: `Students must learn about β decay before the exam.`
  - base: `Students must learn about beta dk before the exam.`
  - v003: `Students must learn about β decay before the exam.`
  - v004: `Students must learn about β decay before the exam.`
  - v005: `Students must learn about β decay before the exam.`
- **English (Indian) / currency** — target: `The total bill came to ₹750.`
  - base: `The total bill came to Rs. 750.`
  - v003: `The total bill came to ₹750.`
  - v004: `The total bill came to ₹750.`
  - v005: `The total bill came to ₹750.`
- **English (Indian) / currency** — target: `The total bill came to ₹3,000.`
  - base: `The total bill came to Rs.3000.`
  - v003: `The total bill came to ₹3,000.`
  - v004: `The total bill came to ₹3,000.`
  - v005: `The total bill came to ₹3,000.`

## Text-to-Speech (MMS-TTS / VITS, partial fine-tune)

Round-trip intelligibility: the TTS output is transcribed by the *base* Whisper model and compared with the transcript of the target pronunciation (general set: with the sentence itself). Lower CER is better.

### Tamil

- **round1**: 21 corrections → **v003** (learned chars: α β γ ₹ 0 1 2 5; 40s) → promoted
- **round2**: 36 corrections → **v004** (learned chars: / 8 t n b k m x c d e f l ° % µ g 3 4 6 7 9; 86s) → promoted

| Evaluation set | base CER | v003 CER | v004 CER |
|---|---|---|---|
| Round-1 corrected utterances | 36.4% | 21.2% | 21.3% |
| Round-1 held-out | 27.0% | 28.2% | 23.2% |
| Round-2 corrected utterances | 52.3% | 60.2% | 48.5% |
| Round-2 held-out | 48.5% | 58.6% | 70.2% |
| General speech (regression) | 13.3% | 13.6% | 12.5% |

|  | base | v003 | v004 |
|---|---|---|---|
| Characters silently dropped by the tokenizer (correction sets) | 6.8% | 5.5% | 0.2% |

### Hindi

- **round1**: 21 corrections → **v001** (learned chars: α β γ ₹ 5 0 1 2; 39s) → NOT promoted
- **round2**: 36 corrections → **v002** (learned chars: α β γ ₹ 5 / 6 t n 9 a b k m x c d e f l 7 ° % µ g 0 1 2 3 4 8; 84s) → promoted

| Evaluation set | base CER | v001 CER | v002 CER |
|---|---|---|---|
| Round-1 corrected utterances | 32.4% | 23.0% | 25.8% |
| Round-1 held-out | 23.7% | 19.1% | 25.7% |
| Round-2 corrected utterances | 55.4% | 59.7% | 39.8% |
| Round-2 held-out | 51.1% | 60.0% | 66.8% |
| General speech (regression) | 12.3% | 15.4% | 12.3% |

|  | base | v001 | v002 |
|---|---|---|---|
| Characters silently dropped by the tokenizer (correction sets) | 11.8% | 8.5% | 0.3% |

### English (Indian)

- **round1**: 21 corrections → **v001** (learned chars: α β γ ₹ 0 1 2 5; 38s) → promoted
- **round2**: 36 corrections → **v002** (learned chars: / 8 9 7 ° % µ 3 4 6; 82s) → NOT promoted

| Evaluation set | base CER | v001 CER | v002 CER | v003 CER |
|---|---|---|---|---|
| Round-1 corrected utterances | 26.2% | 14.1% | 9.8% | 11.3% |
| Round-1 held-out | 19.6% | 15.7% | 18.8% | 22.7% |
| Round-2 corrected utterances | 40.1% | 47.5% | 26.9% | 61.8% |
| Round-2 held-out | 33.2% | 43.7% | 59.6% | 53.0% |
| General speech (regression) | 0.8% | 0.8% | 0.8% | 1.1% |

|  | base | v001 | v002 | v003 |
|---|---|---|---|---|
| Characters silently dropped by the tokenizer (correction sets) | 5.2% | 3.8% | 0.0% | 0.0% |

### Examples

- **Tamil** (round2_test) text: `வரைபடத்தின் படி அது 42°C ஆக இருந்தது.` · should sound like: `வரைபடத்தின் படி அது நாற்பத்திரண்டு டிகிரி செல்சியஸ் ஆக இருந்தது.`
  - base heard as: `பரைபடத்தின் படி அது நடாக இருந்தது`
  - v003 heard as: `வரைப்படத்தின் படி அது நதரதலாக இருந்தது`
  - v004 heard as: `வரைப்படத்தின் படித்து நான் உத்தில் வில்தில்தி சேசாக இருந்தது`
- **Tamil** (round1_test) text: `இந்த கட்டுரை γ கதிர்கள் பற்றி விரிவாக விளக்குகிறது.` · should sound like: `இந்த கட்டுரை காமா கதிர்கள் பற்றி விரிவாக விளக்குகிறது.`
  - base heard as: `இந்த கட்டுரை கதிருகள் பற்றி விரிவாரு வேக்குகிறது`
  - v003 heard as: `இந்த கட்டுரை கானா கதிருகள் பட்டு விரிவாக விழக்குகிறது`
  - v004 heard as: `இந்த கட்டுரைக் கனா கதிருகள் பட்டு விரிவாக விழக்குதிறது`
- **Tamil** (round2_test) text: `தயவுசெய்து எண் MH12KT5678 மீண்டும் சரிபார்க்கவும்.` · should sound like: `தயவுசெய்து எண் எம் ஹெச் ஒன் டூ கே டி பைவ் சிக்ஸ் செவன் எய்ட் மீண்டும் சரிபார்க்கவும்.`
  - base heard as: `தயவு செய்தியன் தயவு மின்டும் சரிபார்க்கவும்`
  - v003 heard as: `பைவு செய்து என் தரையைது ஐயமை மிந்தும் சரிபார்க்கவும்`
  - v004 heard as: `பயவு செய்தி என் கைச்சி வர்டு தகைகி கையிருமட்டுகொல் திருமின்டும் சரிபார்க்கவும்`
- **Tamil** (round1_train) text: `டிக்கெட் விலை ₹10,000.` · should sound like: `டிக்கெட் விலை பத்தாயிரம் ரூபாய்.`
  - base heard as: `பிடை வலல்`
  - v003 heard as: `பிக்கட் விலை பத்தாயேர் பிரும் பிரும் முபாயி`
  - v004 heard as: `பிக்கட் விலை பத்தாயிரது முபாயே`
- **Tamil** (round1_train) text: `டிக்கெட் விலை ₹1,200.` · should sound like: `டிக்கெட் விலை ஆயிரத்து இருநூறு ரூபாய்.`
  - base heard as: `பிடை வருலை`
  - v003 heard as: `பிக்கட் விளை ஆயது இருமிருத்தபாய்`
  - v004 heard as: `பிக்கிட் விளை ஆயது இருமுறு துபாயி`
- **Hindi** (round1_test) text: `इस लेख में β क्षय को विस्तार से समझाया गया है।` · should sound like: `इस लेख में बीटा क्षय को विस्तार से समझाया गया है।`
  - base heard as: `इस लेख में ख्शे को विस्तार से समझा गया है`
  - v001 heard as: `इस लेख ने बिताक्षे को विस्तार से समझाया गया है`
  - v002 heard as: `इस लेख में बिटाक्षे को विस्तार से समझाया गया है`
- **Hindi** (round1_test) text: `परीक्षा से पहले छात्रों को β क्षय समझना चाहिए।` · should sound like: `परीक्षा से पहले छात्रों को बीटा क्षय समझना चाहिए।`
  - base heard as: `परिक्षा से पहले छात्रों को खिशे समझना चाहिए।`
  - v001 heard as: `परिक्षा से पहले छात्रों को बिटा शे समझना चाहिए।`
  - v002 heard as: `परिक्षा से पहले छात्रों को बीताक्षे समझना चाहे`
- **Hindi** (round2_test) text: `डिस्प्ले पर अभी 80% दिख रहा है।` · should sound like: `डिस्प्ले पर अभी अस्सी प्रतिशत दिख रहा है।`
  - base heard as: `इस प्रेपर अभी कल दिखा है`
  - v001 heard as: `गिस्पले पर अभी अर्वे दिख रहा है`
  - v002 heard as: `दिस्प्रेपर अभी कर्च तोचिय से दिख रहा है।`
- **Hindi** (round2_train) text: `गाड़ी का नंबर ABCDE1234F है।` · should sound like: `गाड़ी का नंबर ए बी सी डी ई वन टू थ्री फ़ोर एफ़ है।`
  - base heard as: `गाड़ी का नंबर केक्रतत है`
  - v001 heard as: `गाड़ी का नंबर एधवर्धक है`
  - v002 heard as: `गाड़ी का नमबर A, B, C, E, E, 1, 2, 3, 4, A है।`
- **Hindi** (round2_train) text: `मेरी रेफ़रेंस आईडी ABCDE1234F है।` · should sound like: `मेरी रेफ़रेंस आईडी ए बी सी डी ई वन टू थ्री फ़ोर एफ़ है।`
  - base heard as: `मेरी रेफरेस आजी एह दिख है`
  - v001 heard as: `मेरी वेफरेस हाई एक अबुचत है`
  - v002 heard as: `मेरी गेतरे साली ABCDE1234A है`
- **English (Indian)** (round1_test) text: `The paper explains α particles in detail.` · should sound like: `The paper explains alpha particles in detail.`
  - base heard as: `The PEPPER explains particles in detail.`
  - v001 heard as: `The pepper explains how the particles in detail.`
  - v002 heard as: `The pepper explains all the particles in detail.`
  - v003 heard as: `The pepper explains all the particles in detail.`
- **English (Indian)** (round1_test) text: `The paper explains γ rays in detail.` · should sound like: `The paper explains gamma rays in detail.`
  - base heard as: `The Pepper explains Rays in detail.`
  - v001 heard as: `The PEPPER explains gamma rays in detail.`
  - v002 heard as: `The Pepper explains Gamma Rays in detail.`
  - v003 heard as: `The Pepper explains. Gamma Rays in detail.`
- **English (Indian)** (round2_test) text: `The results will be announced on 20/12/2024.` · should sound like: `The results will be announced on twentieth december twenty twenty four.`
  - base heard as: `The results will be announced on...`
  - v001 heard as: `The results will be announced on Stufan...`
  - v002 heard as: `The results will be announced on 20-12-2024.`
  - v003 heard as: `The results will be announced on 23-20-24.`
- **English (Indian)** (round2_train) text: `The vehicle number is TN09AB1234.` · should sound like: `The vehicle number is t n zero nine a b one two three four.`
  - base heard as: `The vehicle number is to know, Bachmann.`
  - v001 heard as: `The beautiful number is tnenbevazepothor.`
  - v002 heard as: `The vehicle number is 091234.`
  - v003 heard as: `The vehicle number is 091234.`
- **English (Indian)** (round2_train) text: `My reference ID is TN09AB1234.` · should sound like: `My reference ID is t n zero nine a b one two three four.`
  - base heard as: `lie referring sages to Nabothos,`
  - v001 heard as: `My reference is to no verbal at Bobo.`
  - v002 heard as: `My reference, it is there, nine of one, two, three, four.`
  - v003 heard as: `My reference it is there 9 of 1, 2, 3, 4.`
