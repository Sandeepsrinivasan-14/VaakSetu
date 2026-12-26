# VaakSetu

[![CI](https://github.com/Sandeepsrinivasan-14/VaakSetu/actions/workflows/ci.yml/badge.svg)](https://github.com/Sandeepsrinivasan-14/VaakSetu/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10--3.12-blue)
![License](https://img.shields.io/badge/code-MIT-green)

**Speech-to-text and text-to-speech for Tamil, Hindi and English that learn from human corrections.**

[Live demo](https://huggingface.co/spaces/Sandeep2005/VaakSetu) ·
[The app](#the-app) ·
[Models](#models) ·
[Results](#results) ·
[Quick start](#quick-start) ·
[Training](#train-from-corrections) ·
[Documentation](#documentation)

![VaakSetu comparing the base model with the trained model on the same Tamil clip](docs/images/05-compare.png)

When a model gets something wrong (a name, a ₹ amount, a date, a vehicle number, a booking code), a person corrects it. The correction becomes training data and the next model version learns it, so the fix lives **in the model weights**. There are no dictionaries or find-and-replace rules at runtime.

```
model output → human correction → append-only database → train next version
             → evaluate against the live version → promotion gate → new live model
```

## The app

A Gradio web app for listening, correcting, training and comparing.

```bash
python app/app.py        # http://127.0.0.1:7860
```

| Tab | What it does |
|---|---|
| **About** | Live model versions, system status, documentation downloads |
| **Speech → Text** | Upload or record, transcribe with any version, fix the transcript, save it as training data |
| **Text → Speech** | Type or pick a test paragraph, listen, write how a word should be read, preview and save |
| **Train & Versions** | Training data, recent corrections (retire or restore), version history with gate results, train and roll back |
| **Compare** | The same audio or text through two versions side by side |

The optional **Suggest with Gemma** button proposes a correction through a local [Ollama](https://ollama.com) model. A person always confirms it.

### Speech → Text
![Speech to Text tab](docs/images/02-speech-to-text.png)

### Text → Speech
![Text to Speech tab](docs/images/03-text-to-speech.png)

### Train & Versions
![Train and Versions tab](docs/images/04-train-versions.png)

### About
![About tab](docs/images/01-about.png)

The [hosted demo](https://huggingface.co/spaces/Sandeep2005/VaakSetu) has the same interface. It does not save corrections or train, limits input length, and runs on a shared GPU with a daily quota.

## Models

| Task | Live version | Base model | What is trained |
|---|---|---|---|
| STT, Tamil | `stt-ta v001` | `vasista22/whisper-tamil-medium` | LoRA adapter |
| STT, Hindi and English | `stt v008` | `openai/whisper-large-v3-turbo` | LoRA on the decoder; encoder frozen |
| TTS, Tamil | `tts-ta v005` | `facebook/mms-tts-tam` | Text encoder and new symbol tokens |
| TTS, Hindi | `tts-hi v003` | `facebook/mms-tts-hin` | Text encoder and new symbol tokens |
| TTS, English | `tts-en v004` | `facebook/mms-tts-eng` | Text encoder and new symbol tokens |
| Reading numbers, codes and symbols (Tamil) | `pronunciation-v002`, `pronunciation-symbol-v001` | trained in this project | Small neural networks |
| Reading ₹ amounts (Hindi, English) | `amounts-v001` | trained in this project | Small neural networks |

`models/registry.json` records the live version of each model. No version is ever deleted from it, so any change can be rolled back while its weights are available.

**Promotion gate.** A newly trained version goes live only if it does not get worse than the current one beyond set limits on general speech and on earlier corrections. Rejected versions stay on record with the reason.

## Results

Lower word error rate (WER) is better. Unless marked as real human speech, the test audio is synthetic.

**Tamil speech-to-text on a hotel-booking paragraph** ([details](docs/HOTEL_TAMIL_STT.md))

| Test | Result |
|---|---|
| The paragraph itself (it was trained on) | WER 77% with `v007` → 0% with the Tamil model |
| Same sentences with new dates, amounts and codes | WER 2.4% to 5.6% |
| Real human Tamil, unrelated to hotels | WER 67% with `stt v008` → 24% with the Tamil model |

**Tamil fields read aloud correctly** ([details](docs/HOTEL_TAMIL_TTS.md))

This scores the text handed to the voice model, not the audio.

| Set | `pronunciation-v001` | `pronunciation-v002` |
|---|---|---|
| Hotel paragraph fields | 42/44 | 44/44 |
| Unseen numbers, codes and emails | 51/126 | 126/126 |

**Earlier benchmarks** on 684 clips ([details](docs/RESULTS.md)): with `stt v003`, exact-term accuracy on held-out sentences rose from 22% to 82% and general-speech WER fell from 19.8% to 17.6%. In text-to-speech, corrected symbol sentences improved in all three languages.

### Known limits

- Most evaluation audio is synthetic. No human recording of the hotel paragraph has been tested.
- On general real Tamil speech, the untrained Tamil base model (18.5% WER) is still better than the trained one (23.7%).
- Long digit strings can lose digits, and noise without speech can produce invented words.
- The Tamil voice has not been reviewed by a native listener. The phone and email sentence is its weakest part.
- The trained readers cover amounts below one lakh in Hindi and English; larger ones are left to the voice model.
- Gemma suggestions are weak in Tamil.

## Quick start

Requirements: Python 3.10 to 3.12 and `ffmpeg`. A CUDA GPU is recommended. Development used an RTX 3050 laptop GPU (4 GB) with 16 GB RAM on Windows 11.

```bash
git clone https://github.com/Sandeepsrinivasan-14/VaakSetu.git
cd VaakSetu
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt
```

Model weights are too large for git. Download the trained ones from the hosted demo:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Sandeep2005/VaakSetu', repo_type='space', local_dir='.', allow_patterns=['models/*.safetensors', 'models/*base-checkpoint.json'])"
python app/app.py
```

The base models download from Hugging Face on first use. Only the live versions are published, so older versions in the list cannot be loaded from a fresh clone.

## Train from corrections

Correct outputs in the app and press **Train next version**, or use the command line:

```bash
python scripts/train.py status                  # data and model versions
python scripts/train.py import fixes.jsonl      # bulk-add corrections
python scripts/train.py stt                     # Hindi and English speech-to-text
python scripts/train.py stt-ta                  # Tamil speech-to-text
python scripts/train.py tts --lang hi           # a voice: ta, hi or en
python scripts/train.py rollback stt v007       # go back to an earlier version
python scripts/train.py export                  # dump the dataset to data/exports/
```

An import file has one JSON object per line:

```json
{"modality": "stt", "lang": "ta", "audio": "clip.wav", "text": "corrected transcript"}
{"modality": "tts", "lang": "hi", "text": "written text", "spoken": "how it is read"}
```

The training database and audio are not stored in git, so a fresh clone starts empty. To rebuild the original demonstration data and its two correction rounds:

```bash
python scripts/build_seed_audio.py     # synthetic recordings; needs internet once
python scripts/run_pipeline.py         # baseline, two correction rounds, retest
python scripts/make_report.py          # results report
```

## Evaluate on your own recordings

Keep consented, hand-transcribed recordings outside the repository and away from the training data. Make a UTF-8 CSV with the header `id,audio,language,category,text`: audio paths are relative to the CSV, languages are `ta`, `hi` or `en`, and categories are `general`, `date`, `pin`, `currency`, `identifier` or `measurement`.

```bash
python -m vaaksetu.eval.holdout path/to/holdout.csv --versions base active
```

It reports WER, character error rate and exact-sentence accuracy by language and category, without printing transcripts. This command compares versions of the shared Whisper model and does not use the separate Tamil model.

## Use a model elsewhere

`scripts/load_demo.py` runs a saved model with only `transformers`, `peft` and `soundfile`; see [docs/DEMO.md](docs/DEMO.md#c-reusing-a-trained-model-somewhere-else).

## Project layout

```
app/              Gradio interface and styling
vaaksetu/         library: audio, text, data store, registry, learning loop,
                  stt/, tts/, eval/, assist/
scripts/          training, evaluation, benchmarks and packaging
configs/          stt.yaml and tts.yaml (all training and inference settings)
models/           registry.json and versioned model folders
data/, results/   training data, snapshots and evaluation outputs
tests/            automated tests (pytest)
space_app.py      entry point of the hosted demo
```

## Documentation

| Document | Contents |
|---|---|
| [TECHNICAL.md](docs/TECHNICAL.md) | Model choices, training methods, data storage, versioning, experiments |
| [RESULTS.md](docs/RESULTS.md) | Before and after measurements |
| [HOTEL_TAMIL_STT.md](docs/HOTEL_TAMIL_STT.md), [HOTEL_TAMIL_TTS.md](docs/HOTEL_TAMIL_TTS.md) | The Tamil hotel-booking work |
| [DEMO.md](docs/DEMO.md) | Walkthroughs in the app and on the command line |
| [ROADMAP.md](docs/ROADMAP.md) | Current limits and next steps |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Project rules and environment variables |

## Licence

The code is released under the [MIT licence](LICENSE). The models keep the licences of their base models; note that **MMS-TTS is CC-BY-NC (non-commercial)**.
