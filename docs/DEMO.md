# Demo: how the models keep learning from new corrections

## Tamil fleet sentence

> 24-07-2026 அன்று 14:30 மணிக்குள் மதுரைக்கு வரவிருந்த எல்பிஜி டேங்கர் TN88-AB-1234, ஜிபிஎஸ் சென்சார் பழுதாகி திருச்சி அருகே தாமதமாக உள்ளது. ஓட்டுநர் அவசரகால பழுதுபார்ப்புக்கு ₹5,850.50 செலவழித்துள்ளார். தயவுசெய்து டிராப் ஸ்டேட்டஸை டாஷ்போர்டில் உடனடியாக அப்டேட் செய்துவிட்டு, தாமதம் 18:00 டெலிவரி நேரத்தை பாதிக்கும் என்று ஃப்ளீட் மேனேஜருக்குத் தெரிவிக்கவும்.

### Verified run

Run this command from the extracted release archive. It uses the two bundled synthetic STT recordings and independently transcribes the synthesized WAV with Tamil Whisper-medium. The Whisper checkpoints must be available locally or in the Hugging Face cache.

```bash
python scripts/validate_tamil_demo.py --stt-version v007 --acoustic results/exp/tiny-ta-fleet/before --before results/exp/tiny-ta-fleet/pronunciation-next --after results/exp/tiny-ta-fleet/pronunciation-demo
```

The command above uses the local checkpoints in `results/exp/tiny-ta-fleet/`. Its default Tamil Whisper-medium judge must also be available locally or in the Hugging Face cache. For a live recording saved to disk, pass `--recording fleet.wav`. The automated pass applies to the two bundled synthetic fixtures. The script prints its verdict and saves both audio clips and the full report under `results/fleet/fleet-demo/`. Run the GPU demo when other GPU training jobs are idle; a rerun on 25 December failed during TTS synthesis with a cuBLAS execution error while other projects were using the GPU. The saved earlier report remains the evidence for the original judge.

When presenting, show both exact STT transcripts and play the TTS WAVs. In the before run, the listener transcript lost part of the vehicle number. In the after run, it recovered `TN88-AB-1234` with the digits read in Tamil. Explain that the before/after run uses the same Indic Tiny acoustic model and the same phrase boundaries. The learned GRU pronunciation checkpoint changes, with continued training on the reviewed digit and paise readings.

```bash
python scripts/demo_fleet_sentence.py --stt base v006 --tts base v005
python scripts/demo_fleet_sentence.py --recording fleet.wav --stt base active --tts base active
```

The first command uses a saved synthetic recording from the original evaluation. The second accepts a human recording. The comparison gives both transcripts, scores the five structured values and the technical terms, and saves both TTS WAV files and the Whisper round-trip transcripts under `results/audio/fleet-demo/`. Use `--out` to keep separate runs. Listen to both WAVs and check each value in its sentence before assigning a pronunciation result.

### Walkthrough

1. Play the input clip and compare Whisper base and the trained adapter. Check the date, both times, the vehicle registration, rupees and paise, and Tamil technical terms. The original four synthetic clips went from 0/4 exact matches with base to 4/4 with `v006`. The broader test includes additional voices, and the held-out set uses different values.
2. Have a listener say or choose a short new sentence. Save the raw STT output and the corrected transcript in the app. For TTS, type the written input and save a spoken form or a recording. **Recent corrections** shows the saved entry and **Active training data** shows its batch.
3. Start the next training run. Explain that Whisper updates decoder LoRA weights with the encoder frozen. The MMS correction path updates the VITS text encoder and symbol embeddings with the vocoder and duration predictor frozen. Replay data and the promotion gate protect earlier results.
4. Compare before and after on the same audio or text. Show one earlier example and one new-value example as well. Use a previously measured checkpoint pair when presenting if a fresh training run would take too long. Show the promotion decision separately from the loss curve.
5. Load a checkpoint with `scripts/load_demo.py` from the release package and describe how a new correction enters the next snapshot.

For a reproducible Tamil fleet TTS measurement using the written and spoken forms in the repository:

```bash
python scripts/eval_fleet_tts.py base,v005,v007 --n-heldout 40
python scripts/eval_fleet_stt.py base,v006 --sets exact,heldout --conds clean --full-audio
```

The TTS score uses base Whisper as a pronunciation proxy. Use the published WAVs for listening review. The full-audio STT run uses the same chunking as the app and keeps its results alongside the original single-window test.

### Indic Tiny TTS

The release archive includes the permissively licensed Matcha/Vocos checkpoint pairs for Tamil, Hindi and English under `models/experiments/`. Play the Tamil before and after waveforms with the same direct tokenizer. Then demonstrate the separately trained pronunciation model on the full fleet alert. The scores for its text output and the scores for actual synthesized audio measure different parts of the pipeline.

```bash
python scripts/demo_fleet_sentence.py --tiny models/experiments/tiny-ta-fleet/before --tiny models/experiments/tiny-ta-fleet/after
python scripts/load_demo.py tiny models/experiments/tiny-ta-fleet/after "டிக்கெட் விலை ₹500." tamil.wav
python scripts/demo_fleet_sentence.py --tiny models/experiments/tiny-ta-fleet/after --pronunciation models/experiments/tiny-ta-fleet/pronunciation-next
```

Save new pronunciation corrections in the app. The Indic Tiny acoustic trainer reads the same persisted correction store. Use the packaged `before` folder as the target voice and initialize your next run from `after`:

```bash
python scripts/train_tiny_tts.py models/experiments/tiny-ta-fleet/before results/exp/tiny-ta-next --parent models/experiments/tiny-ta-fleet/after
```

To continue training the field pronunciation model directly, provide JSONL rows with `written` and `spoken` string fields and pass the preceding pronunciation folder as `--parent` to `scripts/train_pronunciation.py`.

## Tamil hotel paragraph

1. Start the app (`python app/app.py`) and run one Tamil transcription before presenting: the first one loads the
   Tamil model and takes about 45 seconds.
2. **Speech to Text**: language Tamil, version **active**. The paragraph is read by `stt-ta v001`.
3. **Text to Speech**: language Tamil, version **active**, paste the paragraph (about 10-20 s to synthesise).
4. To show before and after, use **Compare** with `base` against `active`.

Results, limits and rollback: [HOTEL_TAMIL_STT.md](HOTEL_TAMIL_STT.md), [HOTEL_TAMIL_TTS.md](HOTEL_TAMIL_TTS.md).
Clock times are unreliable in the English voice. No real human reading of the paragraph has been measured.

## A. With the app (a real human in the loop)

```bash
python app/app.py          # http://127.0.0.1:7860
```

**STT (Speech → Text tab)**
1. Choose the language (Tamil / Hindi / English), then record or upload speech and click **Transcribe**.
2. If the output is wrong (a misspelt name, `alpha` instead of `α`, `2500 rupees` instead of `₹2,500`, …), edit the *Correct transcript* box. **Suggest with Gemma** proposes a fix that you can accept or edit.
3. Click **Save correction → training data**. The audio, the original output, your correction and the model version are stored permanently in `data/vaaksetu.db` and `data/audio/`.

**TTS (Text → Speech tab)**
1. The Tamil input starts with the fleet alert. Edit it or type another sentence, then click **Speak**. Listen for missing or mispronounced dates, currency, and registration digits.
2. Write how it should sound in *Spoken form*: `டிக்கெட் விலை ஐநூறு ரூபாய்`. **Suggest with Gemma** can draft this. Click **Preview target** to hear it in the same voice, or upload your own recording instead.
3. Click **Save correction → training data**.

**Train (Train & Versions tab)**
1. Select `stt` or `tts-ta` / `tts-hi` / `tts-en` and click **Train next version**. This:
   - trains the next version from the current active version using active corrections for the selected model plus replay data;
   - evaluates it against the current version on general speech and on every earlier correction set;
   - applies the configured regression tolerances and reports the promotion decision.
2. **Compare** plays or transcribes the same input with any two versions side by side.
3. **Set active / rollback** lets you select the base or a checkpoint that is still available on disk.

## B. From the command line

`examples/new_corrections.jsonl` holds four fresh corrections:
- a Tamil name,
- an English PIN code,
- a Hindi ₹ amount,
- a Tamil °C reading.

```bash
python scripts/train.py import examples/new_corrections.jsonl --batch demo
python scripts/train.py status
python scripts/train.py stt
python scripts/train.py tts --lang ta
python scripts/train.py tts --lang hi
```

If training saved a Whisper candidate before evaluation was interrupted, rerun its original promotion checks with `python scripts/train.py stt --eval-only v007`. This reuses the saved adapter and its recorded parent.

What happens to the data:

| Step | What is stored | Where |
|---|---|---|
| import / save | one row per correction (never updated or deleted) + audio by SHA-256 | `data/vaaksetu.db`, `data/audio/` |
| train | frozen manifest of the training rows, with its SHA-256 | `data/snapshots/` |
| train | adapter / weights + tokenizer/processor + `metadata.json` (parent, hyperparameters, loss curve) | `models/` |
| gate | metrics + promoted flag | `training_runs` table, `models/registry.json` |

Earlier active corrections are eligible for the next run. SQLite prevents deletion, and replacing a correction retires the old row while keeping it available for review. The gate measures earlier accuracy as well as accuracy on the new correction sets.

## C. Reusing a trained model somewhere else

Use the saved version folders and install the dependencies in the target environment. Whisper's base checkpoint must be available in the Hugging Face cache or downloadable.

```bash
python scripts/load_demo.py stt models/stt/v006 clip.wav --lang ta --device cpu
python scripts/load_demo.py tts models/tts/ta/v005 "டிக்கெட் விலை ₹500." out.wav --device cpu
python scripts/load_demo.py merge models/stt/v006 dist/whisper-vaaksetu
```
