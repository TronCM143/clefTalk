# ClefTalk V3: adaptive, personalised recognition

V3 adds a personal speech memory on top of the V2.3 Wav2Vec2 CTC model. ClefTalk can now learn new words and adapt to one user's pronunciation without retraining Wav2Vec2 on the Raspberry Pi. Everything stays offline and local.

V1 (`cleftalk.py`, `output/cleftalk_model.joblib`) and every V2 checkpoint are unchanged and remain available as research baselines.

## How recognition works

```
audio ─► Wav2Vec2 (one forward pass) ─┬─► constrained CTC score for every active expression  (acoustic)
                                      ├─► greedy transcription ─► cleft-aware text similarity    (text)
                                      └─► pooled hidden states ─► nearest confirmed recordings   (memory)
      ─► open-set weighted fusion ─► five candidates ─► user confirms / corrects / types
      ─► recording + embedding saved ─► augmented in the background while the device is idle
```

| Component | File | Notes |
|---|---|---|
| Acoustic | `speech_recognizer.py` | The V2.3 constrained-CTC ranking. It works for any text, including expressions added later. |
| Text | `vocabulary_matcher.py` | Character/word edit similarity plus a cleft-aware phonetic distance. Nasalisation (b→m, d→n), glottal replacement or weak plosives, backing (t→k), and weak fricatives (s→h) cost less. |
| Memory | `speech_memory.py` | SQLite store (`data/speech_memory.sqlite3`) plus an in-RAM cosine nearest-neighbour index. The embedding is the mean+std of Wav2Vec2 layer 5 over the speech frames (energy VAD), centred on other speakers' mean (see below). |
| Fusion and learning | `adaptive_learning.py` | Weights: acoustic 0.30, memory 0.50, text 0.20. Memory is **open-set**: expressions not taught yet get the credit of a typical non-matching recording, not zero, so a new word is not drowned out by the nearest taught one. |
| Augmentation | `audio_augmentation.py` | numpy/scipy only, so it runs on the Pi without librosa. |

Weights and thresholds are constants at the top of `adaptive_learning.py`, `speech_memory.py` and `speech_recognizer.py`. The values come from `evaluate_personalization.py --calibrate`. The plan's provisional 40/40/20 split scored lower on both calibration halves (objective 49.8 / 57.4 against 56.3 / 62.3).

### The embedding reference file (required for deployment)

Pooled Wav2Vec2 embeddings share a large common component: every utterance scores 0.92–0.97 cosine similarity against every other. That left nothing for fusion or thresholds to work with. ClefTalk therefore subtracts the mean embedding of **other** speakers before comparing. That mean comes from 291 UltraSuite recordings of 17 speakers, and is stored as `clef_embedding_reference.npz` inside the model folder.

```powershell
python speech_recognizer.py --build-reference --model output/ctc_cleftalk_augmented   # once per model, on the laptop
```

Copy the model folder to the Pi with this file inside it. Without it the app still works, but logs a warning and the memory settings are no longer calibrated. The file is part of the model fingerprint, so rebuilding it triggers background re-embedding.

### Status shown to the user

All five candidates are always shown. The status only decides whether the top one is presented as the answer.

- **match** (score ≥ 0.88 and a lead of ≥ 0.15): about 90% precise; covers about 15% of utterances.
- **unknown** (top two within 0.02): the top candidate is right only about 16% of the time, so the user is asked to choose.
- **ambiguous**: everything else.

A low fused score on its own did not predict errors, so it is not used.

## Learning safeguards

- **Nothing is learned from a prediction.** The only way a recording becomes a labelled example is `POST /api/history/{id}/confirm`. That happens when the user taps *"✓ Yes, that's what I said"*, picks a different suggestion, or types the intended phrase. Unconfirmed recordings stay in the history only.
- Re-confirming the same recording **relabels** it instead of adding a duplicate.
- Any learned recording can be replayed, **relabelled** (`POST /api/learned/{id}/relabel`), or **forgotten** (`DELETE /api/learned/{id}`). The *Vocabulary* screen does this in the UI.
- A variant is discarded if its embedding drifts too far from the original recording (cosine < `AUGMENTATION_MIN_QUALITY`, 0.50 after centring). This drops roughly the 1% most distorted variants. Kept variants count like real recordings: any discount the size of the right-versus-wrong similarity gap switched augmentation off in testing.
- The evaluation includes a simulation of what happens without this safeguard (see Results).

## Dynamic vocabulary

- The original 59 expressions are seeded once from `vocabulary.csv`. Base expressions can be hidden and restored, never deleted.
- New expressions can be added in two ways:
  - Type them in *Vocabulary → Add*. They are recognised immediately by CTC and text similarity, before any recording exists.
  - Tap *"None of these"* after a recording, then type the phrase. The phrase is added and that recording is learned for it.
- Expressions keep the text as typed, e.g. "I'm hungry!", which is what Piper speaks. Matching uses the normalised form. Digits are rejected ("spell numbers as words"), because the CTC alphabet has only letters and apostrophes.

## Background work on the Pi

The `clef-learning` thread only runs when nothing is recording, processing, or speaking, and nothing has happened for `CLEF_IDLE_SECONDS` (default 4 s). It does one small step at a time:

1. **Re-embed** examples that were produced by a different model, e.g. after deploying a new fine-tune. The model fingerprint is stored with every embedding.
2. **Augment** each confirmed recording into `CLEF_AUGMENTATIONS` (default 8) mild variants:
   - speed ±5–10 %
   - pitch ±0.8–1.8 semitones
   - background noise (15–25 dB SNR) with gain changes
   - muffled microphone
   - small room
   - a combined variant
3. **Sweep** orphaned audio files.

Variants are stored as embedding plus recipe (a few hundred bytes of JSON), not as WAV files. They are regenerated deterministically whenever the model changes.

## Raspberry Pi setup

The deployed model (`output/ctc_cleftalk_augmented`, including `clef_embedding_reference.npz`) is in the
repository. Its 361 MB weights file is stored with **Git LFS**, so install Git LFS **before** cloning:

```bash
sudo apt install git-lfs && git lfs install
git clone https://github.com/TronCM143/clefTalk.git && cd clefTalk
ls -lh output/ctc_cleftalk_augmented/model.safetensors   # must be ~361 MB, not a 134-byte pointer
# if it is a pointer (Git LFS was missing when cloning): git lfs pull

python3 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Later updates: `git pull` (it also fetches a new model if one was pushed). When the model changes, the
memory re-embeds itself in the background.

## Operating it

```powershell
python -m pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000

python adaptive_learning.py stats                       # memory size and real-world accuracy
python adaptive_learning.py import --folder VoiceRecordings/labelled --per-label 5   # optional bootstrap
python adaptive_learning.py export --out exports/device_2026_12                     # for laptop fine-tuning
python audio_augmentation.py some.wav --out augmented_preview                       # listen to variants
python evaluate_personalization.py                      # research evaluation (GPU recommended)
python evaluate_raw.py                                  # new expressions + second speaker from VoiceRecordings/raw
```

The `import` command is only appropriate when the recordings are from the device's actual user.

### Real-world accuracy is logged automatically

Every confirmation records where the confirmed expression was ranked before the system learned from it. `stats` and the Vocabulary screen show top-1 for the first 20 confirmations against the most recent 20. Tracked over weeks of use, this is the direct, cross-session answer to the research question. The offline evaluation below cannot provide that.

### Laptop fine-tuning loop

1. On the device, run `python adaptive_learning.py export --out exports/<date>`. This exports confirmed recordings only, with a `manifest.jsonl` in the training format.
2. On the laptop, merge the manifest into the training splits and fine-tune with `training/train_ctc_v23.py` as before. Use `training/augment_dataset.py` for augmentation.
3. Copy the new model folder to the device and point `CLEF_ASR_MODEL_PATH` at it. The memory re-embeds itself in the background.

## Results (`evaluate_personalization.py`, 30 Nov 2026)

The full report is in `output/personalization_eval/20261130_222727/report.md`. The setup:

- 640 recordings of 59 expressions from one speaker. Results are averaged over 5 random enrolment seeds.
- `k` is the number of confirmed recordings per expression.
- "Unseen" means the mean over four recording conditions that the augmentation never produces: 3-talker babble at 10 dB, a band-limited quiet phone mic, a reverberant far room with hum, and tempo ±18 % with pitch ±2.5 semitones.

**Read this first.** Every recording of one expression comes from one session, so clean same-session numbers are close to trivial for a template memory. V1's MFCC SVM also scored 97% on them. The unseen-condition columns are the meaningful ones, and they are still simulated. The real cross-session test is the logged on-device accuracy (see `stats`).

**Deployed V2.3 model**, held-out `original_test` (n = 126). Each cell is top-1 / top-5 (%):

| | clean | unseen mean |
|---|---|---|
| V2.3 before V3 | 37.3 / 73.8 | 31.6 / 56.2 |
| V3, k = 1 | 86.5 | 61.7 |
| V3, k = 3 | 94.0 | 70.7 |
| V3, k = 8 | 96.0 / 100 | 76.6 / 93.4 |
| memory only, k = 8, no augmentation | 97.9 | 70.5 |
| memory only, k = 8, with augmentation | 97.8 | 81.7 |

**New user.** The V2.1 model has never heard this speaker. Top-1 rises from 11.6% clean / 8.3% unseen with no memory to 96.4% / 73.9% at k = 8 (5-fold cross-validation, n = 640).

**Half the vocabulary taught** (deployed model, k = 3, clean / unseen top-1):

| | taught | not yet taught | not yet taught, top-5 |
|---|---|---|---|
| No memory | 37.7 / 31.5 | 38.5 / 32.8 | 76.4 / 57.3 |
| V3, open-set memory | 92.7 / 65.7 | 35.4 / 28.8 | 72.0 / 57.6 |
| V3, untaught expressions given no memory credit | 95.6 / 81.8 | 0.0 / 0.0 | 50.3 / 37.3 |

**Safeguard simulation.** A new device starts with empty memory and hears 640 utterances in random order and random conditions. Top-1 per block of 100:

| Policy | Top-1 | Stored labels correct |
|---|---|---|
| Confirmed only (V3) | 21% → 71% | 100% |
| Learn own top-1 prediction | 10% → 3.5% | 5.8% |
| Learn own prediction only when "match" | flat at about 9% | 59%, from just 28 stored items |

### Conclusions

1. Personal memory is what makes the difference. With 8 confirmed recordings per expression, unseen-condition top-1 rises from 31.6% to 76.6%, about 45 points.
2. Augmentation is worth about 11 points to memory under unseen conditions (70.5% → 81.7%). Most of the gain is under tempo/pitch change (+22) and the phone mic (+11).
3. Confirmation-only learning is necessary. Learning from the device's own predictions degrades the system, which supports section 6 of the V3 plan.
4. **Known trade-off.** Pooled embeddings only moderately separate "taught" from "not yet taught" (AUC about 0.72). Protecting new words (open-set credit) therefore costs some accuracy on taught words under noise: 65.7% instead of 81.8% unseen. With every expression taught, fusion (76.6%) is still below memory alone (81.7%), because CTC is weak in noise.

### Raw recordings: new expressions and a second speaker (`evaluate_raw.py`)

`VoiceRecordings/raw/<expression>/person1.mp3` and `person2.mp3` each hold about 10 repetitions. Audio cross-correlation showed where the labelled training clips came from: 598 of 640 are person1, and person2 appears only for baby, bag and ball.

The script cuts the raw files into 714 utterances, saved in `output/raw_eval/segments/` for listening. Every number below goes through the app's own scoring code. The full report and per-utterance predictions are in `output/raw_eval/20261130_232921/`.

| Test | Top-1 / top-5 (%) |
|---|---|
| **New expressions, person1** (29 never trained on; vocabulary 59 → 88), typed only | 23.4 / 53.5 |
| … taught with 1 recording each | 88.3 / 97.5 |
| … taught with 3 recordings each | 95.9 / 99.3 |
| **New speaker, person2** (22 known + 20 new words), general model only | 56.4 / 88.4 |
| … with person1's memory on the device | 61.6 / 93.3 (another user's memory did not hurt) |
| … fresh device, 1 recording per word | 85.3 / 91.2 |
| … fresh device, 3 recordings per word | 94.9 / 97.0 |
| **Original 59 expressions after adding 29** (person1 held-out, 3 taught clips each) | 93.7 → 92.7 |

The model hears person1 with almost no consonants ("o" for *school*, "a ma" for *table*), so typed-only recognition is poor for them. Person2 is much more intelligible ("water", "scol"), which is why the general model alone does better on person2.

All takes by one person of one expression come from one file. Taught-recording results are therefore same-session and optimistic. The typed-only and cross-person rows are not affected by this.

### Next steps

- **DTW re-ranking** of the top candidates on frame sequences. Pooling discards word order, which is the main limit on how well taught and untaught expressions separate. Shortlisting keeps it affordable on the Pi.
- **Adaptive open-set credit** driven by the logged outcomes: how often the user actually says untaught expressions (`outcomes.memory_examples = 0`).
- **ONNX export and int8 quantisation** for Pi latency. Recognition currently takes 0.3–1.8 s on the laptop CPU.
- **A real second-session recording set** of the same speaker, to replace the simulated conditions.

## API added in V3

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/history/{id}/confirm` `{text, how}` | Learn this recording. `how` is `confirmed`, `corrected`, or `typed`. |
| DELETE | `/api/history/{id}/confirm` | Undo a confirmation. |
| GET/POST | `/api/expressions` | List or add expressions. |
| PATCH/DELETE | `/api/expressions/{id}` | Hide, restore, or delete an expression. |
| GET | `/api/expressions/{id}/recordings` | List learned recordings. |
| GET | `/api/learned/{id}/audio` | Play a learned recording. |
| POST | `/api/learned/{id}/relabel` | Fix a wrong label. |
| DELETE | `/api/learned/{id}` | Forget a learned recording. |
| GET | `/api/learning` | Memory statistics and logged accuracy. |
