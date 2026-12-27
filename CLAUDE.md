# CLAUDE.md: MySivi AI Intern Assignment (Hindi STT Fine-tuning)

## The assignment
Take an open-source speech-to-text model and fine-tune it to improve Hindi accuracy.
The main thing being judged is **research and reasoning**, not just working code.

Required:
- Any open-source STT model, with reasons for the choice
- A Hindi dataset (found or self-made)
- Fine-tune on a free GPU (Kaggle or Colab)
- Compare base vs fine-tuned on **WER and CER**
- Test only on a test set never used in training

Submit:
- One document with research, approach, decisions and results, plus the code
- At the top of the document: notebook link and video link (model on real audio)
- All links open without login or access request
- Email to hiring@mysivi.ai as a reply on the original assignment thread

Deadline: 3 days from receiving it. Exact date and time: **[FILL IN]**
Assumptions are allowed. Write each one in the document.

## How to work with me
- Short, simple English. Be direct. Tell me when something is a bad idea.
- Keep changes small and isolated.
- **Never invent or estimate a result.** Every number in the document must come from a saved run. Use `TBD` until then.
- Training runs on Colab or Kaggle, not this machine. You write the code, I run it and paste back output.
- Verify dataset names, configs, columns and library APIs before relying on them.

## Goal: stand out
Many people will submit "fine-tuned Whisper, WER went down". Our edge is showing **where it works, where it fails, and why**.

Priority:
1. Evaluation we can trust
2. Error analysis
3. A few clean experiments
4. MySivi angle: Indian learners of English who mix Hindi and English
5. Demo and document polish

## Model
`openai/whisper-small`: fits a free GPU, easy to fine-tune, clear room to improve on Hindi.
State honestly that Hindi-specialised models (e.g. AI4Bharat IndicConformer) are likely stronger. We picked Whisper to show what fine-tuning changes.
Do not start from an already Hindi-fine-tuned checkpoint.

## Data
- **Train:** AI4Bharat IndicVoices, Hindi, about 8-10 hours to start. Gated with automatic approval: needs a Hugging Face token from Colab/Kaggle secrets. Never put the token in code.
- **Validation:** separate speakers from IndicVoices.
- **Test 1:** FLEURS `hi_in` test (read speech).
- **Test 2:** unused IndicVoices speakers (natural speech).
- **Test 3:** 20-30 clips I record myself, including Hinglish and deliberately wrong sentences. Small set, so report it separately.

No shared speakers or sentences between train and test. Add a code check that proves it.

## Experiments
| Run | What | Question |
|---|---|---|
| A | Base whisper-small | Where do we start? |
| B | Full fine-tune | What does fine-tuning give? |
| C | B + noise and speed augmentation | Does it survive real audio? |
| D | LoRA | How much do we lose by training less? |

Starting config: `language="hi"`, `task="transcribe"`, learning rate 1e-5, warmup about 500, mixed precision, gradient checkpointing, about 3-4k steps. Best checkpoint by validation WER. Save checkpoints to Hugging Face Hub so a dead session loses little. Fix random seeds.

If time runs short: drop D first, then C. Never drop error analysis.

## Scoring rules
- Do **not** score with Whisper's basic normalizer: it removes Hindi matras and makes WER look too good.
- Hindi-aware normalizer: Unicode NFC, strip punctuation and danda, collapse spaces, Indic NLP Hindi normalization. Check what it does to nukta and chandrabindu, and document it.
- Same normalizer on reference and prediction, for every model.
- Numbers (२५ / 25 / पच्चीस): pick one rule, apply to both sides, document it.
- English words (Latin vs Devanagari): check the dataset's convention and report how this affects WER.
- Report raw and normalized scores. Also show Whisper-normalizer WER once, to demonstrate the gap.
- Same test clips and decoding settings for all runs.
- Base Whisper can get stuck repeating words. Report baseline with and without anti-repetition settings.
- Bootstrap 95% confidence intervals, paired for model comparisons.
- Save every prediction to CSV.

## Edge cases to test
| Area | Cases |
|---|---|
| Audio | Fan/traffic noise, phone quality, far mic, clipping |
| Input | Silence, music, very short "haan", over 30 seconds |
| Speaker | Accents, gender, fast speech, fillers, self-correction |
| Language | Hinglish, names, English words |
| Text | Numbers, nukta, chandrabindu, punctuation |
| Model | Loops, made-up text, wrong script, translating instead of transcribing, "correcting" a learner's wrong words |

## Error analysis
- Slices: clean, noisy, read, spontaneous, Hinglish, numbers
- Substitutions, insertions, deletions; most common wrong pairs
- 10 examples: improved, failed, got worse
- Hindi sound confusions: aspirated/unaspirated, retroflex/dental, vowel length
- Speed (real-time factor), model size, memory

## Sanity check
Public whisper-small runs on FLEURS Hindi go from roughly 79% WER to 25% with LoRA. This is a reference only, not our result or target. A WER near 5% means check for leakage or a scoring bug.

## Deliverables
1. Notebook that runs top to bottom on Colab/Kaggle
2. Gradio demo: mic input, base and fine-tuned output side by side
3. Video showing the demo with real audio
4. Document:
   - Links at top
   - One-screen summary: results table, 3 findings, 1 limitation
   - Model and data choices with reasons
   - Experiments, results, error analysis
   - Assumptions, limitations, what I'd do with two more weeks

## Build order
1. Data loading, leakage check, normalizer with unit tests
2. Baseline scores (before any training)
3. Short smoke-test training run (about 50 steps)
4. Run B, then C, then D
5. Error analysis and slices
6. Demo, video, document
7. Open every link in an incognito window