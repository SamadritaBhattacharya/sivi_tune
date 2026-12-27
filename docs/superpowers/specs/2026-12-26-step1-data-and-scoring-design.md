# Step 1 design: data, leakage check, scoring

Status: approved in chat on 2026-12-26.

## Why
The assignment is judged on research and reasoning. Every later claim depends on
scores and test sets that can be trusted, so these come before any training.

## Goals
- A Hindi-aware cleaner that never deletes matras.
- WER and CER with confidence intervals that respect repeated sentences and speakers.
- Train, validation and test sets with no shared speakers or sentences, proven by code.
- One Kaggle notebook that runs top to bottom.

Not in this step: baseline scores, training, augmentation, demo.

## Verified facts (2026-12-26)
| Dataset | Fact |
|---|---|
| `ai4bharat/IndicVoices`, `hindi` | 445,160 train rows in 82 files, about 36 GB. Automatic gated access. |
| IndicVoices columns | `audio_filepath`, `text`, `verbatim`, `normalized`, `duration`, `speaker_id`, `scenario`, `gender`, `state` and others |
| `google/fleurs`, `hi_in` test | 418 clips, 265 different sentences, 65 clips with digits, 16 with Latin letters, 1 clip over 30 s |
| FLEURS | No speaker IDs. No exact sentence shared between its train/dev and test. |

## Approaches
1. **Tested Python files, packed into a notebook (chosen).** Scoring can be unit tested.
2. Notebook only. Simpler, but scoring bugs are hard to catch.
3. Existing evaluation toolkit. Less code, but hides the Hindi decisions we want to explain.

## Decisions
- **Strict score (main):** NFC, Indic NLP Hindi rules, lower-case Latin, Devanagari
  digits to 0-9, commas inside numbers removed, punctuation to spaces. Matras, nukta
  and chandrabindu are kept. Vowels typed as two signs (ा + ॅ) are joined into the single
  sign (ॉ): they look identical, and IndicVoices contains some (seen in ड्रॉइंग).
- **Lenient score (second):** strict, plus chandrabindu = anusvara, same-class nasal
  spellings (हिन्दी = हिंदी), and optional nukta. Nukta stays on ड़ and ढ़, which are separate letters.
- गयी/गई and न् before ट-class letters are **not** merged. This is a known limit.
- **Numbers:** 25 and पच्चीस stay different. Also report WER on clips without digits.
- **Error counting:** corpus level. CER counts Unicode code points, including spaces.
  Text invented on silent audio counts as insertions.
- **Intervals:** bootstrap over groups: sentence for FLEURS, speaker for IndicVoices.
- **Splits:** whole speakers, fixed seed, limit on seconds per speaker.
- **Shared sentences:** removed from the lower-priority set (test > validation > train),
  then the check runs and stops the notebook on any overlap. Cost: common short
  replies such as "हाँ" may leave training.
- Rows with tags such as `<unintelligible>`, empty text, no speaker, or a length
  outside 0.3-30 s are dropped, and counted by reason.

## Open until real rows are seen
Which IndicVoices text column to train on (`text`, `verbatim` or `normalized`), and how it
writes numbers and English words. The notebook prints a comparison.
