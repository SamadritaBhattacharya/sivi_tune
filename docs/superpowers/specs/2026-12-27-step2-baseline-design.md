# Step 2 design: baseline (run A)

## What is scored
Original `whisper-small`, pinned revision, greedy decoding, Hindi selected.

| Condition | Decoding |
|---|---|
| FLEURS Hindi, IndicVoices test speakers | plain and anti-loop |
| FLEURS + pink noise at 10 dB, FLEURS at phone bandwidth | anti-loop |
| FLEURS English, first 200 clips (does Hindi training damage English?) | anti-loop |
| Silence, white noise, musical chord | both, printed only |

## Measured before any model score
Whisper-small tokenizer on FLEURS Hindi reference text (unique sentences).
"Repetition score" is the compression ratio used by the Transformers library.

| Check | Result |
|---|---|
| Correct training sentences above the usual loop threshold, 1.35 | 18.5% of 1,311 |
| Correct training sentences above 1.8 (chosen) | 0.15% |
| Correct test sentences above 1.35 (information only) | 22.3% of 265 |
| Tokens per Hindi word, test text | 5.3 |
| Longest test sentence | 399 tokens (limit 448) |

The threshold was chosen on training text, not test text.

## Decisions
- Anti-loop means: if the repetition score is above 1.8, try again at temperature 0.4, then 0.8.
  More retries were dropped: a looping clip runs to the token limit every time.
- `no_repeat_ngram_size` is not used. Hindi letters are often split over several tokens,
  so it could block correct words.
- Clips over 30 s use Whisper's long-audio mode, one at a time.

## Limits
- Pink noise and 8 kHz resampling only imitate traffic, fans and phones.
- Local checks used `whisper-tiny` on a few clips to test the code. They are not results.
