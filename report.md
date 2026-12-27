# Improving Hindi Speech-to-Text by Fine-tuning Whisper

- **Notebook:** TBD
- **Video (model on real audio):** TBD
- **Code:** https://github.com/SamadritaBhattacharya/sivi_tune

**Status, 28 December 2026:** the original model has been scored. The training notebook is ready, but no model has been trained yet.
`TBD` means the run has not happened. No number in this report is estimated.

## Summary

| Model | FLEURS WER | FLEURS CER | IndicVoices WER | IndicVoices CER |
|---|---|---|---|---|
| A: original whisper-small | 56.8% | 25.1% | 76.9% | 47.5% |
| B: full fine-tune | TBD | TBD | TBD | TBD |
| C: B + noise and speed changes | TBD | TBD | TBD | TBD |
| D: LoRA | TBD | TBD | TBD | TBD |

WER is the share of words wrong and CER is the share of characters wrong. Lower is better.
All rows use the anti-loop setting explained in round 3.

Findings so far:

1. **Whisper's own text cleaner hides Hindi errors.** It deletes vowel signs, so दीन counts as a correct answer for दिन. On FLEURS it would report 38.9% WER instead of 56.8%.
2. **The original model often gets stuck repeating itself on natural speech.** This happened in 255 of 920 IndicVoices clips.
3. **The training data contains words that look identical but are stored differently.** Our scoring counted them as errors until we fixed it.
4. **The training text corrects the speaker.** A fine-tuned model may learn to do the same, which matters for a language-learning product.

Main limitation so far: the speakers used come from only four states, so results will not represent all Hindi accents.

## Progress by round

| Round | What we did | What came out | Status |
|---|---|---|---|
| 1 | Prepared data, checked for leakage | Clean splits, and one scoring bug found | Done |
| 2 | Fixed the scoring bug, chose the text column | Identical-looking words now match | Done |
| 3 | Scored the original model (run A) | 56.8% WER on read speech, 76.9% on natural speech | Done |
| 4 | Fine-tune (run B) | TBD | Short test passed |
| 5 | Noise and speed changes (run C), LoRA (run D) | TBD | Not started |
| 6 | Error analysis, own recordings, demo | TBD | Not started |

## Main choices

**Model: `openai/whisper-small`.** It fits a free GPU, is easy to fine-tune, and has clear room to improve on Hindi.
Models built for Hindi, such as AI4Bharat IndicConformer, are likely stronger. We chose Whisper to show what fine-tuning changes.

**Data**

| Use | Dataset | Why |
|---|---|---|
| Training and validation | AI4Bharat IndicVoices, Hindi | Real speech from many speakers, mostly unscripted |
| Test 1 | FLEURS Hindi, 418 clips | Public read-speech test, from a different source |
| Test 2 | IndicVoices speakers kept out of training | Natural speech |
| Test 3 | 20-30 own recordings, not made yet | Hinglish and learner mistakes |

## Round 1: preparing the data

**Goal:** training and test sets that share no speakers or sentences. Otherwise the final scores would look better than they should.

### What we got

We loaded 6 of the 82 IndicVoices Hindi files: 32,572 clips, 59.1 hours, 1,669 speakers.

| Clips | Count |
|---|---|
| Usable | 31,348 |
| Dropped: contains a tag such as `<unintelligible>` | 1,118 |
| Dropped: shorter than 0.3 seconds | 106 |

We then took whole speakers for each set, with at most 10 minutes per speaker:

| Set | Clips | Hours | Speakers | Female / male |
|---|---|---|---|---|
| Train | 5,007 | 9.87 | 289 | 43% / 57% |
| Validation | 268 | 0.52 | 15 | 45.5% / 54.5% |
| Test | 920 | 1.52 | 49 | 45% / 55% |

To avoid repeated sentences, 646 clips were removed from training and 23 from validation. The notebook output was:

```
Leakage check passed: {'test': {'speakers': 49, 'sentences': 828}, 'validation': {'speakers': 15, 'sentences': 267}, 'train': {'speakers': 289, 'sentences': 4853}}
```

### Which transcript should the model learn?

IndicVoices has three text columns. `text` and `normalized` were identical in every clip. `verbatim` differed in about half (52%).

| `verbatim` (as spoken) | `text` (standard spelling) |
|---|---|
| **बहोत** सारे धार्मिक मंदिर हैं | **बहुत** सारे धार्मिक मंदिर हैं |
| **अउर** ये सब हमको पेड़ लगाने में अच्छा लगता है | **और** ये सब हमको पेड़ लगाने में अच्छा लगता है |
| **बजार** से **एसी** ख़रीदा था **वो** मुझे | **बाज़ार** से **ए सी** ख़रीदा था **वह** मुझे |

**Decision: `text`.** `verbatim` writes बहुत in several ways (बहोत, बहौत, बोहोत), which makes learning and scoring inconsistent.

**Cost:** `text` sometimes changes the words, not just the spelling. In one clip "बिच्छी निकली हुई थी" became "बिच्छू निकला हुआ थी", which is not correct Hindi. So the training text has some mistakes, and the model may learn to "correct" speakers.

### What was lacking after round 1

- One spelling in the output, `ड्राॅइंग`, looked suspicious. This led to bug 1 below.
- Nothing had been scored yet.

## Bugs and traps

### Bug 1: identical-looking words counted as errors (fixed)

- **Found:** in the round 1 transcripts.
- **Cause:** ड्रॉइंग was typed with two vowel signs (ा + ॅ) instead of one (ॉ). Standard Unicode cleaning does not join them.
- **Effect:** a correct prediction would be marked wrong.
- **Fix:** the cleaner now joins such pairs before scoring. It covers ॉ, ो, ौ and आ.
- **Check:** we wrote 8 tests first. All 8 failed before the fix and passed after it. The full suite of 128 tests passes.

Same sentence, "ड्रॉइंग बहुत अच्छा है", with the two spellings compared:

| | WER | CER |
|---|---|---|
| Before the fix | 25% | 9.1% |
| After the fix | 0% | 0% |

Typing fixes changed 24 of the 5,007 training clips and 1 of the 268 validation clips. We have not counted the test clips affected. The test clips did not change.

### Trap 2: Whisper's cleaner deletes Hindi vowel signs (avoided)

- **Cause:** it treats vowel signs as punctuation, so दिन and दीन both become `द न`.
- **Effect:** real errors disappear and WER looks too good.
- **What we do:** use our own Hindi cleaner, and report the Whisper-cleaner score only to show the gap.

### Trap 3: the Indic NLP cleaner changes some words (avoided)

| Input | Indic NLP alone | Our cleaner | Why it matters |
|---|---|---|---|
| ॲप ("app") | एप | अॅप | The vowel changes |
| समय: पाँच | समयः पाँच | समय पाँच | A colon becomes a Hindi letter sign |

We handle these two cases before calling the library.

### Trap 4: the usual loop detector misfires on Hindi (avoided)

- **Problem:** Whisper can get stuck repeating words. The usual fix retries when text looks too repetitive, above a score of 1.35.
- **What we measured:** 18.5% of 1,311 *correct* FLEURS Hindi training sentences are above 1.35, so good output would be retried.
- **What we do:** use 1.8, which only 0.15% of them exceed. It was chosen on training text, not test text.

### Bug 5: trial results could be reused (fixed)

- **Cause:** a short trial saved `predictions_base.csv`. A full run then skipped those tests and reported the trial's scores.
- **Effect:** none on our results. We deleted the trial file, and the saved baseline has all 3,712 predictions.
- **Fix:** trial runs now save under a different file name.

## Round 2: what got better, and what is still lacking

### Better

- Words that look identical now score as identical.
- The training text is chosen, with evidence.
- The baseline notebook is ready. It covers clean, noisy and phone-quality audio, silence, and English.

### How the scoring behaves now

These are hand-made pairs run through our real scoring code. They are **not model output**. Values are WER.

| Reference | Prediction | No cleaning | Our main score | Our lenient score | Whisper's cleaner | Result |
|---|---|---|---|---|---|---|
| वह बाज़ार गया। | वह बाज़ार गया | 33% | 0% | 0% | 0% | **Improved:** punctuation is no longer an error |
| २,५०० | 2500 | 100% | 0% | 0% | 100% | **Improved:** same number, different digits |
| हिन्दी | हिंदी | 100% | 100% | 0% | 33% | **Improved in lenient only:** both spellings are accepted |
| मेरा नाम सीता है | मेरे नाम सीता है | 25% | 25% | 25% | 0% | **Correct:** we keep a real grammar error that Whisper's cleaner hides |
| 25 | पच्चीस | 100% | 100% | 100% | 300% | **Still fails:** same number, counted as wrong |

The main score is strict on spelling. The lenient score also accepts common spelling variants.

### Still lacking

- **Numbers:** 25 and पच्चीस count as different. The IndicVoices text we loaded has no digits, but 65 of the 418 FLEURS clips do. Fine-tuning may therefore make FLEURS number clips look worse, so we will also report clips without digits.
- **English words:** Latin letters appear in 3.43% of the IndicVoices clips, the same share as tags. English words therefore seem to be written in Hindi script, for example फैसिलिटी. A model that writes "facility" would be marked wrong.
- **Training text:** in this round the two-sign spelling was fixed for scoring only. The training notebook now fixes it in the training text too.
- **Accents:** all speakers used are from Bihar, Madhya Pradesh, Rajasthan and Uttar Pradesh.
- **Validation:** only 15 speakers, so choosing the best checkpoint will be a little noisy.

## Round 3: original model (run A)

All numbers come from [results/results_base.csv](results/results_base.csv), and every prediction is in [results/predictions_base.csv](results/predictions_base.csv).
The noise, phone and English tests also use the anti-loop setting.

| Test | Clips | WER | 95% interval | CER | Loops |
|---|---|---|---|---|---|
| FLEURS, plain | 418 | 81.9% | 72.8% to 91.6% | 48.1% | 47 |
| FLEURS, anti-loop | 418 | 56.8% | 55.2% to 58.5% | 25.1% | 0 |
| IndicVoices, plain | 920 | 210.5% | 182.8% to 237.9% | 159.2% | 255 |
| IndicVoices, anti-loop | 920 | 76.9% | 72.9% to 81.5% | 47.5% | 2 |
| FLEURS with noise (10 dB) | 418 | 65.6% | 63.6% to 67.5% | 33.6% | 2 |
| FLEURS, phone quality | 418 | 59.5% | 57.5% to 61.5% | 28.0% | 6 |
| FLEURS English | 200 | 6.5% | 5.5% to 7.4% | 2.9% | 0 |

**Plain** takes the model's first answer. **Anti-loop** tries again, up to twice, when the answer is too repetitive.
WER can pass 100%, because every extra word the model writes counts as an error.

### What we got

- **Natural speech is much harder than read speech:** 76.9% against 56.8% WER.
- **Looping is a major failure.** The anti-loop setting cut looping clips from 255 to 2 on IndicVoices, and from 47 to 0 on FLEURS.
- **Very short clips are the worst.** The 175 clips of one or two words have 163.6% WER. They hold only 1.6% of the words, so without them IndicVoices WER is still 75.4%.
- **Noise hurts more than phone quality:** WER rises by 8.8 and 2.7 points.
- **English is already good,** at 6.5% WER. We will check whether Hindi training damages it.
- **No FLEURS Hindi sentence was fully correct.** On IndicVoices, 1.5% of clips were.
- **Women and men score about the same:** 76.1% and 77.5% WER, with overlapping intervals.

### Common mistakes

Counts are from the anti-loop runs.

| Type | Correct → model wrote |
|---|---|
| Breathy sound lost | था → ता (22 on FLEURS, 9 on IndicVoices), घर → गर (12), भारत → बारत (7) |
| Nasal mark added or lost | है → हैं (101 on IndicVoices), हैं → है (72 on FLEURS) |
| Vowel length | कि → की (22 on FLEURS) |
| Dot (nukta) lost | बड़ी → बडी (8 on FLEURS) |
| Number written as a digit | दो → 2 (8 on IndicVoices) |

### Examples: plain against anti-loop

These compare two settings of the **same original model**. Long outputs are shortened with "…".

| Type | Correct text | Plain | Anti-loop | Why |
|---|---|---|---|---|
| Improved | बिहार में देखने को नहीं मिलती है | तो तो तो तो तो … | तो तर्बविजार में देखने को नहीं मिलता है। | Trying again broke the loop. WER fell from 2114% to 43% |
| Still fails | सात | अप अप अप अप … | इसाता | No loop, but the word is still wrong |
| Still fails | तेरह जनवरी दो हज़ार एक … | 13 January 2001 … | 13 January 2001 … | It translated the dates instead of writing the Hindi |
| Got worse | हाँ | बच्छाएगागागागा … | और नहीं | Two wrong words now count instead of one |
| Got worse | … हम उन जगहों पर घूम सकते हैं … | अपके पाज़ोगी खमज जगें … | … on the most famous spots you know about us … | The new attempt drifted into English |

On IndicVoices, anti-loop improved 235 clips, made 18 worse and left 667 the same.

### When nobody speaks

| Audio | Plain | Anti-loop |
|---|---|---|
| Silence | अप अप अप अप … | इस्आपाक अमनुचीक |
| White noise | अप अप अप अप … | घरीए थी |

The model invents text when there is no speech. A real product would need to detect silence before calling the model.

### Bugs found and fixed

- The trial-file problem (bug 5 above).
- Long runs were lost when the Kaggle session stopped. The training notebook now saves its progress online and can continue.

### What is lacking

- The anti-loop setting partly relies on random retries, so another random seed could change those clips slightly.
- We have not tested our own recordings, Hinglish or learner mistakes yet.

## Round 4: fine-tuned model (run B)

**Short test, done.** We trained for only 50 steps to check that training, saving and scoring work. Validation WER was 54.5% at step 25 and 51.4% at step 50.
This is not a final result.

**Full run (3,000 steps):**

- **What we got:** TBD
- **Bugs found and fixed:** TBD
- **What got better than round 3:** TBD
- **What is lacking:** TBD

### Examples: original against fine-tuned

These will come from saved predictions.

| Type | Correct text | Original model | Fine-tuned model | Why |
|---|---|---|---|---|
| Improved | TBD | TBD | TBD | TBD |
| Improved | TBD | TBD | TBD | TBD |
| Still fails | TBD | TBD | TBD | TBD |
| Still fails | TBD | TBD | TBD | TBD |
| Got worse | TBD | TBD | TBD | TBD |
| Got worse | TBD | TBD | TBD | TBD |

## Assumptions and limits

- 10 hours of training speech is enough to show a clear change on a free GPU.
- FLEURS has no speaker IDs, so we can check it for shared sentences but not shared speakers.
- Noise and phone quality are simulated, so they only approximate real conditions.
- गयी and गई count as different words, even in the lenient score.

## With two more weeks

TBD, after the error analysis.
