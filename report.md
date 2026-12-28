# Improving Hindi Speech-to-Text by Fine-tuning Whisper

- **Notebook:** TBD
- **Video (model on real audio):** TBD
- **Code:** https://github.com/SamadritaBhattacharya/sivi_tune

**Status, 28 December 2026:** the original model and the first fine-tuned model (run B) have been scored on the same clips. Two more planned runs (noise training and LoRA) were not done, for lack of time.
`TBD` means not done yet. No number in this report is estimated.

## Summary

| Model | FLEURS WER | FLEURS CER | IndicVoices WER | IndicVoices CER |
|---|---|---|---|---|
| A: original whisper-small | 56.8% | 25.1% | 76.9% | 47.5% |
| **B: full fine-tune** | **32.5%** | **12.6%** | **28.6%** | **12.7%** |

WER is the share of words wrong and CER is the share of characters wrong. Lower is better.
All rows use the anti-loop setting explained in round 3.

Main findings:

1. **Fine-tuning cut WER by 24.4 points on read speech and 48.3 points on natural speech.** The 95% intervals for the change are 22.9 to 25.8 and 44.3 to 52.4 points. English did not clearly change (6.5% to 6.9%).
2. **The model stopped looping, without any special setting.** Looping clips on IndicVoices fell from 255 to 1 of 920.
3. **The model now prefers standard spelling over what was said.** That gives clean text, but it is a risk for a language-learning product, which needs to see the learner's mistakes. Details are in round 4.

Whisper's own text cleaner would have hidden much of this. It deletes vowel signs, so दीन counts as correct for दिन, and it would report 19.5% WER on FLEURS instead of 32.5%.

Main limitation: the speakers used come from only four states, so results will not represent all Hindi accents.

## Progress by round

| Round | What we did | What came out | Status |
|---|---|---|---|
| 1 | Prepared data, checked for leakage | Clean splits, and one scoring bug found | Done |
| 2 | Fixed the scoring bug, chose the text column | Identical-looking words now match | Done |
| 3 | Scored the original model (run A) | 56.8% WER on read speech, 76.9% on natural speech | Done |
| 4 | Fine-tuned the model (run B) | 32.5% WER on read speech, 28.6% on natural speech | Done |
| 5 | Noise and speed changes (run C), LoRA (run D) | None | Not done, for lack of time |
| 6 | Own recordings and demo | TBD | In progress |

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

All numbers come from [results/runB](results/runB). The comparison with run A is made by [scripts/compare_runs.py](scripts/compare_runs.py), on the same clips with the same settings.

### Training

We trained all of whisper-small for 3,000 steps on 9.87 hours of speech. It took 172 minutes on one free Kaggle T4 GPU and used 8.5 GB of its memory.

| Step | Training loss | Validation loss | Validation WER |
|---|---|---|---|
| 250 | 0.418 | 0.416 | 44.1% |
| 500 | 0.281 | 0.332 | 36.3% |
| 1,000 | 0.096 | **0.305** | 32.3% |
| **2,000 (used)** | 0.017 | 0.384 | **31.9%** |
| 3,000 | 0.002 | 0.439 | 32.3% |

- **Most of the gain came in the first 1,000 steps.** After that, WER stayed between 31.9% and 32.8%.
- **The model then started to memorise the training clips.** Training loss kept falling while validation loss rose.
- **We kept the step with the lowest validation WER,** chosen before looking at any test score. Steps 1,000 to 3,000 are so close that the exact choice matters little.

### What we got

| Test | A: original | B: fine-tuned | Change (points) | 95% interval of change | Better / worse / same clips |
|---|---|---|---|---|---|
| FLEURS, plain | 81.9% | 32.5% | -49.4 | -59.0 to -40.6 | 396 / 8 / 14 |
| FLEURS, anti-loop | 56.8% | 32.5% | -24.4 | -25.8 to -22.9 | 395 / 8 / 15 |
| IndicVoices, plain | 210.5% | 28.5% | -181.9 | -210.9 to -153.8 | 824 / 25 / 71 |
| IndicVoices, anti-loop | 76.9% | 28.6% | -48.3 | -52.4 to -44.3 | 812 / 30 / 78 |
| FLEURS with noise (10 dB) | 65.6% | 40.9% | -24.6 | -26.3 to -22.9 | 381 / 13 / 24 |
| FLEURS, phone quality | 59.5% | 34.8% | -24.6 | -26.6 to -22.8 | 392 / 12 / 14 |
| FLEURS English | 6.5% | 6.9% | +0.4 | -0.1 to +1.1 | 22 / 31 / 147 |

**The anti-loop rows are the fair comparison.** The plain rows also include the original model's looping, which makes the gain look larger.

### What got better than round 3

- **Natural speech is no longer the harder test:** 28.6% against 32.5% for read speech. Part of the reason is that the training data is also IndicVoices. FLEURS comes from a different source, so it is the stricter test of the two.
- **Looping is nearly gone.** Plain and anti-loop now score almost the same.
- **Wrong language is gone.** On IndicVoices, 7 clips came out mostly in Latin letters before, and none do now.
- **Sound confusions dropped.** था → ता fell from 22 to 0 on FLEURS, and घर → गर from 12 to 0 on IndicVoices.
- **More clips are fully correct:** 139 of 920 on IndicVoices, up from 14. On FLEURS it is still 0 of 418.
- **Very short clips improved** from 163.6% to 48.5% WER.

| Slice (anti-loop) | Clips | A | B |
|---|---|---|---|
| FLEURS, reference has digits | 65 | 63.5% | 41.9% |
| FLEURS, no digits | 353 | 55.5% | 30.6% |
| IndicVoices, read | 86 | 72.8% | 32.3% |
| IndicVoices, speaking freely | 362 | 73.9% | 23.5% |
| IndicVoices, conversation | 472 | 82.6% | 35.8% |
| IndicVoices, one or two words | 175 | 163.6% | 48.5% |
| IndicVoices, women | 414 | 76.1% | 27.9% |
| IndicVoices, men | 506 | 77.5% | 29.2% |

### Does it correct the speaker?

IndicVoices also has an as-spoken transcript. In clips where both have the same number of words, we looked at the 832 places where they differ, and checked which version each model wrote.

| Model wrote | A: original | B: fine-tuned |
|---|---|---|
| Standard word | 66 | 396 |
| As-spoken word | 100 | 177 |
| Neither | 666 | 259 |

When the model wrote one of the two, it chose the standard word 40% of the time before training and 69% after.
Many of these differences are only spelling (बहोत → बहुत), so this does not prove that it fixes grammar. Our own recordings with deliberate mistakes will test that directly.

### Examples: original against fine-tuned

These are real saved predictions with the anti-loop setting, after our text cleaning. The reasons are our reading of the output.

| Type | Correct text | Original model | Fine-tuned model | Why |
|---|---|---|---|---|
| Improved (11 errors → 0) | अच्छा से करना चाहिए सब कुछ यही सब संस्कार देना चाहिए | जो तर्रे उगघदमा जाएप च़ागे तोत्रे ड़ा | अच्छा से करना चाहिए सब कुछ यही सब संस्कार देना चाहिए | Natural speech, like the training data |
| Improved (7 → 3) | मध्यपूर्व की गर्म जलवायु में घर उतना ज़रूरी नहीं था | मद्धे पुर्व की गर मजल्वायु में गर उतना जरूरी नहीं ता | मध्य पूर्व की गर्म जलवायू में घर उतना ज़रूरी नहीं था | घर and था are now right. What remains is one split word and one vowel length |
| Still fails (6 → 5) | बालाघाट छतरपुर मंडला नरसिंहपुर छिंदवाड़ा | बाला गात चतर्पूर मण्डला नर्सिंपूर चिंवाडा | बाला घाट चत्तरपुर मण्डला नरसिंहपुर छिण्डवाड़ा | Place names. Closer in sound, but only one is spelled as expected |
| Still fails (6 → 7) | ढाई सौ रुपीस पर थाली है | तो तेश्सी बखाल खाली वें | भाई तो ते सू कर खाली गएँगे | Neither model understood the clip. The new one writes real-looking Hindi that is wrong |
| Got worse (6 → 9) | वाहन को उसी दिन तकरीबन 1200 gmt के समय पर … | वाहन को उसी दिन तक्रीबन 1200 gmt के समें पर … | वाहन को उसी दिन तक करीबन बारह सौ जी एम टी के समय पर … | Mostly a scoring effect: it writes the number and letters as Hindi words, as its training data does |
| Got worse (4 → 7) | चालीस चालीस रुपये किलो | चाली सर तेश्वाखार्या | छालीस छालीस हर पैस्ट बात कर लें | It caught the repeated word, then invented a phrase |

### When nobody speaks

| Audio | Plain | Anti-loop |
|---|---|---|
| Silence | अच्छा अच्छा अच्छा … | इस वाली किसी के अच्छे अच्छे कुछ … |
| White noise | अच्छा अच्छा अच्छा … | वेबा पूरी |
| Musical chord | बी | बी |

Fine-tuning did not fix this. The model still invents text. We did not add any clips without speech to the training data.

### Bugs found and fixed

- None in training or scoring. We recomputed every score from the saved predictions, and all seven tests match.

### What is lacking

- **Noise costs as much as before.** Noise adds 8.5 points of WER now and added 8.8 before. Training with added noise is the next thing to try.
- **है / हैं is still confused:** 47 times on FLEURS and 82 on IndicVoices, counting both directions.
- **Some errors are only spelling:** यहां / यहाँ, ज़्यादा / ज्यादा. The lenient score accepts these, and gives 30.8% on FLEURS and 27.6% on IndicVoices.
- **Numbers written as digits** are counted wrong when the model writes them as words, which hurts the FLEURS score.
- **Conversation is the hardest natural speech,** at 35.8% WER.
- Hinglish and learner mistakes are still not tested.

## Assumptions and limits

- 10 hours of training speech is enough to show a clear change on a free GPU.
- FLEURS has no speaker IDs, so we can check it for shared sentences but not shared speakers.
- Noise and phone quality are simulated, so they only approximate real conditions.
- गयी and गई count as different words, even in the lenient score.

## With two more weeks

1. **Train with noise and speed changes (run C).** Noise still adds 8.5 points of WER, close to the 8.8 before training.
2. **Use more varied data, not more steps.** The model memorised its 10 hours after about 1,000 steps. We used 6 of the 82 IndicVoices files.
3. **Train on the as-spoken text and compare.** This would show whether the model can keep a learner's mistakes instead of tidying them.
4. **Add clips with no speech, and a speech detector,** so the model stops inventing text on silence.
5. **Score numbers fairly,** so that 25 and पच्चीस count as the same.
6. **Compare with LoRA (run D) and with a Hindi-specialised model** such as IndicConformer.
