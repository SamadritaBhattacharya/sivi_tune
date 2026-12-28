# Improving Hindi Speech-to-Text by Fine-tuning Whisper

- **Notebook:** https://www.kaggle.com/code/samadrita163/sivitune-train
- **Video (model on real audio):** https://youtu.be/GlPTj-1KAk0
- **Code:** https://github.com/SamadritaBhattacharya/sivi_tune

**Goal:** take an open-source speech-to-text model, fine-tune it on Hindi with a free GPU, and show where it improves, where it still fails, and why.

Every score in this report comes from a saved run. None is estimated.

**Contents:** [Summary](#summary) · [Progress by round](#progress-by-round) · [Research and choices](#research-and-choices) · [Round 1: data](#round-1-preparing-the-data) · [Bugs and traps](#bugs-and-traps) · [Round 2: scoring](#round-2-what-got-better-and-what-is-still-lacking) · [Round 3: original model](#round-3-original-model-run-a) · [Round 4: fine-tuned model](#round-4-fine-tuned-model-run-b) · [Round 5: not run](#round-5-planned-but-not-run) · [Round 6: scripted test and demo](#round-6-scripted-sentences-and-demo) · [Edge cases](#edge-cases-covered) · [Assumptions and limits](#assumptions-and-limits) · [Next steps](#with-two-more-weeks) · [Code and how to run it](#code-and-how-to-run-it) · [Sources](#sources)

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
3. **The model tidies spelling, but we did not see it fix grammar.** It now prefers standard spellings (बहोत → बहुत). In 6 sentences with deliberate grammar mistakes, it corrected none. This matters for a language-learning product, which needs to see the learner's mistakes. The test is small and uses an AI voice, so it is a first sign, not proof.

**Outside check:** the Whisper paper reports 38.4% WER for whisper-small on FLEURS Hindi. Our run of the original model, scored with Whisper's own text cleaner, gives 38.9%. So our baseline is in line with the published one.

We do not use that cleaner for our main scores, because it hides real errors. It deletes vowel signs, so दीन counts as correct for दिन, and it would report 19.5% WER on FLEURS instead of 32.5%.

Main limitation: the speakers used come from only four states, so results will not represent all Hindi accents.

## Progress by round

| Round | What we did | What came out | Status |
|---|---|---|---|
| 1 | Prepared data, checked for leakage | Clean splits, and one scoring bug found | Done |
| 2 | Fixed the scoring bug, chose the text column | Identical-looking words now match | Done |
| 3 | Scored the original model (run A) | 56.8% WER on read speech, 76.9% on natural speech | Done |
| 4 | Fine-tuned the model (run B) | 32.5% WER on read speech, 28.6% on natural speech | Done |
| 5 | Noise and speed changes (run C), LoRA (run D) | None | Not done, for lack of time |
| 6 | Scripted sentences and demo | 8.7% WER on 22 AI-voice clips (original: 40.5%), and a working demo | Done |

## Research and choices

### Why Hindi is weak in Whisper

The Whisper paper lists only **12 hours** of Hindi transcription in its training data, against **5,438 hours** of Hindi speech translated into English.
This probably explains two things we saw in the original model: weak Hindi spelling, and Hindi speech that sometimes came out in English. It also suggested that about 10 hours of good Hindi could make a clear difference.

### Which model?

| Model | Size | Licence | For | Against |
|---|---|---|---|---|
| **openai/whisper-small (chosen)** | 244M | Apache 2.0 | Fits a free GPU, well documented, clear room to improve on Hindi | Weak on Hindi at the start, and can loop |
| openai/whisper-large-v2 | 1,550M | Apache 2.0 | Better at Hindi: 21.5% WER in the paper, against 38.4% for small | Too heavy for full fine-tuning on a free GPU in our time |
| ai4bharat/indic-conformer-600m-multilingual | 600M | MIT | Built for 22 Indian languages | Already trained for Hindi, so it would show less about what fine-tuning changes |
| facebook/mms-1b-all | 1,000M | CC BY-NC 4.0 | Covers over 1,000 languages | Its licence does not allow commercial use |

A Hindi-specialised model such as IndicConformer is likely stronger than ours. We did not test it.
We also avoided Whisper checkpoints that were already tuned on Hindi, because then the gain would not be ours to measure.

### Which data?

| Use | Dataset | Licence | Why |
|---|---|---|---|
| Training and validation | AI4Bharat IndicVoices, Hindi | CC BY 4.0 | Real speech from many speakers, mostly unscripted |
| Test 1 | FLEURS Hindi, 418 clips | CC BY 4.0 | Public read-speech test, from a different source |
| Test 2 | IndicVoices, 920 clips from speakers kept out of training | CC BY 4.0 | Natural speech |
| Test 3 | 22 scripted sentences in an AI voice | Made by us | Hinglish, numbers and deliberate mistakes. Not real speech, so it is reported separately |

### How we trained

| Setting | Value | Why |
|---|---|---|
| Method | Full fine-tune: all weights are trained | The clearest test of what fine-tuning can do |
| Steps and batch size | 3,000 steps, 16 clips each | About 9.6 passes over the data |
| Learning rate | 1e-5, after 500 warm-up steps | A low rate, so the model does not forget what it knows |
| Memory saving | Mixed precision and gradient checkpointing | Keeps training within a free T4 GPU |
| Checks | Validation WER every 250 steps, best model kept | Stops us from keeping an over-trained model |
| Safety | Progress copied to Hugging Face every 250 steps | A stopped Kaggle session loses little |
| Random seed | 42 | The same split and test clips every time |

### How we measured

- **WER and CER** for both models, on the same clips, with the same decoding settings and the same text cleaning.
- **95% intervals** by resampling whole speakers (IndicVoices) or whole sentences (FLEURS). Comparisons between the models are paired.
- **Three ways of scoring:** strict (the main score), lenient (accepts common spelling variants), and Whisper's own cleaner (only to show the gap and compare with the paper).
- **Every prediction is saved** in [results](results), so anyone can recompute the scores.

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
- Hinglish and learner mistakes were not tested in this round. Round 6 covers them.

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

### How the scoring choice changes the picture

The same fine-tuned predictions on FLEURS, scored three ways:

| Scoring | A: original | B: fine-tuned |
|---|---|---|
| Strict (our main score) | 56.8% | 32.5% |
| Lenient | 56.0% | 30.8% |
| Whisper's own cleaner | 38.9% | 19.5% |

With Whisper's cleaner, our small model scores 19.5%. The paper reports 21.5% for whisper-large-v2, a model about six times larger. This is only a rough comparison, because we did not run large-v2 ourselves.

### Speed and size

| | A: original | B: fine-tuned |
|---|---|---|
| Parameters | 241.7M | 241.7M |
| GPU memory while transcribing | 1.7 GB | 1.7 to 1.8 GB |
| Time per second of audio, FLEURS | 0.055 s | 0.022 s |
| Time per second of audio, IndicVoices | 0.132 s | 0.046 s |

Measured on a Kaggle T4 GPU, 16 clips at a time, with the anti-loop setting. The size is the same, but the fine-tuned model is faster because it rarely loops, so it writes less text and needs fewer retries.

### Does it correct the speaker?

IndicVoices also has an as-spoken transcript. In clips where both have the same number of words, we looked at the 832 places where they differ, and checked which version each model wrote.

| Model wrote | A: original | B: fine-tuned |
|---|---|---|
| Standard word | 66 | 396 |
| As-spoken word | 100 | 177 |
| Neither | 666 | 259 |

When the model wrote one of the two, it chose the standard word 40% of the time before training and 69% after.
Many of these differences are only spelling (बहोत → बहुत), so this does not prove that it fixes grammar. Round 6 tests that directly.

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
- Hinglish and learner mistakes were not tested in this round. Round 6 covers them.

## Round 5: planned but not run

| Run | What it would test | Why it matters |
|---|---|---|
| C: training with noise and speed changes | Whether the model copes better with bad audio | Noise costs as much after fine-tuning as before |
| D: LoRA, which trains only a small part of the model | How much accuracy is lost by training less | Cheaper training and smaller files |

Run B alone took almost 3 hours to train, so neither fitted before the deadline. We used the time for error analysis and the demo instead.

## Round 6: scripted sentences and demo

We wrote 22 short sentences to test what the public datasets do not cover: Hinglish, numbers and deliberate grammar mistakes.
**They are spoken by an AI voice (Microsoft neural voices, one female and one male), not by people.** The two noisy clips have simulated noise at 10 dB.
AI speech is clear and slow, so these scores are much better than real speech would give. The real-speech results are in rounds 3 and 4.

Every prediction is in [results/own/predictions_own.csv](results/own/predictions_own.csv).

| Type | Clips | A: original WER | B: fine-tuned WER |
|---|---|---|---|
| **All** | **22** | **40.5%** | **8.7%** |
| Normal | 4 | 38.5% | 7.7% |
| Hinglish | 5 | 44.4% | 11.1% |
| Grammar mistakes | 6 | 20.7% | 6.9% |
| Numbers | 2 | 41.7% | 8.3% |
| Name | 1 | 42.9% | 0% |
| Very short | 2 | 100% | 0% |
| Noise | 2 | 61.5% | 15.4% |

Fully correct clips rose from 3 to 12 of 22. Most groups have only a few clips, so only the overall row says much.

### Does it keep a learner's mistakes?

The 6 sentences contain 8 deliberately wrong words. The fine-tuned model wrote 7 of them exactly as spoken, misheard 1, and corrected none. The original model did the same.

| Said, with the mistake | Correct grammar | Fine-tuned model | Result |
|---|---|---|---|
| मेरा बहन स्कूल जाता है | मेरी बहन स्कूल जाती है | मेरा बहन स्कूल जाता है | Kept |
| उसने खाना खाया हूँ | उसने खाना खाया है | उसने खाना खाया हूँ | Kept |
| वह लड़की बहुत अच्छा गाता है | … गाती है | वह लड़की बहुत अच्छा दाता है | Misheard, but the wrong ending (-ता) was kept |

### What it still gets wrong

| Correct text | Fine-tuned model | Why |
|---|---|---|
| प्रैक्टिस | प्राक्टिस | English word with a vowel error |
| फोन | फ़ोन | Accepted spelling variant. Our lenient score allows it |
| मेरे पास दो किताब है | मेरे पाँच दो किताब है | A real word error in clear speech. The original model got this one right |

### Demo

[notebooks/04_demo.ipynb](notebooks/04_demo.ipynb) opens a page that takes microphone or uploaded audio and shows both models side by side. The video uses it with real speakers from the FLEURS test set.

## Edge cases covered

| Area | Tested | What we saw after fine-tuning | Not tested |
|---|---|---|---|
| Audio | Noise, phone quality (both simulated) | Noise adds 8.5 points of WER, phone quality 2.4 | Far microphone, distorted audio |
| Input | Silence, white noise, a musical chord, very short clips | Invents text when nobody speaks. One or two words: 48.5% WER | Real music, clips over 30 seconds |
| Speaker | Women and men, conversation, speaking freely | Women 27.9%, men 29.2%, with overlapping intervals | Accent by state, fast speech, fillers |
| Language | Hinglish and names (AI voice only), English | Hinglish 11.1% on 5 clips. English did not clearly change | Real Hinglish speech |
| Text | Numbers, dots (nukta), nasal marks | Numbers and है / हैं are still weak | |
| Model | Loops, wrong script, translating, correcting the speaker | Loops and wrong script nearly gone | Mistakes by real learners |

## Assumptions and limits

**Data**

- We assumed that 10 hours of training speech is enough to show a clear change on a free GPU. It was.
- All IndicVoices speakers used are from Bihar, Madhya Pradesh, Rajasthan and Uttar Pradesh.
- FLEURS has no speaker IDs, so we can check it for shared sentences but not shared speakers.
- Noise and phone quality are simulated, so they only approximate real conditions.
- Test 3 is AI speech and small. It does not show how the model handles real learners.

**Scoring rules**

- Hindi digits and 0-9 count as the same. A number in digits and the same number in words count as different.
- English words are expected in Hindi script, as in the training data. "Facility" in Latin letters would count as wrong.
- The strict score keeps nukta, chandrabindu and all vowel signs. The lenient score merges हाँ / हां, ज़रा / जरा and हिन्दी / हिंदी.
- गयी and गई count as different words, even in the lenient score.

**Model**

- We trained once, with one random seed, so we have not measured how much the result changes between training runs.
- The model learned from text that sometimes corrects the speaker, and may copy that habit.

## With two more weeks

1. **Train with noise and speed changes (run C).** Noise still adds 8.5 points of WER, close to the 8.8 before training.
2. **Use more varied data, not more steps.** The model memorised its 10 hours after about 1,000 steps. We used 6 of the 82 IndicVoices files.
3. **Train on the as-spoken text and compare.** This would show whether it keeps non-standard spellings too. Then test grammar mistakes with recordings of real learners.
4. **Add clips with no speech, and a speech detector,** so the model stops inventing text on silence.
5. **Score numbers fairly,** so that 25 and पच्चीस count as the same.
6. **Compare with LoRA (run D) and with a Hindi-specialised model** such as IndicConformer.

## Code and how to run it

| File | What it does |
|---|---|
| [notebooks/01_data.ipynb](notebooks/01_data.ipynb) | Loads the data, splits it and checks for leakage |
| [notebooks/02_baseline.ipynb](notebooks/02_baseline.ipynb) | Scores the original model (run A) |
| [notebooks/03_train.ipynb](notebooks/03_train.ipynb) | Fine-tunes and scores the model (run B) |
| [notebooks/04_demo.ipynb](notebooks/04_demo.ipynb) | Scripted sentences and live demo |
| [sivi_stt](sivi_stt) | The code used by the notebooks: data, text cleaning, scoring, training |
| [scripts/compare_runs.py](scripts/compare_runs.py) | Compares two saved runs clip by clip |
| [tests](tests) | Automatic tests for the code |
| [results](results) | Every prediction and score |

**To repeat the training on Kaggle:**

1. Accept the terms of the [IndicVoices dataset](https://huggingface.co/datasets/ai4bharat/IndicVoices) on Hugging Face.
2. Import `notebooks/03_train.ipynb`, turn Internet on and choose GPU T4 x2.
3. Save a Hugging Face token with write access as a Kaggle secret named `HF_TOKEN`.
4. Set `SMOKE = False` and run all cells.

The trained weights are in a private Hugging Face repository. The demo notebook looks for them in the account of whoever runs it, so run the training notebook first.

## Sources

- Whisper paper, [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356): Table 13 for FLEURS WER, Figure 11 for training hours
- Models: [whisper-small](https://huggingface.co/openai/whisper-small), [IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual), [MMS](https://huggingface.co/facebook/mms-1b-all)
- Data: [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices), [FLEURS](https://huggingface.co/datasets/google/fleurs)
