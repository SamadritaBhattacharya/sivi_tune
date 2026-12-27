# Step 1: Data and Scoring Implementation Plan

**Goal:** Trustworthy Hindi scoring and leak-free splits, runnable on Kaggle.

**Architecture:** Small pure-Python modules in `sivi_stt/`, unit tested locally. A build script packs them into one self-contained notebook.

**Tech Stack:** Python, indic-nlp-library 0.92, rapidfuzz, pandas, numpy, soundfile, librosa, Hugging Face datasets, pytest.

**Spec:** `docs/superpowers/specs/2026-12-26-step1-data-and-scoring-design.md`

## Global Constraints
- No token in code. No invented numbers. Fixed seeds. Dataset revisions pinned.
- Same cleaning for reference and prediction.

## Review Focus
- Empty reference with invented text: counts as insertions, no crash.
- Missing speaker ID: row dropped, never treated as a shared speaker.
- Repeated FLEURS sentences: resampled together.
- Same sentence with different punctuation: still caught as leakage.
- One speaker with hours of audio: capped.

### Task 1: `sivi_stt/normalize.py`
- [x] Tests in `tests/test_normalize.py`, run and see them fail
- [x] `normalize_strict(text) -> str`, `normalize_lenient(text) -> str`, `whisper_basic(text) -> str`
- [x] Tests pass

### Task 2: `sivi_stt/scoring.py`
- [x] Tests in `tests/test_scoring.py`, including a cross-check against jiwer
- [x] `score_rows(refs, hyps, normalizer) -> DataFrame`, `wer(rows)`, `cer(rows)`,
  `bootstrap_wer(rows, groups, n, seed) -> (low, high)`,
  `bootstrap_wer_diff(rows_a, rows_b, groups, n, seed) -> (low, high)`
- [x] Tests pass

### Task 3: `sivi_stt/data.py`
- [x] Tests in `tests/test_data.py`
- [x] `shard_files(n)`, `drop_reason(row, text_column)`, `assign_splits(df, hours, seed, max_speaker_s)`,
  `drop_shared_sentences(df, text_column, external_test)`, `check_leakage(df, text_column, external_test)`,
  `decode_audio(cell) -> float32 array at 16 kHz`
- [x] Tests pass

### Task 4: notebook
- [x] `scripts/build_notebook.py` writes `notebooks/01_data.ipynb` from the modules
- [x] Test: notebook is valid, every code cell parses, packed files match the source
- [x] Full test run passes
