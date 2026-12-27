"""Data selection, speaker splits and the leakage check."""
import io
import math
import re

import numpy as np
import pandas as pd

from sivi_stt.normalize import normalize_lenient, normalize_strict

# Pinned so that every run sees the same data.
INDICVOICES = ("ai4bharat/IndicVoices", "c96f9088f138cf89d419da7e8e643e1f05c00a87")
FLEURS = ("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd")
FLEURS_TEST_FILE = "parquet-data/hi_in/test-00000-of-00001.parquet"
N_FILES = 82
SPLITS = ("test", "validation", "train")  # highest priority first
SAMPLE_RATE = 16000


def shard_files(n):
    """n IndicVoices Hindi train files, spread evenly over the dataset."""
    return [f"hindi/train-{i:05d}-of-{N_FILES:05d}.parquet" for i in np.linspace(0, N_FILES - 1, n).astype(int)]


def drop_reason(row, text_column):
    """Why a clip cannot be used, or None if it is fine."""
    text, speaker, seconds = row[text_column], row["speaker_id"], row["duration"]
    if not normalize_strict(text):
        return "empty_text"
    if re.search(r"<[^>]*>|\[[^\]]*\]", text):
        return "tag"
    if not isinstance(speaker, str) or not speaker.strip():
        return "no_speaker"
    if seconds is None or math.isnan(seconds):
        return "bad_duration"
    if seconds < 0.3:
        return "too_short"
    if seconds > 30:  # Whisper's window
        return "too_long"
    return None


def assign_splits(df, hours, seed, max_speaker_s):
    """Give whole speakers to test, validation and train until each has its hours."""
    order = df.sample(frac=1, random_state=seed)
    used = order.groupby("speaker_id")["duration"].cumsum() <= max_speaker_s
    order = order[used]
    seconds = order.groupby("speaker_id")["duration"].sum()
    speakers = iter(np.random.default_rng(seed).permutation(sorted(seconds.index)))
    split_of = {}
    for name in SPLITS:
        total, target = 0.0, hours[name] * 3600
        while total < target:
            speaker = next(speakers, None)
            if speaker is None:
                raise ValueError(f"Not enough data for {name}: got {total / 3600:.2f} h of {hours[name]} h. "
                                 "Load more files or raise max_speaker_s.")
            split_of[speaker] = name
            total += seconds[speaker]
    return order["speaker_id"].map(split_of).reindex(df.index).fillna("unused").rename("split")


def _keys(texts):
    # Lenient cleaning, so a sentence that differs only in spelling is still caught.
    return pd.Series(list(texts), dtype=object).map(normalize_lenient)


def drop_shared_sentences(df, text_column, external_test):
    """Mark a clip unused if its sentence is in a higher-priority split or in an external test set."""
    out = df.copy()
    keys = pd.Series(_keys(out[text_column]).to_numpy(), index=out.index)
    seen = set(_keys(external_test))
    for name in SPLITS:
        rows = out["split"] == name
        if name != "test":
            out.loc[rows & keys.isin(seen), "split"] = "unused"
        seen |= set(keys[rows])
    return out


def check_leakage(df, text_column, external_test):
    """Raise if any speaker or sentence is shared between splits. Returns the sizes it checked."""
    speakers, texts = {}, {}
    for name in SPLITS:
        part = df[df["split"] == name]
        speakers[name], texts[name] = set(part["speaker_id"]), set(_keys(part[text_column]))
    problems = []
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            for kind, sets in (("speakers", speakers), ("sentences", texts)):
                if shared := sets[a] & sets[b]:
                    problems.append(f"{len(shared)} {kind} in both {a} and {b}")
    external = set(_keys(external_test))
    for name in ("validation", "train"):
        if shared := external & texts[name]:
            problems.append(f"{len(shared)} sentences in both external test and {name}")
    if problems:
        raise ValueError("Leakage: " + "; ".join(problems))
    if empty := [name for name in SPLITS if not speakers[name]]:
        raise ValueError(f"Nothing to check, empty splits: {empty}")
    return {name: {"speakers": len(speakers[name]), "sentences": len(texts[name])} for name in SPLITS}


def decode_audio(cell):
    """Undecoded Hugging Face audio cell -> mono float32 at 16 kHz."""
    import librosa
    import soundfile as sf

    source = io.BytesIO(cell["bytes"]) if cell.get("bytes") else cell["path"]
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)
