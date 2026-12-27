import io

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from sivi_stt.data import assign_splits, check_leakage, decode_audio, drop_reason, drop_shared_sentences, shard_files


def test_shards_are_spread_and_unique():
    files = shard_files(4)
    assert files[0] == "hindi/train-00000-of-00082.parquet"
    assert files[-1] == "hindi/train-00081-of-00082.parquet"
    assert len(set(files)) == 4


GOOD = {"text": "राम गया", "duration": 3.0, "speaker_id": "s1"}


@pytest.mark.parametrize(
    "change, reason",
    [({}, None), ({"text": ""}, "empty_text"), ({"text": "।"}, "empty_text"), ({"text": None}, "empty_text"),
     ({"text": "राम <unintelligible> गया"}, "tag"), ({"text": "राम [noise]"}, "tag"),
     ({"speaker_id": None}, "no_speaker"), ({"speaker_id": " "}, "no_speaker"),
     ({"duration": 0.1}, "too_short"), ({"duration": 30.5}, "too_long"),
     ({"duration": float("nan")}, "bad_duration"), ({"text": "हाँ", "duration": 0.5}, None)],
)
def test_drop_reason(change, reason):
    assert drop_reason({**GOOD, **change}, "text") == reason


def _speakers(n=60, clips=10, seconds=6.0):
    return pd.DataFrame([{"speaker_id": f"s{s}", "duration": seconds, "text": f"वाक्य {s} {c}"}
                         for s in range(n) for c in range(clips)])


HOURS = {"test": 0.1, "validation": 0.1, "train": 0.5}


def test_each_speaker_is_in_one_split():
    df = _speakers()
    df["split"] = assign_splits(df, HOURS, seed=42, max_speaker_s=600)
    assert df[df.split != "unused"].groupby("speaker_id").split.nunique().max() == 1


def test_splits_reach_requested_hours():
    df = _speakers()
    df["split"] = assign_splits(df, HOURS, seed=42, max_speaker_s=600)
    got = df.groupby("split").duration.sum() / 3600
    for name, hours in HOURS.items():
        assert hours <= got[name] < hours + 0.02


def test_splits_are_repeatable_and_seeded():
    df = _speakers()
    a, b, c = (assign_splits(df, HOURS, seed=s, max_speaker_s=600) for s in (42, 42, 7))
    assert a.equals(b) and not a.equals(c)


def test_long_speaker_is_capped():
    df = pd.concat([_speakers(), pd.DataFrame({"speaker_id": "big", "duration": 6.0, "text": [f"बड़ा {i}" for i in range(500)]})],
                   ignore_index=True)
    df["split"] = assign_splits(df, {"test": 0.1, "validation": 0.1, "train": 0.8}, seed=42, max_speaker_s=60)
    assert df[df.split != "unused"].groupby("speaker_id").duration.sum().max() <= 60


def test_not_enough_data_is_an_error():
    with pytest.raises(ValueError, match="train"):
        assign_splits(_speakers(n=5), {"test": 0.05, "validation": 0.02, "train": 50}, seed=42, max_speaker_s=600)


def _split_df(rows):
    return pd.DataFrame(rows, columns=["speaker_id", "text", "split"])


def test_shared_sentences_leave_the_lower_priority_split():
    df = _split_df([("a", "राम गया।", "train"), ("b", "राम गया", "test"), ("c", "नया वाक्य", "train"),
                    ("d", "बाहरी वाक्य!", "validation"), ("e", "एक बात", "validation"), ("f", "एक बात", "train")])
    out = drop_shared_sentences(df, "text", external_test=["बाहरी वाक्य"])
    assert out.split.tolist() == ["unused", "test", "train", "unused", "validation", "unused"]
    check_leakage(out, "text", external_test=["बाहरी वाक्य"])


@pytest.mark.parametrize(
    "rows, external",
    [([("a", "एक", "train"), ("a", "दो", "test")], []),
     ([("a", "राम गया।", "train"), ("b", "राम गया", "test")], []),
     ([("a", "हिन्दी", "train"), ("b", "हिंदी", "validation")], []),
     ([("a", "राम गया", "train"), ("b", "दो", "test")], ["राम गया।"])],
)
def test_leak_stops_the_run(rows, external):
    with pytest.raises(ValueError, match="Leakage"):
        check_leakage(_split_df(rows), "text", external_test=external)


def test_leakage_check_needs_all_data():
    with pytest.raises(ValueError, match="empty"):
        check_leakage(_split_df([("a", "एक", "train")]), "text", external_test=[])


def test_decode_audio_gives_16k_mono():
    buf = io.BytesIO()
    sf.write(buf, np.zeros((48000, 2), dtype="float32"), 48000, format="WAV")
    out = decode_audio({"bytes": buf.getvalue(), "path": None})
    assert out.shape == (16000,) and out.dtype == np.float32
