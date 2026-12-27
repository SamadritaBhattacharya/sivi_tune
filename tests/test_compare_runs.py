import pandas as pd
import pytest

from scripts.compare_runs import compare, load_pair, spoken_or_standard, word_pairs


def _save(path, clips, hyps, refs=("घर गया", "वह आया")):
    pd.DataFrame({"clip": clips, "ref": refs, "group": clips, "condition": "x", "hyp": hyps}).to_csv(path, index=False)
    return path


def test_clips_are_matched_by_id_not_by_row_order(tmp_path):
    a = _save(tmp_path / "a.csv", ["1", "2"], ["गर गया", "वह आया"])
    b = _save(tmp_path / "b.csv", ["2", "1"], ["वह आया", "घर गया"], refs=("वह आया", "घर गया"))
    table, clips = compare(load_pair(a, b))
    row = table.iloc[0]
    assert (row["WER a"], row["WER b"], row["better"], row["worse"], row["same"]) == (0.25, 0, 1, 0, 1)
    assert clips["errors_a"].tolist() == [1, 0]


def test_different_clips_are_refused(tmp_path):
    a = _save(tmp_path / "a.csv", ["1", "2"], ["घर", "वह"])
    b = _save(tmp_path / "b.csv", ["1", "3"], ["घर", "वह"])
    with pytest.raises(ValueError):
        load_pair(a, b)


def test_word_pairs():
    assert word_pairs(["मेरा घर था"], ["मेरा गर ता"]) == {("घर", "गर"): 1, ("था", "ता"): 1}


def test_spoken_or_standard():
    ref, spoken = "बहुत अच्छा घर", "बहोत अच्छा घर"
    hyps = ["बहुत अच्छा", "बहोत अच्छा घर", "बस अच्छा घर"]
    assert spoken_or_standard([ref] * 3, [spoken] * 3, hyps) == {"standard": 1, "spoken": 1, "neither": 1}
