import math

import jiwer
import numpy as np
import pytest

from sivi_stt.normalize import normalize_strict
from sivi_stt.scoring import bootstrap_wer, bootstrap_wer_diff, cer, score_rows, wer


def test_counts_each_error_type():
    rows = score_rows(["राम घर गया", "राम गया", "राम गया"], ["राम घर आया", "राम", "राम घर गया"], normalize_strict)
    assert rows[["w_sub", "w_del", "w_ins"]].values.tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert wer(rows) == pytest.approx(3 / 7)


def test_matches_jiwer():
    refs = ["मैं घर जा रहा हूँ", "यह किताब अच्छी है", "वह कल आएगा"]
    hyps = ["मैं घर जा रही हूं", "किताब बहुत अच्छी है", "वह कल कल आएगा"]
    rows = score_rows(refs, hyps, normalize_strict)
    assert wer(rows) == pytest.approx(jiwer.wer(refs, hyps))
    assert cer(rows) == pytest.approx(jiwer.cer(refs, hyps))


def test_same_cleaning_on_both_sides():
    assert wer(score_rows(["२५ लोग।"], ["25 लोग"], normalize_strict)) == 0


def test_invented_text_on_silence_counts_as_insertions():
    rows = score_rows(["", "राम गया"], ["धन्यवाद दोस्तों", "राम गया"], normalize_strict)
    assert rows.w_ins.tolist() == [2, 0]
    assert wer(rows) == 1.0


def test_only_silence_has_no_wer():
    assert math.isnan(wer(score_rows([""], ["धन्यवाद"], normalize_strict)))


def test_empty_prediction_is_all_deletions():
    assert wer(score_rows(["राम घर गया"], [""], normalize_strict)) == 1.0


def test_length_mismatch_is_an_error():
    with pytest.raises(ValueError):
        score_rows(["राम"], [], normalize_strict)


def _mixed_rows(n=40):
    return score_rows(["राम घर गया"] * n, ["राम घर गया", "राम घर आया"] * (n // 2), normalize_strict)


def test_interval_contains_score_and_is_repeatable():
    rows = _mixed_rows()
    low, high = bootstrap_wer(rows, range(40), n=500, seed=1)
    assert low < wer(rows) < high
    assert (low, high) == bootstrap_wer(rows, range(40), n=500, seed=1)


def test_repeated_groups_widen_the_interval():
    rows = score_rows(["राम घर गया"] * 40, ["राम घर गया"] * 20 + ["राम घर आया"] * 20, normalize_strict)
    alone = np.ptp(bootstrap_wer(rows, range(40), n=1000, seed=1))
    grouped = np.ptp(bootstrap_wer(rows, [i // 10 for i in range(40)], n=1000, seed=1))
    assert grouped > alone * 1.5


def test_paired_difference_is_b_minus_a():
    base = score_rows(["राम घर गया"] * 10, ["राम घर आया"] * 10, normalize_strict)
    tuned = score_rows(["राम घर गया"] * 10, ["राम घर गया"] * 10, normalize_strict)
    assert bootstrap_wer_diff(base, tuned, range(10), n=200, seed=1) == pytest.approx((-1 / 3, -1 / 3))


def test_paired_difference_rejects_different_clips():
    a = score_rows(["राम गया"], ["राम"], normalize_strict)
    b = score_rows(["सीता गई"], ["सीता"], normalize_strict)
    with pytest.raises(ValueError):
        bootstrap_wer_diff(a, b, [0], n=10, seed=1)
