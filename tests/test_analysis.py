import pandas as pd
import pytest

from sivi_stt.analysis import is_loop, output_flags, summarize


@pytest.mark.parametrize(
    "text, loop",
    [("हाँ " * 10, True), ("मैं घर " * 6, True), ("राम गया " + "और " * 8, True), ("हाहाहाहाहाहाहाहा", True),
     ("राम घर गया और सो गया", False), ("हाँ हाँ ठीक है", False), ("धीरे धीरे चलो", False), ("100000000 लोग", False), ("", False)],
)
def test_is_loop(text, loop):
    assert is_loop(text) is loop


@pytest.mark.parametrize(
    "ref, hyp, flags",
    [("राम गया", "राम गया", set()),
     ("राम गया", "", {"empty"}),
     ("", "धन्यवाद", {"invented"}),
     ("राम गया", "हाँ " * 10, {"loop"}),
     ("हाँ " * 10, "हाँ " * 10, set()),
     ("राम गया", "رام گیا", {"other_script"}),
     ("राम घर गया", "ram went home", {"latin"}),
     ("app खोलो", "app खोलो", set()),
     ("मैं ऐप खोल रहा हूँ", "मैं app खोल रहा हूँ", set())],
)
def test_output_flags(ref, hyp, flags):
    assert {k for k, v in output_flags(ref, hyp).items() if v} == flags


def test_summary_reports_every_score():
    df = pd.DataFrame({"ref": ["मैं हिंदी बोलता हूँ।", "२५ लोग"], "hyp": ["मैं हिन्दी बोलता हूं", "25 लोग"], "group": ["a", "b"]})
    row = summarize(df, n=100)
    assert row["clips"] == 2
    assert row["WER"] == pytest.approx(2 / 6)
    assert row["WER lenient"] == 0
    assert row["WER raw"] == pytest.approx(3 / 6)
    assert row["WER low"] <= row["WER"] <= row["WER high"]
    assert 0 < row["CER"] < row["WER"]
    assert row["loops"] == 0


def test_summary_survives_a_csv_round_trip(tmp_path):
    # Empty predictions come back from CSV as NaN.
    df = pd.DataFrame({"ref": ["राम गया", "सीता गई"], "hyp": ["", "सीता गई"], "group": ["a", "b"]})
    df.to_csv(tmp_path / "p.csv", index=False)
    assert summarize(pd.read_csv(tmp_path / "p.csv"), n=50)["WER"] == summarize(df, n=50)["WER"] == 0.5
