import pytest

from sivi_stt.normalize import normalize_lenient, normalize_strict, whisper_basic


def test_strict_keeps_matras():
    text = "मैं हिंदी में बात करती हूँ"
    assert normalize_strict(text) == text


def test_whisper_basic_destroys_matras():
    # This is the scoring trap. It is only used to show the gap.
    assert whisper_basic("मैं हिंदी में बात करती हूँ") == "म ह द म ब त करत ह"


@pytest.mark.parametrize(
    "raw, clean",
    [
        ("राम गया।", "राम गया"),
        ("राम गया|", "राम गया"),
        ("“क्या?”  हाँ!", "क्या हाँ"),
        ("रातों-रात", "रातों रात"),
        ("  राम \n गया ", "राम गया"),
        ("App खोलो", "app खोलो"),
        ("का\u200dम\u200b", "काम"),
        ("\u0958लम", "क\u093cलम"),  # two encodings of the same letter
        ("२५ लोग", "25 लोग"),
        ("800,000 सैनिक", "800000 सैनिक"),
        ("8,00,000 सैनिक", "800000 सैनिक"),
        ("6.5 की", "6.5 की"),
        ("5, 6", "5 6"),
        ("25. राम", "25 राम"),
        ("दु:ख", "दुःख"),
        ("समय: 5", "समय 5"),  # colon at word end is punctuation, not visarga
        ("\u0972प", "\u0905\u0945प"),  # ॲप must not become एप
        ("", ""),
        ("।?!", ""),
        (None, ""),
        (float("nan"), ""),
    ],
)
def test_strict_cases(raw, clean):
    assert normalize_strict(raw) == clean


@pytest.mark.parametrize("a, b", [("हाँ", "हां"), ("हिन्दी", "हिंदी"), ("ज़रा", "जरा"), ("25", "पच्चीस")])
def test_strict_keeps_spelling_differences(a, b):
    assert normalize_strict(a) != normalize_strict(b)


@pytest.mark.parametrize(
    "a, b",
    [("हाँ", "हां"), ("हिन्दी", "हिंदी"), ("सम्बन्ध", "संबंध"), ("अण्डा", "अंडा"),
     ("पञ्च", "पंच"), ("गङ्गा", "गंगा"), ("ज़रा", "जरा")],
)
def test_lenient_merges_accepted_spellings(a, b):
    assert normalize_lenient(a) == normalize_lenient(b)


@pytest.mark.parametrize(
    "a, b",
    [("पड़ा", "पडा"), ("पढ़ा", "पढा"), ("जन्म", "जंम"), ("दिन", "दीन"),
     ("काना", "खाना"), ("डाल", "दाल"), ("25", "पच्चीस")],
)
def test_lenient_keeps_real_differences(a, b):
    assert normalize_lenient(a) != normalize_lenient(b)


@pytest.mark.parametrize("fn", [normalize_strict, normalize_lenient])
@pytest.mark.parametrize("text", ["दु:ख, समय: 5", "\u0972प २,५००।", "सम्बन्ध ज़रा हाँ"])
def test_cleaning_twice_changes_nothing(fn, text):
    assert fn(fn(text)) == fn(text)


@pytest.mark.parametrize("fn", [normalize_strict, normalize_lenient])
@pytest.mark.parametrize(
    "split, single",
    [("\u0921\u094d\u0930\u093e\u0945\u0907\u0902\u0917", "\u0921\u094d\u0930\u0949\u0907\u0902\u0917"),
     ("\u0915\u093e\u0947", "\u0915\u094b"), ("\u0915\u093e\u0948", "\u0915\u094c"), ("\u0905\u093e\u092a", "\u0906\u092a")],
)
def test_vowels_typed_as_two_signs_match_the_single_sign(fn, split, single):
    assert fn(split) == fn(single)
