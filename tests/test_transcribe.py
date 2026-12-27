from sivi_stt.transcribe import SETTINGS, batches


def test_long_clips_are_decoded_alone():
    got = batches([10, 500, 20, 30, 40], batch_size=2, limit=100)
    assert got == [([0, 2], False), ([3, 4], False), ([1], True)]


def test_plain_setting_never_samples():
    assert SETTINGS["plain"]["temperature"] == 0.0
    assert "compression_ratio_threshold" not in SETTINGS["plain"]


def test_loop_threshold_is_above_normal_hindi():
    assert SETTINGS["anti_loop"]["compression_ratio_threshold"] == 1.8
    assert SETTINGS["anti_loop"]["temperature"][0] == 0.0


def test_retries_are_limited():
    # A looping clip runs to the token limit on every try, so each retry is expensive.
    assert len(SETTINGS["anti_loop"]["temperature"]) == 3
