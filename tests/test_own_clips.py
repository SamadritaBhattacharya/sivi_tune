import pytest

from sivi_stt.normalize import normalize_strict
from sivi_stt.own_clips import CLIPS, find_clips


def test_only_mistakes_have_a_corrected_version_that_lines_up_word_by_word():
    for kind, said, corrected in CLIPS.values():
        assert bool(corrected) == (kind == "mistake")
        if corrected:
            said, corrected = normalize_strict(said).split(), normalize_strict(corrected).split()
            assert len(said) == len(corrected) and said != corrected


def test_find_clips(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("01.m4a", "sub/2.WAV", "99.wav", "notes.txt", "voice.mp3"):
        (tmp_path / name).touch()
    assert {n: p.name for n, p in find_clips(tmp_path).items()} == {1: "01.m4a", 2: "2.WAV"}


def test_two_files_for_one_clip_are_refused(tmp_path):
    (tmp_path / "1.wav").touch()
    (tmp_path / "01.m4a").touch()
    with pytest.raises(ValueError):
        find_clips(tmp_path)
