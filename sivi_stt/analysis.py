"""Failure flags and the results table."""
import re

from sivi_stt.normalize import normalize_lenient, normalize_strict, whisper_basic
from sivi_stt.scoring import bootstrap_wer, cer, score_rows, wer


def is_loop(text) -> bool:
    """The same 1-6 words at least 5 times in a row, or the same letters at least 6 times in a row."""
    text = normalize_strict(text)
    words = r"(?:^| )(\S+(?: \S+){0,5}?)(?: \1){4,}(?: |$)"
    letters = r"([^\d\s]{2,10}?)\1{5,}"
    return bool(re.search(words, text) or re.search(letters, text))


def _letters(text):
    hindi = len(re.findall(r"[\u0904-\u0939\u0958-\u0961\u0972]", text))
    latin = len(re.findall(r"[a-z]", text))
    return hindi, latin


def output_flags(ref, hyp) -> dict:
    """What went wrong in one clip, beyond ordinary word errors."""
    ref, hyp = normalize_strict(ref), normalize_strict(hyp)
    hindi, latin = _letters(hyp)
    ref_hindi, ref_latin = _letters(ref)
    other = sum(c.isalpha() and not ("\u0900" <= c <= "\u097f") and not c.isascii() for c in hyp)
    return {
        "empty": bool(ref) and not hyp,
        "invented": bool(hyp) and not ref,
        "loop": is_loop(hyp) and not is_loop(ref),
        "other_script": other > 0,
        "latin": latin > hindi and ref_hindi >= ref_latin and bool(ref),  # translated or romanised
    }


def _raw(text):
    return text if isinstance(text, str) else ""


def summarize(df, n=2000, seed=42) -> dict:
    """One results row. df needs ref, hyp and group (sentence or speaker, for the interval)."""
    strict = score_rows(df["ref"], df["hyp"], normalize_strict)
    low, high = bootstrap_wer(strict, df["group"], n=n, seed=seed)
    flags = [output_flags(r, h) for r, h in zip(df["ref"], df["hyp"])]
    return {
        "clips": len(df),
        "WER": wer(strict), "WER low": low, "WER high": high, "CER": cer(strict),
        "WER lenient": wer(score_rows(df["ref"], df["hyp"], normalize_lenient)),
        "WER raw": wer(score_rows(df["ref"], df["hyp"], _raw)),
        "WER whisper-normalizer": wer(score_rows(df["ref"], df["hyp"], lambda t: whisper_basic(_raw(t)))),
        "loops": sum(f["loop"] for f in flags), "empty": sum(f["empty"] for f in flags),
        "latin": sum(f["latin"] for f in flags), "other script": sum(f["other_script"] for f in flags),
    }
