"""Hindi text cleaning for scoring. Use the same function on reference and prediction."""
import re
import unicodedata

from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

_INDIC = IndicNormalizerFactory().get_normalizer("hi")
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_NUKTA = "\u093c"
_HALANT = "\u094d"
_ANUSVARA = "\u0902"
_CHANDRABINDU = "\u0901"
# Vowels typed as two signs that look the same as the single sign. IndicVoices has some; NFC does not join them.
_SPLIT_VOWELS = {"\u093e\u0945": "\u0949", "\u093e\u0947": "\u094b", "\u093e\u0948": "\u094c", "\u0905\u093e": "\u0906"}
# A nasal letter + halant before a consonant of its own class sounds like anusvara.
_NASAL_CLASSES = {"ङ": "कखगघ", "ञ": "चछजझ", "ण": "टठडढ", "न": "तथदध", "म": "पफबभ"}


def clean_target(text) -> str:
    """Fix only how the text is typed. Used for training text, and as the first step of scoring."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")  # zero-width characters
    for split, single in _SPLIT_VOWELS.items():
        text = text.replace(split, single)
    return " ".join(text.split())


def normalize_strict(text) -> str:
    """Main score: remove formatting differences only. Keeps matras, nukta and chandrabindu."""
    if not isinstance(text, str):
        return ""
    text = clean_target(text)
    # Guard against two lossy Indic NLP rules:
    text = text.replace("\u0972", "\u0905\u0945")  # it would turn ॲ into ए
    text = re.sub(r":(?![\u0900-\u097f])", " ", text)  # it would turn "समय:" into "समयः"
    text = _INDIC.normalize(text).translate(_DIGITS).lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)  # keep only decimal points
    text = "".join(" " if c != "." and unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def normalize_lenient(text) -> str:
    """Second score: also merge accepted spelling variants (हिन्दी/हिंदी, हाँ/हां, ज़रा/जरा)."""
    text = normalize_strict(text).replace(_CHANDRABINDU, _ANUSVARA)
    for nasal, consonants in _NASAL_CLASSES.items():
        text = re.sub(f"{nasal}{_HALANT}(?=[{consonants}])", _ANUSVARA, text)
    return re.sub(f"(?<![डढ]){_NUKTA}", "", text)  # ड़ and ढ़ are separate letters


def whisper_basic(text) -> str:
    """Whisper's own normalizer. It deletes matras: use only to demonstrate the gap."""
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer

    return BasicTextNormalizer()(text).strip()
