"""Our own test recordings: what is read aloud in each file (01.m4a, 02.m4a, ...), and how files are read."""
import subprocess
from pathlib import Path

import numpy as np

# number: (type, exactly what is said, the grammatical version when the mistake is deliberate)
# English words are in Hindi script, as in the training data.
CLIPS = {
    1: ("normal", "मैं कल सुबह बाज़ार जाऊँगा", ""),
    2: ("normal", "आज मौसम बहुत अच्छा है", ""),
    3: ("normal", "मेरे घर के पास एक बड़ा बगीचा है", ""),
    4: ("normal", "मुझे चाय के साथ बिस्कुट खाना पसंद है", ""),
    5: ("hinglish", "कल मेरी मीटिंग है इसलिए मैं लेट आऊँगा", ""),
    6: ("hinglish", "मुझे अपनी इंग्लिश इम्प्रूव करनी है", ""),
    7: ("hinglish", "प्लीज़ मुझे यह फाइल ईमेल कर दो", ""),
    8: ("hinglish", "मैंने इंटरव्यू के लिए बहुत प्रैक्टिस की है", ""),
    9: ("hinglish", "मेरा फोन चार्ज नहीं हो रहा है", ""),
    10: ("mistake", "मेरा बहन स्कूल जाता है", "मेरी बहन स्कूल जाती है"),
    11: ("mistake", "वह लड़की बहुत अच्छा गाता है", "वह लड़की बहुत अच्छा गाती है"),
    12: ("mistake", "हम लोग कल दिल्ली जाएगा", "हम लोग कल दिल्ली जाएँगे"),
    13: ("mistake", "मेरे पास दो किताब है", "मेरे पास दो किताबें हैं"),
    14: ("mistake", "उसने खाना खाया हूँ", "उसने खाना खाया है"),
    15: ("mistake", "यह मेरा किताब है", "यह मेरी किताब है"),
    16: ("number", "मेरी उम्र पच्चीस साल है", ""),
    17: ("number", "ट्रेन शाम को साढ़े सात बजे आएगी", ""),
    18: ("name", "मेरा दोस्त राहुल जयपुर में रहता है", ""),
    19: ("short", "हाँ", ""),
    20: ("short", "ठीक है", ""),
    21: ("noise", "मैं कल सुबह बाज़ार जाऊँगा", ""),
    22: ("noise", "कल मेरी मीटिंग है इसलिए मैं लेट आऊँगा", ""),
}
AUDIO = {".m4a", ".mp3", ".wav", ".ogg", ".opus", ".aac", ".flac", ".webm", ".mp4", ".amr", ".3gp"}


def find_clips(folder) -> dict:
    """{number: path} for files named 1.m4a, 01.wav and so on, anywhere under folder."""
    found = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() in AUDIO and path.stem.isdecimal() and int(path.stem) in CLIPS:
            number = int(path.stem)
            if number in found:
                raise ValueError(f"Two files for clip {number}: {found[number]} and {path}")
            found[number] = path
    return found


def read_audio(path):
    """Any audio file as float32, mono, 16 kHz."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"]
    return np.frombuffer(subprocess.run(command, capture_output=True, check=True).stdout, dtype="float32").copy()
