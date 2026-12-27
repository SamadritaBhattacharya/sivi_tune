"""Run a Whisper model with fixed decoding settings."""
import time

SAMPLE_RATE = 16000
WINDOW = 30 * SAMPLE_RATE

# 1.35 is the usual loop threshold, but Hindi text repeats more token bytes than English:
# 18.5% of correct FLEURS Hindi *training* sentences exceed 1.35, and 0.15% exceed 1.8.
SETTINGS = {
    "plain": {"temperature": 0.0},
    "anti_loop": {"temperature": (0.0, 0.4, 0.8), "compression_ratio_threshold": 1.8},
}


def batches(lengths, batch_size, limit=WINDOW):
    """(clip numbers, is_long) pairs. Clips over Whisper's 30 s window are decoded alone."""
    short = [i for i, n in enumerate(lengths) if n <= limit]
    long = [i for i, n in enumerate(lengths) if n > limit]
    return [(short[i:i + batch_size], False) for i in range(0, len(short), batch_size)] + [([i], True) for i in long]


def load(name, revision=None):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    gpu = torch.cuda.is_available()
    model = WhisperForConditionalGeneration.from_pretrained(
        name, revision=revision, dtype=torch.float16 if gpu else torch.float32)
    return model.to("cuda" if gpu else "cpu").eval(), WhisperProcessor.from_pretrained(name, revision=revision)


def transcribe(model, processor, audios, setting, language="hi", batch_size=16, seed=42):
    """Returns (texts, seconds taken). audios: float32 arrays at 16 kHz."""
    import torch

    torch.manual_seed(seed)  # anti_loop samples when it retries
    texts = [""] * len(audios)
    start = time.perf_counter()
    for numbers, is_long in batches([len(a) for a in audios], batch_size):
        extra = {"truncation": False, "padding": "longest"} if is_long else {}
        inputs = processor.feature_extractor([audios[i] for i in numbers], sampling_rate=SAMPLE_RATE,
                                             return_tensors="pt", return_attention_mask=True, **extra)
        with torch.inference_mode():
            ids = model.generate(
                inputs.input_features.to(model.device, model.dtype), attention_mask=inputs.attention_mask.to(model.device),
                language=language, task="transcribe", num_beams=1, return_timestamps=is_long, **SETTINGS[setting])
        for i, text in zip(numbers, processor.batch_decode(ids, skip_special_tokens=True)):
            texts[i] = text.strip()
    return texts, time.perf_counter() - start
