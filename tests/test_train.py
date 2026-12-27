import json

import numpy as np
import pytest

from sivi_stt.normalize import clean_target


def test_training_text_joins_split_vowels_and_keeps_the_rest():
    assert clean_target("ड्र\u093e\u0945इंग  हाँ,\u200d ज़रा ") == "ड्र\u0949इंग हाँ, ज़रा"


torch = pytest.importorskip("torch")
from transformers import WhisperConfig, WhisperForConditionalGeneration  # noqa: E402

from sivi_stt import train as T  # noqa: E402


def test_collate_hides_padding_and_drops_the_start_token():
    batch = T.collate([{"input_features": np.zeros((2, 4), "float32"), "labels": [9, 5, 6, 7]},
                       {"input_features": np.zeros((2, 4), "float32"), "labels": [9, 5]}], start_id=9)
    assert batch["labels"].tolist() == [[5, 6, 7], [5, -100, -100]]
    assert batch["input_features"].shape == (2, 2, 4)


class FakeProcessor:
    """Two letters of text = two tokens; enough to run the real training loop."""
    class tokenizer:
        pad_token_id = 0

        @staticmethod
        def batch_decode(ids, skip_special_tokens=True):
            return [" ".join(str(int(i)) for i in row if i > 9) for row in ids]

    def save_pretrained(self, path):
        pass


def tiny_model():
    torch.manual_seed(0)
    model = WhisperForConditionalGeneration(WhisperConfig(
        vocab_size=50, d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=16, decoder_ffn_dim=16, num_mel_bins=4, max_source_positions=20, max_target_positions=20,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=3, suppress_tokens=None, begin_suppress_tokens=None))
    model.generation_config.update(pad_token_id=0, eos_token_id=2, decoder_start_token_id=3, max_length=8)
    return model


DATA = [{"input_features": np.full((4, 40), i, "float32"), "labels": [3, 10 + i, 11, 2]} for i in range(8)]


def run(out, steps, resume=None):
    keeper = T.Keeper(out, FakeProcessor())
    trainer = T.train(tiny_model(), FakeProcessor(), DATA, DATA[:4], out, keeper, steps=steps, eval_every=2, warmup=1,
                      batch_size=2, resume=resume, workers=0, max_tokens=8)
    return trainer, keeper


def test_training_saves_the_best_model_and_can_resume(tmp_path):
    _, keeper = run(tmp_path, 4)
    score = json.loads((tmp_path / "best" / "score.json").read_text())
    assert score["wer"] == keeper.best and (tmp_path / "best" / "model.safetensors").exists()

    last = T.restore(tmp_path)
    assert last.endswith("checkpoint-4")
    trainer, keeper = run(tmp_path, 6, resume=last)
    assert trainer.state.global_step == 6
    assert keeper.best <= score["wer"]


def test_restore_starts_fresh_when_nothing_is_saved(tmp_path):
    assert T.restore(tmp_path / "new") is None


def test_restore_from_the_hub(tmp_path, monkeypatch):
    def fake_download(repo, allow_patterns, local_dir, token):
        folder = local_dir / "last-checkpoint"
        folder.mkdir(parents=True)
        (folder / "trainer_state.json").write_text('{"global_step": 250}')
    monkeypatch.setattr(T, "snapshot_download", fake_download)
    assert T.restore(tmp_path, "me/repo", "token").endswith("checkpoint-250")


def test_failed_upload_does_not_stop_training(tmp_path, monkeypatch, capsys):
    class Broken:
        def __init__(self, token): pass
        def upload_folder(self, **kwargs): raise OSError("no network")
    monkeypatch.setattr(T, "HfApi", Broken)
    T.Keeper(tmp_path, FakeProcessor(), "me/repo", "token").upload(tmp_path, "best")
    assert "no network" in capsys.readouterr().out
