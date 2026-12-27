"""Fine-tune Whisper. The best model and the last checkpoint are copied to the Hugging Face Hub."""
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint

from sivi_stt.normalize import normalize_strict
from sivi_stt.scoring import cer, score_rows, wer

MAX_LABELS = 448  # Whisper's limit


class Clips(torch.utils.data.Dataset):
    """Reads audio only when needed. get_audio(row) -> float32 at 16 kHz. Clips with too much text are skipped."""

    def __init__(self, rows, texts, get_audio, processor):
        labels = processor.tokenizer(list(texts)).input_ids
        self.items = [(r, ids) for r, ids in zip(rows, labels) if len(ids) <= MAX_LABELS]
        self.skipped = len(labels) - len(self.items)
        self.get_audio, self.extract = get_audio, processor.feature_extractor

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        row, labels = self.items[i]
        features = self.extract(self.get_audio(row), sampling_rate=16000, return_tensors="np").input_features[0]
        return {"input_features": features, "labels": labels}


def collate(batch, start_id):
    # The model adds the start token itself. -100 means "do not count this position in the loss".
    labels = [b["labels"][1:] if b["labels"][0] == start_id else b["labels"] for b in batch]
    longest = max(map(len, labels))
    return {"input_features": torch.from_numpy(np.stack([b["input_features"] for b in batch])),
            "labels": torch.tensor([ids + [-100] * (longest - len(ids)) for ids in labels])}


def metrics_with(tokenizer):
    def compute(prediction):
        texts = [tokenizer.batch_decode(np.where(ids < 0, tokenizer.pad_token_id, ids), skip_special_tokens=True)
                 for ids in (prediction.label_ids, prediction.predictions)]
        rows = score_rows(*texts, normalize_strict)
        return {"wer": wer(rows), "cer": cer(rows)}
    return compute


class Keeper(TrainerCallback):
    """Keeps the model with the lowest validation WER in out/best, and copies progress to the Hub."""

    def __init__(self, out, processor, repo=None, token=None):
        self.out, self.processor, self.repo, self.token = Path(out), processor, repo, token
        score = self.out / "best" / "score.json"
        self.best = json.loads(score.read_text())["wer"] if score.exists() else float("inf")

    def upload(self, folder, name):
        if not self.repo:
            return
        try:
            HfApi(token=self.token).upload_folder(repo_id=self.repo, folder_path=folder, path_in_repo=name)
        except Exception as error:  # a network problem should not end hours of training
            print(f"Upload of {name} failed, training continues: {error}")

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        if metrics["eval_wer"] < self.best:
            self.best = metrics["eval_wer"]
            folder = self.out / "best"
            model.save_pretrained(folder)
            self.processor.save_pretrained(folder)
            (folder / "score.json").write_text(json.dumps({"wer": self.best, "step": state.global_step}))
            print(f"New best: validation WER {self.best:.3f} at step {state.global_step}")
            self.upload(folder, "best")

    def on_save(self, args, state, control, **kwargs):
        self.upload(self.out / f"checkpoint-{state.global_step}", "last-checkpoint")


def restore(out, repo=None, token=None):
    """Path of the checkpoint to continue from (this session's, else the Hub's), or None to start fresh."""
    out = Path(out)
    if out.exists() and (last := get_last_checkpoint(out)):
        return last
    if repo:
        snapshot_download(repo, allow_patterns=["last-checkpoint/*", "best/*"], local_dir=out, token=token)
        folder = out / "last-checkpoint"
        if folder.exists():
            step = json.loads((folder / "trainer_state.json").read_text())["global_step"]
            return str(folder.rename(out / f"checkpoint-{step}"))
    return None


def train(model, processor, train_set, val_set, out, keeper, steps, eval_every, warmup,
          lr=1e-5, batch_size=16, seed=42, resume=None, workers=2, max_tokens=225):
    args = Seq2SeqTrainingArguments(
        output_dir=str(out), max_steps=steps, learning_rate=lr, warmup_steps=warmup, seed=seed,
        per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size,
        fp16=torch.cuda.is_available(), gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps", eval_steps=eval_every, save_strategy="steps", save_steps=eval_every, save_total_limit=1,
        predict_with_generate=True, generation_max_length=max_tokens, logging_steps=25, report_to="none",
        remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=workers)
    start_id = model.config.decoder_start_token_id
    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=train_set, eval_dataset=val_set,
        data_collator=lambda batch: collate(batch, start_id),
        compute_metrics=metrics_with(processor.tokenizer), callbacks=[keeper])
    trainer.train(resume_from_checkpoint=resume)
    return trainer
