"""Fine-tune a pretrained ViT on a class-folder dataset."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    Trainer,
    TrainingArguments,
)

from . import DEFAULT_MODEL, SEED
from .data import ImageFolderDataset, collate_fn, list_classes


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(eval_pred) -> dict[str, float]:
    """Accuracy plus weighted precision / recall / F1."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def train(
    data_dir: str | Path,
    out_dir: str | Path = "runs/vit",
    model_name: str = DEFAULT_MODEL,
    epochs: float = 3,
    batch_size: int = 16,
    learning_rate: float = 5e-5,
    seed: int = SEED,
) -> Path:
    """Fine-tune `model_name` on `data_dir/{train,valid}`.

    `data_dir` is the output of `split_dataset`. The best checkpoint (by
    validation accuracy) is saved to `out_dir/best-model` together with the
    image processor and the label mapping, so inference needs nothing else.
    """
    set_seed(seed)
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    train_dir, valid_dir = data_dir / "train", data_dir / "valid"

    classes = list_classes(train_dir)
    print(f"{len(classes)} classes: {classes}")

    processor = AutoImageProcessor.from_pretrained(model_name)
    train_dataset = ImageFolderDataset(train_dir, processor, classes)
    valid_dataset = ImageFolderDataset(valid_dir, processor, classes)
    print(f"train: {len(train_dataset)} images, valid: {len(valid_dataset)} images")

    model = AutoModelForImageClassification.from_pretrained(
        model_name,
        num_labels=len(classes),
        id2label={i: name for i, name in enumerate(classes)},
        label2id={name: i for i, name in enumerate(classes)},
        # The pretrained head has a different size; we train a fresh one.
        ignore_mismatched_sizes=True,
    )

    # Warm up over ~10% of training, capped, so small datasets still ramp up.
    steps_per_epoch = max(1, -(-len(train_dataset) // batch_size))
    warmup_steps = min(100, max(1, int(steps_per_epoch * epochs * 0.1)))

    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_steps=20,
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,
        report_to="none",
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
        processing_class=processor,
    )

    result = trainer.train()
    trainer.log_metrics("train", result.metrics)
    trainer.save_metrics("train", result.metrics)

    valid_metrics = trainer.evaluate()
    trainer.log_metrics("valid", valid_metrics)
    trainer.save_metrics("valid", valid_metrics)

    best_dir = out_dir / "best-model"
    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir))
    processor.save_pretrained(str(best_dir))
    (best_dir / "classes.json").write_text(json.dumps(classes, indent=2))

    # Training curves, for `vitmvp.evaluate.plot_history`.
    (out_dir / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))

    print(f"Best model saved to {best_dir}")
    return best_dir
