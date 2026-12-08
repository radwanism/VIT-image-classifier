"""Evaluate a fine-tuned model on a held-out split and draw the usual figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModelForImageClassification

from .data import ImageFolderDataset, collate_fn


def load_model(model_dir: str | Path):
    """Load a saved model, its processor and its class names."""
    model_dir = Path(model_dir)
    model = AutoModelForImageClassification.from_pretrained(model_dir)
    processor = AutoImageProcessor.from_pretrained(model_dir)
    classes_file = model_dir / "classes.json"
    if classes_file.exists():
        classes = json.loads(classes_file.read_text())
    else:
        classes = [model.config.id2label[i] for i in range(model.config.num_labels)]
    return model, processor, classes


@torch.no_grad()
def evaluate(
    model_dir: str | Path,
    test_dir: str | Path,
    out_dir: str | Path | None = None,
    batch_size: int = 16,
) -> dict:
    """Run the model over `test_dir` and report metrics + a confusion matrix.

    Returns the per-class report; writes `metrics.json` and
    `confusion_matrix.png` into `out_dir` (default: next to the model).
    """
    out_dir = Path(out_dir) if out_dir else Path(model_dir).parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, processor, classes = load_model(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    dataset = ImageFolderDataset(test_dir, processor, classes)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)

    y_true: list[int] = []
    y_pred: list[int] = []
    for batch in loader:
        logits = model(pixel_values=batch["pixel_values"].to(device)).logits
        y_pred += logits.argmax(dim=-1).cpu().tolist()
        y_true += batch["labels"].tolist()

    report = classification_report(
        y_true, y_pred, target_names=classes, output_dict=True, zero_division=0
    )
    print(classification_report(y_true, y_pred, target_names=classes, zero_division=0))
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))

    plot_confusion_matrix(y_true, y_pred, classes, out_dir / "confusion_matrix.png")
    return report


def plot_confusion_matrix(
    y_true: list[int], y_pred: list[int], classes: list[str], path: str | Path
) -> Path:
    """Save a confusion matrix figure, scaled to the number of classes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    # Long class names are common; keep ticks readable by truncating them.
    display_names = [c if len(c) <= 20 else c[:17] + "..." for c in classes]
    side = max(6, 0.5 * len(classes))

    fig, ax = plt.subplots(figsize=(side, side))
    ConfusionMatrixDisplay(matrix, display_labels=display_names).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False,
        xticks_rotation=45, include_values=len(classes) <= 25,
    )
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved to {path}")
    return Path(path)


def plot_history(history_file: str | Path, out_dir: str | Path | None = None) -> list[Path]:
    """Plot loss and validation metrics from a run's `history.json`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history_file = Path(history_file)
    out_dir = Path(out_dir) if out_dir else history_file.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    history = json.loads(history_file.read_text())

    train = [(e["step"], e["loss"]) for e in history if "loss" in e]
    evals = [e for e in history if "eval_loss" in e]
    written = []

    fig, ax = plt.subplots(figsize=(8, 5))
    if train:
        ax.plot(*zip(*train), label="train loss")
    if evals:
        ax.plot([e["step"] for e in evals], [e["eval_loss"] for e in evals], label="valid loss")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out_dir / "loss.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    if evals:
        fig, ax = plt.subplots(figsize=(8, 5))
        steps = [e["step"] for e in evals]
        for key in ("eval_accuracy", "eval_precision", "eval_recall", "eval_f1"):
            values = [e.get(key) for e in evals]
            if any(v is not None for v in values):
                ax.plot(steps, values, label=key.replace("eval_", ""))
        ax.set_xlabel("step")
        ax.set_ylabel("score")
        ax.set_title("Validation metrics")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = out_dir / "metrics.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)

    print("Figures saved: " + ", ".join(str(p) for p in written))
    return written


@torch.no_grad()
def predict_proba(model, processor, images, device: str = "cpu") -> np.ndarray:
    """Class probabilities for a list of PIL images."""
    inputs = processor(images, return_tensors="pt")
    logits = model(pixel_values=inputs["pixel_values"].to(device)).logits
    return torch.softmax(logits, dim=-1).cpu().numpy()
