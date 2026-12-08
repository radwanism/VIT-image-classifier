"""Single-image inference with a fine-tuned model."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from .evaluate import load_model, predict_proba


def predict(
    model_dir: str | Path,
    image_path: str | Path,
    top_k: int = 5,
    save_figure: str | Path | None = None,
) -> list[tuple[str, float]]:
    """Return the `top_k` (class, probability) pairs for one image.

    Pass `save_figure` to also write a figure with the image and its top
    predictions.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model, processor, classes = load_model(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    image = Image.open(image_path).convert("RGB")
    probabilities = predict_proba(model, processor, [image], device)[0]

    k = min(top_k, len(classes))
    order = probabilities.argsort()[::-1][:k]
    results = [(classes[i], float(probabilities[i])) for i in order]

    for name, probability in results:
        print(f"{probability:6.2%}  {name}")

    if save_figure:
        _plot(image, results, save_figure)
    return results


def _plot(image: Image.Image, results: list[tuple[str, float]], path: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5))
    left.imshow(image)
    left.set_title(f"Prediction: {results[0][0]}")
    left.axis("off")

    names = [name for name, _ in results][::-1]
    values = [value for _, value in results][::-1]
    right.barh(names, values)
    right.set_xlim(0, 1)
    right.set_xlabel("probability")
    right.set_title(f"Top {len(results)}")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Figure saved to {path}")
