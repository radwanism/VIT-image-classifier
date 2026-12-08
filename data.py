"""Dataset discovery, splitting and loading.

Expected layout for any dataset (one folder per class):

    data/
      class_a/img001.jpg
      class_b/img002.jpg

`split_dataset` turns that into train/valid/test folders. `ImageFolderDataset`
loads images and applies the model's image processor on the fly.
"""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from . import IMAGE_EXTENSIONS, SEED


def list_classes(root: str | Path) -> list[str]:
    """Sorted names of the class subfolders in `root`."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if not classes:
        raise ValueError(f"No class subfolders found in {root}")
    return classes


def list_images(class_dir: str | Path) -> list[Path]:
    """Image files directly inside a class folder."""
    return sorted(
        p for p in Path(class_dir).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def count_images(root: str | Path) -> dict[str, int]:
    """Image count per class, for a quick dataset overview."""
    root = Path(root)
    return {name: len(list_images(root / name)) for name in list_classes(root)}


def split_dataset(
    source: str | Path,
    out_dir: str | Path,
    valid_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = SEED,
    copy: bool = True,
) -> dict[str, Path]:
    """Split a class-folder dataset into train/valid/test subfolders.

    The split is per class (stratified) and reproducible for a given seed.
    Returns the three split paths.
    """
    if not 0 <= valid_ratio < 1 or not 0 <= test_ratio < 1:
        raise ValueError("ratios must be in [0, 1)")
    if valid_ratio + test_ratio >= 1:
        raise ValueError("valid_ratio + test_ratio must be < 1")

    source, out_dir = Path(source), Path(out_dir)
    splits = {name: out_dir / name for name in ("train", "valid", "test")}
    rng = random.Random(seed)
    move_or_copy = shutil.copy2 if copy else shutil.move

    for class_name in list_classes(source):
        images = list_images(source / class_name)
        if not images:
            print(f"Warning: no images in class '{class_name}', skipping.")
            continue

        shuffled = list(images)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_valid = int(n * valid_ratio)
        n_test = int(n * test_ratio)
        # Guarantee at least one image per non-empty requested split.
        if valid_ratio > 0:
            n_valid = max(1, n_valid)
        if test_ratio > 0:
            n_test = max(1, n_test)
        if n_valid + n_test >= n:
            raise ValueError(
                f"Class '{class_name}' has only {n} images - too few for this split."
            )

        parts = {
            "valid": shuffled[:n_valid],
            "test": shuffled[n_valid:n_valid + n_test],
            "train": shuffled[n_valid + n_test:],
        }
        for split_name, files in parts.items():
            target = splits[split_name] / class_name
            target.mkdir(parents=True, exist_ok=True)
            for src in files:
                move_or_copy(str(src), str(target / src.name))

    for split_name, path in splits.items():
        total = sum(count_images(path).values()) if path.is_dir() else 0
        print(f"{split_name}: {total} images in {path}")
    return splits


class ImageFolderDataset(Dataset):
    """Images from a class-folder tree, processed on access.

    Each item is `{"pixel_values": tensor, "labels": tensor}`, ready for
    `ViTForImageClassification`.
    """

    def __init__(self, root: str | Path, processor, classes: list[str] | None = None):
        self.root = Path(root)
        self.processor = processor
        self.classes = classes or list_classes(self.root)
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

        self.samples: list[tuple[Path, int]] = []
        for class_name in list_classes(self.root):
            if class_name not in self.class_to_idx:
                print(f"Warning: class '{class_name}' not in label set, skipping.")
                continue
            label = self.class_to_idx[class_name]
            self.samples += [(p, label) for p in list_images(self.root / class_name)]

        if not self.samples:
            raise ValueError(f"No images found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        pixel_values = self.processor(image, return_tensors="pt")["pixel_values"][0]
        return {"pixel_values": pixel_values, "labels": torch.tensor(label)}

    @property
    def labels(self) -> list[int]:
        """True label of every sample, in dataset order."""
        return [label for _, label in self.samples]


def collate_fn(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Stack samples into a batch for the Trainer."""
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch]),
    }
