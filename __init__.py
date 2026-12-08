"""Minimal ViT image-classification pipeline: split -> train -> evaluate -> predict."""

__version__ = "0.1.0"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp")
DEFAULT_MODEL = "google/vit-base-patch16-224-in21k"
SEED = 42
