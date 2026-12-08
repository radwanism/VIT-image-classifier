# ViT Image Classifier (MVP)

Fine-tune a pretrained Vision Transformer on **any** image dataset organised as one
folder per class. Same pipeline as the original notebook — split, train, evaluate,
predict — as a small Python package instead of 87 cells.

> **Note on dates.** The original notebook this is based on was written in **2024**
> (`google/vit-base-patch16-224-in21k`, Hugging Face `Trainer`, Kaggle paths, the
> PlantVillage 38-class dataset). A lot has changed since: the `transformers`
> training API has been renamed and trimmed in places (`evaluation_strategy` →
> `eval_strategy`, `tokenizer=` → `processing_class=`, and `warmup_ratio` is gone
> from `TrainingArguments` in transformers 5.x), `Trainer` now needs `accelerate`
> installed, `distutils` was removed in Python 3.12,
> and there are now stronger and cheaper options than a plain ViT-base fine-tune
> (SigLIP / SigLIP 2, DINOv2 and DINOv3 backbones, ConvNeXt V2, EVA-02, PEFT/LoRA
> adapters, `timm` models). This MVP is deliberately the 2024 pipeline brought up to
> date on current APIs — not a rewrite with newer methods. Treat it as a baseline.

## Run it in one go on Colab or Kaggle

If you want the whole pipeline in a single run-all — with the dataset overview, sample grid,
confusion matrix, loss/metric curves and ROC curves drawn inline — use the notebook instead of
the CLI:

**[notebooks/vit-finetune-colab-kaggle.ipynb](notebooks/vit-finetune-colab-kaggle.ipynb)**

It is the cleaned, dataset-agnostic version of the original 2024 notebook: no personal paths, no
Kaggle dataset IDs, no saved outputs, and nothing hardcoded to 38 classes.

1. Upload it to [Colab](https://colab.research.google.com/) (File → Upload notebook) or Kaggle
   (Create → Notebook → File → Import).
2. Turn on the GPU — Colab: *Runtime → Change runtime type → GPU*; Kaggle: *Settings → Accelerator*.
3. Make your dataset reachable, one folder per class:
   * **Kaggle** — attach it with *+ Add Input*; it appears under `/kaggle/input`.
   * **Colab** — upload to `/content/dataset`, mount Google Drive, or
     `pip install kagglehub` and `kagglehub.dataset_download("<owner>/<dataset>")`.
4. In the **Configuration** cell, set `DATASET_DIR` (leave it `None` and the notebook looks in the
   usual places for your platform), and adjust `MODEL_NAME`, `NUM_EPOCHS`, `BATCH_SIZE` if you like.
5. *Run all*. Missing dependencies are installed by the first cell; classes, class count, splits,
   figures and the saved model all follow from the folder names.

Everything it writes (best model, final model, checkpoints, `training_log.txt`, PNG figures) lands
in `WORK_DIR` — `/kaggle/working` on Kaggle, `/content/work` on Colab, `work/` locally. On Colab,
download what you want before the runtime recycles.

The notebook keeps the original design of preprocessing images once into batched `.pt` tensors,
which costs disk; the `vitmvp` package below processes them on the fly instead.

## Install

```bash
python -m venv .venv && . .venv/Scripts/activate   # Windows; use .venv/bin/activate elsewhere
pip install -r requirements.txt
```

Tested against `transformers` 5.27 and 4.46+; a GPU is optional. Training falls back to
CPU (slowly) and `fp16` is enabled only when CUDA is available.

## Dataset layout

```
my-dataset/
  class_a/  img001.jpg  img002.jpg ...
  class_b/  img101.jpg ...
```

Class names come from the folder names. Any number of classes works — nothing is hardcoded.

## Use

```bash
# 1. look at what you have
python -m vitmvp inspect my-dataset

# 2. split into train/valid/test (70/20/10 by default, stratified per class)
python -m vitmvp split my-dataset data

# 3. fine-tune (best checkpoint by validation accuracy -> runs/vit/best-model)
python -m vitmvp train data --epochs 3 --batch-size 16

# 4. evaluate on the held-out test split (per-class report + confusion matrix)
python -m vitmvp eval runs/vit/best-model data/test

# 5. training curves
python -m vitmvp curves runs/vit/history.json

# 6. classify one image
python -m vitmvp predict runs/vit/best-model path/to/image.jpg --save-figure pred.png
```

Any image-classification checkpoint from the Hub works:

```bash
python -m vitmvp train data --model google/vit-base-patch16-224-in21k
python -m vitmvp train data --model facebook/deit-base-patch16-224
```

### As a library

```python
from vitmvp.data import split_dataset
from vitmvp.train import train
from vitmvp.evaluate import evaluate
from vitmvp.predict import predict

split_dataset("my-dataset", "data")
best = train("data", out_dir="runs/vit", epochs=3)
evaluate(best, "data/test")
predict(best, "some-image.jpg")
```

## What the model directory contains

`runs/vit/best-model/` holds the weights, the image processor config and `classes.json`,
so evaluation and inference need only that folder.

## Layout

```
vitmvp/
  data.py      class discovery, stratified split, Dataset + collate
  train.py     fine-tuning with HF Trainer, metrics, best-model saving
  evaluate.py  test-set report, confusion matrix, training curves
  predict.py   single-image top-k inference
  cli.py       python -m vitmvp ...
notebooks/
  vit-finetune-colab-kaggle.ipynb   cleaned one-run notebook (Colab / Kaggle)
archive/
  notebooks/
    vit-transformer-38 Class.ipynb  the original 2024 notebook, untouched
  src/, docs/, tests/, ...          the previous version of this repo
```

## Differences from the notebook

| Notebook (2024) | Here |
| --- | --- |
| Hardcoded Kaggle paths, 38 plant-disease classes | any dataset folder, classes inferred |
| Images pre-processed once into batched `.pt` tensor files | processed on the fly in the `Dataset` |
| `copy_tree` from `distutils` | `shutil` (`distutils` is gone in Python 3.12) |
| `TimedTrainer` subclass for timing/logging/best-model saving | `Trainer` with `load_best_model_at_end` |
| `evaluate` library for the four metrics | `scikit-learn` |
| Per-class label abbreviations for the confusion matrix | names truncated automatically |
| ROC/AUC over 38 binarised classes | left out of the MVP |

The original notebooks are kept in [archive/notebooks/](archive/notebooks/). The cleaned one-run
notebook in [notebooks/](notebooks/) sits between the two: it does keep the `.pt` preprocessing step
and the `TimedTrainer`, since it is a faithful tidy-up of the original rather than a rewrite.

## License

MIT — see [LICENSE](LICENSE).
