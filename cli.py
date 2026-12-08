"""Command line entry point: python -m vitmvp <command>."""

from __future__ import annotations

import argparse

from . import DEFAULT_MODEL, SEED


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vitmvp", description="Fine-tune a Vision Transformer on any image dataset."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="count images per class in a dataset folder")
    p.add_argument("data_dir")

    p = sub.add_parser("split", help="split a class-folder dataset into train/valid/test")
    p.add_argument("source", help="dataset root with one folder per class")
    p.add_argument("out_dir", help="where to write train/valid/test")
    p.add_argument("--valid-ratio", type=float, default=0.2)
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--move", action="store_true", help="move files instead of copying")

    p = sub.add_parser("train", help="fine-tune a model on a split dataset")
    p.add_argument("data_dir", help="folder containing train/ and valid/")
    p.add_argument("--out-dir", default="runs/vit")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=SEED)

    p = sub.add_parser("eval", help="evaluate a saved model on a test split")
    p.add_argument("model_dir")
    p.add_argument("test_dir")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--batch-size", type=int, default=16)

    p = sub.add_parser("curves", help="plot loss/metric curves from a run's history.json")
    p.add_argument("history_file")
    p.add_argument("--out-dir", default=None)

    p = sub.add_parser("predict", help="classify a single image")
    p.add_argument("model_dir")
    p.add_argument("image")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--save-figure", default=None)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.command == "inspect":
        from .data import count_images

        counts = count_images(args.data_dir)
        width = max(len(name) for name in counts)
        for name, count in sorted(counts.items()):
            print(f"{name:<{width}}  {count}")
        print(f"\n{len(counts)} classes, {sum(counts.values())} images")

    elif args.command == "split":
        from .data import split_dataset

        split_dataset(
            args.source, args.out_dir,
            valid_ratio=args.valid_ratio, test_ratio=args.test_ratio,
            seed=args.seed, copy=not args.move,
        )

    elif args.command == "train":
        from .train import train

        train(
            args.data_dir, out_dir=args.out_dir, model_name=args.model,
            epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.lr, seed=args.seed,
        )

    elif args.command == "eval":
        from .evaluate import evaluate

        evaluate(args.model_dir, args.test_dir, out_dir=args.out_dir,
                 batch_size=args.batch_size)

    elif args.command == "curves":
        from .evaluate import plot_history

        plot_history(args.history_file, out_dir=args.out_dir)

    elif args.command == "predict":
        from .predict import predict

        predict(args.model_dir, args.image, top_k=args.top_k,
                save_figure=args.save_figure)


if __name__ == "__main__":
    main()
