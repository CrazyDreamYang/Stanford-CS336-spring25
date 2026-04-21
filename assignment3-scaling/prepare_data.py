#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from cs336_scaling.data import ByteTokenizer, create_dataset_splits, load_token_array


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare tokenized train/val .npy files from a text corpus"
    )
    parser.add_argument(
        "--input_path",
        required=True,
        help="Path to the raw text file, e.g. data/tinystories.txt",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory where train_tokens.npy and val_tokens.npy will be written",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="Optional cap on the total number of tokens to keep",
    )
    parser.add_argument(
        "--train_fraction",
        type=float,
        default=0.9,
        help="Fraction of tokens assigned to the training split",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = ByteTokenizer()
    train_path, val_path = create_dataset_splits(
        input_path=args.input_path,
        output_dir=args.output_dir,
        tokenizer=tokenizer,
        train_fraction=args.train_fraction,
        max_tokens=args.max_tokens,
    )

    train_tokens = load_token_array(train_path)
    val_tokens = load_token_array(val_path)
    summary = {
        "train_path": str(train_path),
        "val_path": str(val_path),
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": int(len(train_tokens)),
        "val_tokens": int(len(val_tokens)),
        "total_tokens": int(len(train_tokens) + len(val_tokens)),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
