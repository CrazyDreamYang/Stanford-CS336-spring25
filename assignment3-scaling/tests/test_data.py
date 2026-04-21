from pathlib import Path

import numpy as np

from cs336_scaling.data import (
    ByteTokenizer,
    create_dataset_splits,
    load_token_array,
    sample_batch,
)


def test_byte_tokenizer_roundtrip():
    tokenizer = ByteTokenizer()
    text = "Tiny story!"
    decoded = tokenizer.decode(tokenizer.encode(text))
    assert decoded == text


def test_create_dataset_splits_and_batch(tmp_path: Path):
    source = tmp_path / "tinystories.txt"
    source.write_text("Once upon a time there was a tiny test.\n" * 20, encoding="utf-8")

    train_path, val_path = create_dataset_splits(source, tmp_path / "prepared", max_tokens=200)
    train_tokens = load_token_array(train_path)
    val_tokens = load_token_array(val_path)

    assert train_tokens.dtype == np.uint16
    assert len(train_tokens) + len(val_tokens) == 200

    x, y = sample_batch(train_tokens, batch_size=1, context_length=8)
    assert x.shape == (1, 8)
    assert y.shape == (1, 8)
