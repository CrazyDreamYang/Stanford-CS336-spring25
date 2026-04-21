from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch


class ByteTokenizer:
    """A trivial byte-level tokenizer suitable for TinyStories smoke experiments."""

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        return bytes(token_ids).decode("utf-8", errors="replace")


def _ensure_uint16(tokens: np.ndarray) -> np.ndarray:
    return np.asarray(tokens, dtype=np.uint16)


def encode_text(text: str, tokenizer: Optional[ByteTokenizer] = None) -> np.ndarray:
    tokenizer = tokenizer or ByteTokenizer()
    return _ensure_uint16(np.array(tokenizer.encode(text), dtype=np.uint16))


def preprocess_text_file(
    input_path: str | Path,
    output_path: str | Path,
    tokenizer: Optional[ByteTokenizer] = None,
    max_tokens: Optional[int] = None,
) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)
    text = input_path.read_text(encoding="utf-8")
    tokens = encode_text(text, tokenizer=tokenizer)
    if max_tokens is not None:
        tokens = tokens[:max_tokens]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, tokens)
    return output_path


def load_token_array(path: str | Path, mmap_mode: str | None = "r") -> np.ndarray:
    return np.load(Path(path), mmap_mode=mmap_mode)


def split_train_val(
    tokens: np.ndarray,
    train_fraction: float = 0.9,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    split_index = int(len(tokens) * train_fraction)
    if split_index <= 0 or split_index >= len(tokens):
        raise ValueError("split leaves no tokens for either train or validation")
    return tokens[:split_index], tokens[split_index:]


def create_dataset_splits(
    input_path: str | Path,
    output_dir: str | Path,
    tokenizer: Optional[ByteTokenizer] = None,
    train_fraction: float = 0.9,
    max_tokens: Optional[int] = None,
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokens = encode_text(Path(input_path).read_text(encoding="utf-8"), tokenizer=tokenizer)
    if max_tokens is not None:
        tokens = tokens[:max_tokens]
    train_tokens, val_tokens = split_train_val(tokens, train_fraction=train_fraction)
    train_path = output_dir / "train_tokens.npy"
    val_path = output_dir / "val_tokens.npy"
    np.save(train_path, train_tokens)
    np.save(val_path, val_tokens)
    return train_path, val_path


@dataclass
class BatchConfig:
    batch_size: int
    context_length: int
    device: str | torch.device = "cpu"


def sample_batch(
    tokens: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str | torch.device = "cpu",
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    if len(tokens) <= context_length:
        raise ValueError("tokens length must exceed context_length")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    max_start = len(tokens) - context_length - 1
    starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)

    inputs = np.stack([tokens[start : start + context_length] for start in starts.tolist()])
    targets = np.stack(
        [tokens[start + 1 : start + context_length + 1] for start in starts.tolist()]
    )
    x = torch.as_tensor(inputs, dtype=torch.long, device=device)
    y = torch.as_tensor(targets, dtype=torch.long, device=device)
    return x, y


def tokens_per_step(batch_size: int, context_length: int) -> int:
    return batch_size * context_length
