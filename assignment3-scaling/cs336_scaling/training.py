from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from .data import load_token_array, sample_batch, tokens_per_step
from .model import BasicsTransformerLM


@dataclass
class TrainConfig:
    train_data_path: str
    val_data_path: str
    vocab_size: int = 256
    context_length: int = 128
    d_model: int = 128
    num_layers: int = 4
    num_heads: int = 4
    d_ff: int = 512
    batch_size: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_steps: int = 10
    eval_interval: int = 5
    eval_batches: int = 2
    device: str = "cpu"
    precision: str = "float32"
    seed: int = 0
    output_path: Optional[str] = None


def get_autocast_context(device: str, precision: str):
    if device.startswith("cuda") and precision in {"bf16", "fp16"}:
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def estimate_training_flops(num_params: int, num_tokens: int) -> int:
    return int(6 * num_params * num_tokens)


def evaluate_loss(
    model: BasicsTransformerLM,
    tokens,
    batch_size: int,
    context_length: int,
    eval_batches: int,
    device: str,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for _ in range(eval_batches):
            x, y = sample_batch(tokens, batch_size=batch_size, context_length=context_length, device=device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            losses.append(float(loss.item()))
    model.train()
    return float(sum(losses) / len(losses))


def train_model(config: TrainConfig) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    if config.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    train_tokens = load_token_array(config.train_data_path)
    val_tokens = load_token_array(config.val_data_path)

    model = BasicsTransformerLM(
        vocab_size=config.vocab_size,
        context_length=config.context_length,
        d_model=config.d_model,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        d_ff=config.d_ff,
    ).to(config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    autocast_context = get_autocast_context(config.device, config.precision)
    losses: list[float] = []
    val_loss = math.nan
    start_time = time.time()

    for step in range(config.max_steps):
        x, y = sample_batch(
            train_tokens,
            batch_size=config.batch_size,
            context_length=config.context_length,
            device=config.device,
        )
        optimizer.zero_grad(set_to_none=True)
        with autocast_context:
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

        should_eval = (step + 1) % config.eval_interval == 0 or step + 1 == config.max_steps
        if should_eval:
            val_loss = evaluate_loss(
                model,
                val_tokens,
                batch_size=config.batch_size,
                context_length=config.context_length,
                eval_batches=config.eval_batches,
                device=config.device,
            )

    observed_train_tokens = config.max_steps * tokens_per_step(
        config.batch_size, config.context_length
    )
    metrics = {
        "config": asdict(config),
        "num_params": model.get_num_params(),
        "final_train_loss": losses[-1],
        "mean_train_loss": sum(losses) / len(losses),
        "final_val_loss": val_loss,
        "observed_train_tokens": observed_train_tokens,
        "estimated_flops": estimate_training_flops(model.get_num_params(), observed_train_tokens),
        "wall_clock_seconds": time.time() - start_time,
    }

    if config.output_path:
        output_path = Path(config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics
