#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cs336_scaling.training import TrainConfig, train_model


DEFAULT_MODELS = {
    "small": {"d_model": 128, "num_layers": 4, "num_heads": 4, "d_ff": 512},
    "medium": {"d_model": 256, "num_layers": 6, "num_heads": 8, "d_ff": 1024},
    "large": {"d_model": 384, "num_layers": 8, "num_heads": 8, "d_ff": 1536},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a tiny scaling-law experiment grid")
    parser.add_argument("--train_data_path", required=True)
    parser.add_argument("--val_data_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--context_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=10)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--eval_batches", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="float32")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for model_name, model_config in DEFAULT_MODELS.items():
        result_path = output_dir / f"{model_name}.json"
        config = TrainConfig(
            train_data_path=args.train_data_path,
            val_data_path=args.val_data_path,
            output_path=str(result_path),
            context_length=args.context_length,
            batch_size=args.batch_size,
            max_steps=args.max_steps,
            eval_interval=args.eval_interval,
            eval_batches=args.eval_batches,
            device=args.device,
            precision=args.precision,
            **model_config,
        )
        result = train_model(config)
        all_results.append(result)

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()
