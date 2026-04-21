#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cs336_scaling.analysis import fit_power_law, load_results, plot_scaling_curve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze scaling-law experiment outputs")
    parser.add_argument("results", nargs="+", help="Paths to per-run JSON files")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = load_results(args.results)
    num_params = [result["num_params"] for result in results]
    val_losses = [result["final_val_loss"] for result in results]
    observed_tokens = [result["observed_train_tokens"] for result in results]

    model_fit = fit_power_law(num_params, val_losses)
    token_fit = fit_power_law(observed_tokens, val_losses)

    plot_scaling_curve(
        num_params,
        val_losses,
        output_path=output_dir / "loss_vs_params.png",
        title="Validation Loss vs Parameters",
        xlabel="Parameters",
        ylabel="Validation Loss",
    )
    plot_scaling_curve(
        observed_tokens,
        val_losses,
        output_path=output_dir / "loss_vs_tokens.png",
        title="Validation Loss vs Tokens",
        xlabel="Observed Train Tokens",
        ylabel="Validation Loss",
    )

    summary = {"model_fit": model_fit, "token_fit": token_fit}
    summary_path = output_dir / "scaling_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()
