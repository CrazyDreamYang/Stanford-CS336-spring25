from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def fit_power_law(x: Iterable[float], y: Iterable[float]) -> dict[str, float]:
    x_array = np.asarray(list(x), dtype=float)
    y_array = np.asarray(list(y), dtype=float)
    if np.any(x_array <= 0) or np.any(y_array <= 0):
        raise ValueError("power-law fitting requires positive x and y values")

    log_x = np.log(x_array)
    log_y = np.log(y_array)
    slope, intercept = np.polyfit(log_x, log_y, 1)
    coefficient = float(np.exp(intercept))
    exponent = float(slope)
    return {"coefficient": coefficient, "exponent": exponent}


def predict_power_law(x: float, coefficient: float, exponent: float) -> float:
    if x <= 0:
        raise ValueError("x must be positive")
    return float(coefficient * (x ** exponent))


def load_results(paths: Iterable[str | Path]) -> list[dict]:
    results: list[dict] = []
    for path in paths:
        results.append(json.loads(Path(path).read_text(encoding="utf-8")))
    return results


def plot_scaling_curve(
    x: Iterable[float],
    y: Iterable[float],
    output_path: str | Path,
    title: str,
    xlabel: str,
    ylabel: str,
) -> Path:
    x_array = np.asarray(list(x), dtype=float)
    y_array = np.asarray(list(y), dtype=float)
    fit = fit_power_law(x_array, y_array)

    x_line = np.geomspace(x_array.min(), x_array.max(), 200)
    y_line = fit["coefficient"] * np.power(x_line, fit["exponent"])

    plt.figure(figsize=(6, 4))
    plt.scatter(x_array, y_array, label="observations")
    plt.plot(
        x_line,
        y_line,
        label=f"fit: y={fit['coefficient']:.3g} * x^{fit['exponent']:.3f}",
    )
    plt.xscale("log")
    plt.yscale("log")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path
