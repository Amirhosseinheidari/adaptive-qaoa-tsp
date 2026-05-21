from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_cost_comparison(csv_path: str | Path, output_path: str | Path) -> None:
    df = pd.read_csv(csv_path)
    if "method" not in df.columns or "cost" not in df.columns:
        raise ValueError("CSV must contain method and cost columns")
    grouped = df.groupby("method", as_index=False)["cost"].mean()
    plt.figure(figsize=(8, 4.5))
    plt.bar(grouped["method"], grouped["cost"])
    plt.ylabel("Mean route cost")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_operator_usage(history_csv: str | Path, output_path: str | Path) -> None:
    df = pd.read_csv(history_csv)
    counts = df["operator"].value_counts().sort_index()
    plt.figure(figsize=(8, 4.5))
    plt.bar(counts.index, counts.values)
    plt.ylabel("Selections")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_route(coordinates: np.ndarray, route: Sequence[int], output_path: str | Path, title: str = "TSP route") -> None:
    coords = np.asarray(coordinates, dtype=float)
    route = list(route)
    if len(route) != len(coords):
        raise ValueError("route length must match number of coordinates")
    cycle = route + [route[0]]
    xy = coords[cycle]
    plt.figure(figsize=(6, 6))
    plt.plot(xy[:, 0], xy[:, 1], marker="o", linewidth=1)
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_marginal_qaoa_gain(history_csv: str | Path, output_path: str | Path) -> None:
    df = pd.read_csv(history_csv)
    if "iteration" not in df.columns or "marginal_qaoa_gain" not in df.columns:
        raise ValueError("CSV must contain iteration and marginal_qaoa_gain columns")
    plt.figure(figsize=(8, 4.5))
    plt.plot(df["iteration"], df["marginal_qaoa_gain"], marker="o")
    plt.xlabel("Iteration")
    plt.ylabel("Marginal QAOA gain over greedy baseline")
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()
