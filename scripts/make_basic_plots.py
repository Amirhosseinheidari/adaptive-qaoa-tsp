from __future__ import annotations

from pathlib import Path

from src.evaluation.plots import plot_operator_usage, plot_marginal_qaoa_gain


def main() -> None:
    history = Path("results/csv/large_qaoa_history.csv")
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not history.exists():
        print(f"History file not found: {history}. Skipping plot generation.")
        return

    operator_plot = fig_dir / "operator_usage.png"
    gain_plot = fig_dir / "marginal_qaoa_gain.png"

    try:
        plot_operator_usage(history, operator_plot)
        print(f"Saved {operator_plot}")
    except Exception as exc:
        print(f"Could not create operator usage plot: {exc}")

    try:
        plot_marginal_qaoa_gain(history, gain_plot)
        print(f"Saved {gain_plot}")
    except Exception as exc:
        print(f"Could not create marginal QAOA gain plot: {exc}")


if __name__ == "__main__":
    main()
