from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def save_bar(grouped, x, y, ylabel, title, out):
    plt.figure(figsize=(8, 4.8))
    plt.bar(grouped[x].astype(str), grouped[y])
    plt.xlabel('Number of cities')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=180)
    plt.close()


def save_line(df, x, y, ylabel, title, out):
    plt.figure(figsize=(8, 4.8))
    plt.plot(df[x], df[y], marker='o')
    plt.xlabel(x)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=180)
    plt.close()


def main():
    summary_path = Path('results/csv/large_quantum_summary_20_instances.csv')
    history_path = Path('results/csv/large_quantum_history_20_instances.csv')
    fig_dir = Path('results/figures')
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not summary_path.exists():
        print(f'Benchmark summary not found: {summary_path}. Skipping benchmark plots.')
        return

    df = pd.read_csv(summary_path)
    if 'n' not in df.columns:
        print('Column n not found in benchmark summary. Skipping benchmark plots.')
        return

    grouped = df.groupby('n', as_index=False).agg({
        'improvement_over_initial_pct': 'mean',
        'improvement_over_preprocessed_pct': 'mean',
        'qaoa_calls': 'mean',
        'qaoa_skipped_iterations': 'mean',
        'mean_qaoa_gap_to_exact': 'mean',
        'total_runtime': 'mean',
    })

    save_bar(grouped, 'n', 'improvement_over_initial_pct', 'Mean improvement (%)',
             'Mean improvement over initial route by size', fig_dir / 'benchmark_improvement_by_size.png')
    save_bar(grouped, 'n', 'qaoa_calls', 'Mean QAOA calls',
             'Mean QAOA calls by size', fig_dir / 'benchmark_qaoa_calls_by_size.png')
    save_bar(grouped, 'n', 'mean_qaoa_gap_to_exact', 'Mean QAOA gap to exact',
             'Mean QAOA gap to exact diagnostic by size', fig_dir / 'benchmark_gap_to_exact_by_size.png')
    save_bar(grouped, 'n', 'total_runtime', 'Mean runtime (seconds)',
             'Mean runtime by size', fig_dir / 'benchmark_runtime_by_size.png')

    if history_path.exists():
        hist = pd.read_csv(history_path)
        if {'n', 'iteration', 'marginal_qaoa_gain'}.issubset(hist.columns):
            avg = hist.groupby('iteration', as_index=False)['marginal_qaoa_gain'].mean()
            save_line(avg, 'iteration', 'marginal_qaoa_gain', 'Mean marginal QAOA gain',
                      'Mean marginal QAOA gain over benchmark iterations', fig_dir / 'benchmark_marginal_gain_by_iteration.png')

    print('Saved benchmark figures in results/figures/')

if __name__ == '__main__':
    main()
