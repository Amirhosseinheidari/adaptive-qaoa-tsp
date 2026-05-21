from __future__ import annotations
from pathlib import Path

STANDARD = [
    Path('results/csv/large_qaoa_summary.csv'),
    Path('results/csv/large_qaoa_history.csv'),
    Path('results/figures/operator_usage.png'),
    Path('results/figures/marginal_qaoa_gain.png'),
]
FULL = [
    Path('results/csv/large_quantum_summary_20_instances.csv'),
    Path('results/csv/large_quantum_history_20_instances.csv'),
    Path('results/figures/benchmark_improvement_by_size.png'),
    Path('results/figures/benchmark_qaoa_calls_by_size.png'),
    Path('results/figures/benchmark_gap_to_exact_by_size.png'),
]

def status(paths):
    lines = []
    ok = True
    for p in paths:
        exists = p.exists() and p.stat().st_size > 0
        ok = ok and exists
        size = p.stat().st_size if p.exists() else 0
        lines.append(f"{'OK ' if exists else 'MISS'}  {p}  ({size} bytes)")
    return ok, lines


def main():
    Path('logs').mkdir(exist_ok=True)
    out = []
    ok_std, std_lines = status(STANDARD)
    ok_full, full_lines = status(FULL)
    out.append('=== Output check ===')
    out.append('Standard run outputs: ' + ('COMPLETE' if ok_std else 'INCOMPLETE'))
    out.extend(std_lines)
    out.append('')
    out.append('20-instance benchmark outputs: ' + ('COMPLETE' if ok_full else 'INCOMPLETE / NOT RUN'))
    out.extend(full_lines)
    out.append('')
    if not ok_full:
        out.append('Note: double-clicking run_all.bat runs only the standard 75-city experiment.')
        out.append('To generate the 20-instance benchmark, run: RUN_FULL_20_INSTANCES.bat or run_all.bat full')
    text = '\n'.join(out)
    print(text)
    Path('logs/output_check.txt').write_text(text, encoding='utf-8')

if __name__ == '__main__':
    main()
