# راهنمای خروجی‌های پروژه

اگر فقط روی `run_all.bat` دوبار کلیک کنید، فقط ران استاندارد اجرا می‌شود؛ یعنی یک نمونه TSP با 75 شهر و 20 iteration.

خروجی‌های ران استاندارد:

```text
results/csv/large_qaoa_summary.csv
results/csv/large_qaoa_history.csv
results/figures/operator_usage.png
results/figures/marginal_qaoa_gain.png
```

برای اجرای benchmark کامل 20 مسئله‌ای باید یکی از این دو روش را اجرا کنید:

```bat
RUN_FULL_20_INSTANCES.bat
```

یا از CMD داخل پوشه پروژه:

```bat
run_all.bat full
```

خروجی‌های benchmark 20 مسئله‌ای:

```text
results/csv/large_quantum_summary_20_instances.csv
results/csv/large_quantum_history_20_instances.csv
results/figures/benchmark_improvement_by_size.png
results/figures/benchmark_qaoa_calls_by_size.png
results/figures/benchmark_gap_to_exact_by_size.png
results/figures/benchmark_runtime_by_size.png
results/figures/benchmark_marginal_gain_by_iteration.png
```

در پایان اجرای batch، فایل زیر را هم چک کنید:

```text
logs/output_check.txt
```

اگر RUN FAILED دیدید، اول این فایل را باز کنید:

```text
logs/run_all_latest.log
```
