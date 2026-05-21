# راهنمای اجرای خودکار پروژه با `run_all.bat`

این فایل برای ویندوز ساخته شده و کل مراحل پروژه را خودکار انجام می‌دهد:

1. پیدا کردن Python
2. ساخت virtual environment با نام `.venv`
3. نصب dependencyها از `requirements.txt`
4. چک کردن Qiskit
5. کامپایل فایل‌های Python
6. اجرای unit testها
7. اجرای smoke test کلاسیک روی TSP بزرگ
8. اجرای ران اصلی Qiskit-QAOA
9. ساخت نمودارهای پایه
10. اجرای چک optional برای OR-Tools

## اجرای معمولی

از داخل پوشه پروژه روی فایل زیر دوبار کلیک کن:

```bat
run_all.bat
```

یا از CMD بزن:

```bat
run_all.bat
```

## اجرای کامل‌تر و سنگین‌تر

این حالت علاوه بر ران اصلی، benchmark بیست‌مسئله‌ای quantum را هم اجرا می‌کند و ممکن است زمان‌بر باشد:

```bat
run_all.bat full
```

در حالت `full` دقیقاً این ۲۰ مسئله اجرا می‌شود:

```text
n = 30, 50, 75, 100
seed = 1, 2, 3, 4, 5
4 sizes × 5 seeds = 20 TSP instances
```

## اجرای بدون نصب دوباره dependencyها

اگر قبلاً همه چیز نصب شده و فقط می‌خواهی دوباره تست و ران انجام شود:

```bat
run_all.bat noinstall
```

## خروجی‌ها

بعد از اجرای موفق، فایل‌های اصلی اینجا ساخته می‌شوند:

```text
results/csv/large_qaoa_summary.csv
results/csv/large_qaoa_history.csv
results/figures/operator_usage.png
results/figures/marginal_qaoa_gain.png
results/csv/large_quantum_summary_20_instances.csv   # فقط در حالت full
results/csv/large_quantum_history_20_instances.csv   # فقط در حالت full
logs/run_all_latest.log
```

اگر خطایی رخ داد، اول فایل زیر را باز کن:

```text
logs/run_all_latest.log
```

## نکته مهم

برای اجرای واقعی quantum، نصب `qiskit` و `qiskit-aer` لازم است. فایل `requirements.txt` این‌ها را نصب می‌کند. اگر نصب Qiskit شکست خورد، معمولاً مشکل از نسخه Python یا اینترنت است. Python 3.10 یا 3.11 برای این پروژه امن‌تر است.
