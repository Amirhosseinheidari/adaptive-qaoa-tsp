# Benchmark بیست‌مسئله‌ای پروژه

برای اینکه نتیجه پروژه فقط به یک seed وابسته نباشد، حالت `full` در فایل `run_all.bat` روی ۲۰ مسئله TSP اجرا می‌شود:

```text
n = 30, 50, 75, 100
seed = 1, 2, 3, 4, 5
4 × 5 = 20 instances
```

اجرای کامل:

```bat
run_all.bat full
```

خروجی‌های اصلی benchmark:

```text
results/csv/large_quantum_summary_20_instances.csv
results/csv/large_quantum_history_20_instances.csv
```

این تعداد برای دفاع لیسانس منطقی‌تر از یک اجرای تکی است، چون نشان می‌دهد نتیجه فقط مخصوص یک نمونه یا یک seed نیست. اگر زمان و سخت‌افزار اجازه بدهد، می‌توان seedها را به ۱۰ افزایش داد، اما برای نسخه فعلی ۲۰ مسئله تعادل خوبی بین اعتبار و زمان اجرا است.

نکته مهم: این benchmark هنوز ادعای quantum advantage نمی‌کند. هدف، ارزیابی رفتار adaptive QAOA move-selection روی مسیرهای بزرگ‌تر و چند نمونه مختلف است.
