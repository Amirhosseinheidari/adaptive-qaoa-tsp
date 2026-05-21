# توضیح فارسی پروژه اصلاح‌شده

این نسخه دیگر QAOA نمایشی روی ۴ یا ۵ شهر نیست. مسئله اصلی می‌تواند ۳۰، ۵۰، ۷۵ یا ۱۰۰ شهر داشته باشد. بخش کوانتومی هم واقعاً با Qiskit مدار می‌سازد.

## پروژه دقیقاً چه کار می‌کند؟

1. یک مسئله TSP بزرگ تولید می‌کند.
2. با Nearest Neighbor یک مسیر اولیه می‌سازد.
3. با 2-opt محدود مسیر را تمیز می‌کند، نه full 2-opt؛ چون اگر مسیر را کاملاً local-optimal کنیم، چیزی برای مرحله quantum باقی نمی‌ماند.
4. از مسیر بزرگ، چند حرکت 2-opt کاندید استخراج می‌کند.
5. یک QUBO می‌سازد که تصمیم می‌گیرد کدام حرکت‌ها با هم انتخاب شوند.
6. QUBO به Ising Hamiltonian تبدیل می‌شود.
7. مدار QAOA واقعی با Qiskit ساخته می‌شود: `H`، سپس phase separator با `RZ/RZZ`، سپس mixer با `RX` و در نهایت measurement.
8. قبل از اجرای QAOA، gatekeeper چک می‌کند آیا candidate set ارزش خرج quantum budget دارد یا نه.
9. نتیجه QAOA با greedy و exact classical selection روی همان candidate set مقایسه می‌شود.
10. moveهای انتخاب‌شده فقط اگر مسیر را بهتر کنند پذیرفته می‌شوند.

## چرا این بهتر از نسخه قبلی است؟

نسخه قبلی روی permutation چند شهر کوچک کار می‌کرد. برای ۴ یا ۵ شهر، brute force خیلی ارزان است. بنابراین دفاع علمی‌اش سخت بود.

نسخه جدید روی کل مسیر بزرگ کار می‌کند، اما بخش quantum را روی یک subproblem معنادار می‌گذارد: انتخاب مجموعه‌ای از moveهای سازگار برای بهبود مسیر.

## اصلاح quantum مهم

در نسخه قبلی، phase separator با یک `Diagonal` کامل ساخته می‌شد. این برای شبیه‌ساز قابل اجراست، ولی از نظر مدار quantum خیلی قوی نیست.

در این نسخه، `Diagonal` حذف شده و QUBO به Ising تبدیل می‌شود. سپس terms با gateهای زیر پیاده‌سازی می‌شوند:

- linear terms با `RZ`
- quadratic conflict terms با `RZZ`
- mixer با `RX`

این برای دفاع quantum خیلی بهتر است.

## ادعای درست پروژه

ادعای درست این است:

> QAOA به عنوان یک ماژول کوانتومی واقعی برای انتخاب حرکت‌های بهبوددهنده در یک مسیر TSP بزرگ استفاده می‌شود.

ادعای غلط این است:

> QAOA کل TSP بزرگ را حل می‌کند یا از OR-Tools بهتر است.

## چرا کل TSP را با QAOA حل نمی‌کنیم؟

فرمول‌بندی مستقیم TSP معمولاً به تعداد زیادی متغیر/کیوبیت نیاز دارد. برای n شهر، encodingهای رایج حدوداً n² متغیر می‌خواهند. برای ۷۵ شهر، این کاملاً غیرعملی است.

بنابراین راه منطقی این است:

- مسئله اصلی بزرگ باشد.
- decomposition انجام شود.
- بخش quantum روی یک QUBO محدود، واقعی و قابل اجرا استفاده شود.

## بخش adaptive چیست؟

سیستم با Discounted-UCB یاد می‌گیرد:

- کدام نوع candidate move بهتر است: gain، long_edge، hybrid یا random.
- کدام تنظیمات QAOA بهتر است: p، تعداد shots، تعداد moveها و optimizer.

## gatekeeper چیست؟

QAOA نباید کورکورانه اجرا شود. gatekeeper اجرای QAOA را رد می‌کند اگر:

- candidate move کافی وجود نداشته باشد.
- move مثبت کافی وجود نداشته باشد.
- gain خیلی کم باشد.
- budget اجرای QAOA تمام شده باشد.
- exact diagnostic نشان بدهد candidate set بی‌ارزش یا trivial است.

## معیارهای مهم گزارش

- Final route cost
- Improvement over initial route
- Improvement over limited 2-opt route
- Number of QAOA calls
- QAOA skipped iterations
- Marginal QAOA gain over greedy selection
- QAOA gap to exact move selection
- Circuit depth
- Two-qubit cost terms
- Runtime
- Selected move count

## محدودیت صادقانه

حتی این نسخه هم نباید ادعای quantum advantage کند. ارزش پروژه در طراحی یک workflow هیبریدی و واقعی است، نه شکست دادن solverهای کلاسیک قوی.
