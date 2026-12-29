# ocr

سرویس OCR مستقل و خودمیزبان: متن، مختصات و زاویه‌ی نوشته‌های فارسی، عربی و انگلیسی. فقط CPU لازم دارد.

- [خواسته‌ها](docs/spec.md)
- [سند API](docs/api-v1.md)
- [نتیجه‌ی تست‌ها](docs/bench-results.md)


نصب روی سرور، به‌روزرسانی و پاک‌سازی: [docs/install.md](docs/install.md)

## اجرا برای توسعه

```bash
pip install -r requirements-dev.txt
```
```bash
./scripts/fetch_models.sh
```
```bash
OCR_KEYS="gap:$(openssl rand -hex 24)" OCR_ADMIN_KEY="$(openssl rand -hex 24)" python -m ocr_service
```
```bash
python -m pytest
```

نصب روی سرور (Docker، HTTPS و پاک‌سازی) در مرحله‌ی ۶ ساخته می‌شود. تا آن زمان سرویس را روی اینترنت باز نکنید: پیش‌فرض فقط `127.0.0.1` است.

## تنظیمات

| متغیر | پیش‌فرض | توضیح |
|---|---|---|
| `OCR_KEYS` یا `OCR_KEYS_FILE` | لازم | `نام:کلید`، جدا با ویرگول یا خط جدید؛ هر کلید دست‌کم ۱۶ نویسه |
| `OCR_ADMIN_KEY` | خالی | برای `/status` و آمار همه‌ی کلیدها |
| `OCR_HOST`، `OCR_PORT` | `127.0.0.1`، `8080` | |
| `OCR_THREADS` | `1` | تعداد هسته برای هر عکس |
| `OCR_WORKERS` | `1` | تعداد عکس هم‌زمان |
| `OCR_NICE` | `10` | اولویت پایین CPU، از ۰ تا ۱۹ |
| `OCR_MAX_WAITING` | `20` | طول صف |
| `OCR_MAX_MB`، `OCR_MAX_MEGAPIXELS` | `10`، `20` | سقف عکس |
| `OCR_TIMEOUT` | `60` | ثانیه، با احتساب صف |
| `OCR_CACHE_SECONDS` | `600` | `0` یعنی خاموش |
| `OCR_MODELS`، `OCR_DATA` | `models`، `data` | پوشه‌ی مدل‌ها و پوشه‌ی آمار |

## مدل‌ها

مدل‌های PP-OCRv5 از PaddleOCR هستند. `models/script.onnx` مدل کوچک خود این پروژه است که رقم فارسی و مرز فارسی/انگلیسی را تشخیص می‌دهد؛ `models/style.onnx` نوع فونت (serif، sans یا دست‌خط) را تشخیص می‌دهد. کد آموزش هر دو در `train/` است و روی سرور آموزشی انجام نمی‌شود.

فونت `fonts/Vazirmatn.ttf` با مجوز [OFL](fonts/OFL.txt) است.
