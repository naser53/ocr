# سند API سرویس OCR، نسخه‌ی v1

وضعیت: **پیش‌نویس برای تأیید**. هنوز چیزی از آن پیاده‌سازی نشده است.
عددهایی که با «(اولیه)» مشخص شده‌اند پس از تست موتورها نهایی می‌شوند.

## ۱. خلاصه

| متد و مسیر | کار | کلید لازم است؟ |
|---|---|---|
| `POST /v1/extract` | عکس ← فقط متن کامل | بله |
| `POST /v1/ocr` | عکس ← خط‌ها و کلمه‌ها با مختصات و مشخصات فونت | بله |
| `POST /v1/render` | عکس + متن‌های جایگزین ← عکس جدید | بله |
| `GET /v1/health` | سلامت و میزان شلوغی | خیر |
| `GET /v1/usage` | آمار مصرف | بله |
| `GET /status` | صفحه‌ی ساده‌ی وضعیت برای مدیر | کلید مدیر |

سرویس بین درخواست‌ها چیزی از پروژه‌ها به خاطر نمی‌سپارد. بنابراین `ocr` را می‌شود روی یک سرور زد و `render` همان عکس را روی سرور دیگر.

## ۲. قواعد مشترک

### آدرس
- محلی: `http://127.0.0.1:8080` یا آدرس داخلی Docker.
- بیرونی: `https://<IP>`. حالت بیرونی بدون HTTPS بالا نمی‌آید. نوع گواهی برای IP بدون دامنه در مرحله‌ی نصب مشخص و تست می‌شود.

### کلید
```
Authorization: Bearer <API_KEY>
```
هر پروژه یک کلید دارد و همان کلید روی همه‌ی سرورها کار می‌کند. سقف مصرف وجود ندارد و مصرف فقط شمرده می‌شود.

### فرستادن عکس
بدنه‌ی درخواست `multipart/form-data` است:

| بخش | لازم | توضیح |
|---|---|---|
| `image` | بله | فایل عکس: JPEG، PNG یا WebP |
| `options` | در `render` بله | یک رشته‌ی JSON با تنظیمات همان endpoint |

- آدرس اینترنتی عکس پذیرفته نمی‌شود، تا کسی نتواند سرویس را وادار به باز کردن آدرس‌های داخلی کند.
- سقف حجم فایل ۱۰ مگابایت و سقف ابعاد ۲۰ مگاپیکسل است (اولیه، قابل تنظیم در هر سرور).
- کلید ناشناخته در `options` خطای `invalid_options` می‌دهد تا غلط تایپی پنهان نماند.

### مختصات
- واحد پیکسل است، مبدأ گوشه‌ی بالا‌چپ عکس، x به راست و y به پایین.
- چرخش EXIF اول اعمال می‌شود. همه‌ی مختصات و `image.width` و `image.height` مربوط به عکس **پس از** این چرخش‌اند.
- `polygon` همیشه چهار نقطه است، به ترتیب: بالا‌چپ، بالا‌راست، پایین‌راست، پایین‌چپ. «بالا» و «چپ» از دید متنی است که صاف شده باشد، نه از دید عکس. این ترتیب برای فارسی هم همین است.
- `angle` زاویه‌ی ضلع بالایی (از نقطه‌ی اول به دوم) به درجه است، در بازه‌ی ‎(-180, 180]‎. عدد مثبت یعنی چرخش در جهت عقربه‌های ساعت.

### متن
- متن UTF-8 و به ترتیب منطقی (ترتیب تایپ) است، نه ترتیب نمایشی.
- `language` کد زبان است (`fa`، `ar`، `en`، …). اگر معلوم نباشد `und` است. متن کوتاه بدون حروف خاص فارسی (پ چ ژ گ) ممکن است `und` شود، ولی `script` آن همچنان `Arab` است.
- `confidence` عددی بین ۰ و ۱ است. عدد موتورهای مختلف با هم قابل مقایسه نیست.

### انتخاب موتور
| `engine` | توضیح | `extract` | `ocr` |
|---|---|---|---|
| `default` | موتور پیش‌فرض تنظیمات سرور | بله | بله |
| `paddle` | PP-OCRv5 روی خود سرور | بله | بله |
| `nvidia-ocr` | nemotron-ocr-v2 | بله | بله |
| `nvidia-parse` | nemotron-3.5-parse | بله | خیر، خطای `engine_not_supported` |

- موتورهای `nvidia-*` عکس را به سرور NVIDIA می‌فرستند. سرویس هرگز خودش از `paddle` به NVIDIA نمی‌رود، حتی هنگام خطا.
- پشتیبانی فارسی در موتورهای NVIDIA هنوز تأیید نشده و در مرحله‌ی ۲ تست می‌شود.

### هدر پاسخ
هر پاسخ، حتی خطا، `X-Request-Id` دارد. در پاسخ‌های JSON همان مقدار در `request_id` هم هست.

### cache
- نتیجه‌ی `extract` و `ocr` تا ۱۰ دقیقه (اولیه) نگه داشته می‌شود. خود عکس هیچ‌وقت ذخیره نمی‌شود.
- cache برای هر کلید و هر سرور جداست، پس پروژه‌ها نتیجه‌ی هم را نمی‌بینند.
- با `"cache": false` نه از cache خوانده و نه در آن نوشته می‌شود.

## ۳. `POST /v1/extract`

`options`:

| فیلد | پیش‌فرض | توضیح |
|---|---|---|
| `engine` | `"default"` | جدول بالا |
| `cache` | `true` | |

```bash
curl http://127.0.0.1:8080/v1/extract \
  -H "Authorization: Bearer $OCR_KEY" \
  -F image=@photo.jpg \
  -F 'options={"engine":"paddle"}'
```

پاسخ `200`:
```json
{
  "api_version": "1",
  "request_id": "req_01HX3Z",
  "engine": {"name": "paddle", "model": "PP-OCRv5-mobile-arabic"},
  "cached": false,
  "duration_ms": 1840,
  "text": "سلام دنیا\nHello"
}
```
خط‌ها با `\n` و به ترتیب خواندن می‌آیند. عکس بدون متن خطا نیست و `text` آن `""` است.

## ۴. `POST /v1/ocr`

`options`:

| فیلد | پیش‌فرض | توضیح |
|---|---|---|
| `engine` | `"default"` | |
| `words` | `true` | کلمه‌ها هم برگردند |
| `style` | `true` | مشخصات فونت تخمین زده شود. `false` سریع‌تر است |
| `merge_fragments` | `true` | تکه‌های یک خط (مشکل دست‌خط) به هم وصل شوند |
| `cache` | `true` | |

پاسخ `200`:
```json
{
  "api_version": "1",
  "request_id": "req_01HX40",
  "engine": {"name": "paddle", "model": "PP-OCRv5-mobile-arabic"},
  "cached": false,
  "duration_ms": 2310,
  "image": {"width": 1080, "height": 720, "angle": 0.0},
  "text": "سلام دنیا",
  "lines": [
    {
      "id": "l1",
      "text": "سلام دنیا",
      "confidence": 0.94,
      "language": "fa",
      "script": "Arab",
      "direction": "rtl",
      "polygon": [[620, 80], [980, 80], [980, 140], [620, 140]],
      "angle": 0.0,
      "merged_from": 1,
      "style": {
        "font_category": {"status": "ok", "value": "sans", "confidence": 0.71},
        "font_name": {"status": "unknown", "value": null, "confidence": 0.0},
        "font_size_px": {"status": "ok", "value": 72.0, "confidence": 0.80},
        "bold": {"status": "ok", "value": true, "confidence": 0.77},
        "italic": {"status": "ok", "value": false, "confidence": 0.90},
        "slant_deg": {"status": "ok", "value": 0.0, "confidence": 0.90},
        "underline": {"status": "ok", "value": false, "confidence": 0.95},
        "text_color": {"status": "ok", "value": "#1A1A1A", "confidence": 0.92},
        "background_color": {"status": "ok", "value": "#FFFFFF", "confidence": 0.96}
      },
      "words": [
        {
          "id": "l1w1",
          "text": "سلام",
          "confidence": 0.95,
          "language": "und",
          "script": "Arab",
          "polygon": [[820, 80], [980, 80], [980, 140], [820, 140]],
          "polygon_source": "estimated",
          "angle": 0.0,
          "style": null
        },
        {
          "id": "l1w2",
          "text": "دنیا",
          "confidence": 0.93,
          "language": "und",
          "script": "Arab",
          "polygon": [[620, 80], [790, 80], [790, 140], [620, 140]],
          "polygon_source": "estimated",
          "angle": 0.0,
          "style": null
        }
      ]
    }
  ]
}
```

توضیح فیلدها:
- `lines` به ترتیب خواندن است و `words` به ترتیب منطقی؛ در فارسی کلمه‌ی اول سمت راست است.
- `id` فقط داخل همان پاسخ معنا دارد.
- `image.angle` زاویه‌ی کلی متن عکس است (میانه‌ی زاویه‌ی خط‌ها با وزن طول). اگر متنی نباشد `null` است.
- `merged_from` تعداد تکه‌هایی است که موتور داده و به این خط وصل شده‌اند.
- `polygon_source`: مقدار `engine` یعنی کادر را خود موتور داده و `estimated` یعنی سرویس از روی کادر خط تخمین زده است.
- `style` کلمه همان ساختار `style` خط را دارد، یا `null` است وقتی جدا تخمین زده نشده باشد. در این حالت مشخصات خط را به کار ببرید.

مشخصات فونت (`style`):
- هر مشخصه `status`، `value` و `confidence` دارد. اگر معلوم نباشد `status` برابر `"unknown"` و `value` برابر `null` است. این‌طوری نوع `value` ثابت می‌ماند.
- `font_category`: `serif`، `sans`، `handwriting` یا `other`.
- `font_name` در v1 معمولاً `unknown` است. فیلدش هست تا بعداً بدون تغییر API پر شود.
- `font_size_px` اندازه‌ی فونت به پیکسل است. شروع محاسبه ۱٫۲ برابر ارتفاع کادر خط است (اولیه).
- `slant_deg` کجی حروف است، جدا از `angle` که چرخش کل خط است. مثبت یعنی بالای حروف به راست خم شده.
- با `"style": false` فیلد `style` خط و کلمه `null` است. با `"words": false` فیلد `words` برابر `[]` است.

عکس بدون متن پاسخ `200` با `"lines": []` و `"text": ""` می‌دهد.

## ۵. `POST /v1/render`

متن قبلی را از هر کادر پاک می‌کند و متن جدید را همان‌جا می‌نویسد. ترجمه با پروژه‌ی صدازننده است.

`options`:

| فیلد | پیش‌فرض | توضیح |
|---|---|---|
| `items` | لازم | فهرست کادرها، حداکثر ۵۰۰ |
| `output_format` | `"png"` | `png`، `jpeg` یا `webp` |
| `quality` | `90` | ۱ تا ۱۰۰، فقط برای `jpeg` و `webp` |
| `response` | `"json"` | `json` یا `image` (خود فایل عکس) |

هر عضو `items`:

| فیلد | لازم | توضیح |
|---|---|---|
| `id` | بله | در نتیجه برمی‌گردد. باید یکتا باشد |
| `polygon` | بله | همان `polygon` خروجی `ocr` |
| `text` | بله | متن جدید. `""` یعنی فقط پاک شود |
| `direction` | خیر | `rtl`، `ltr` یا `auto` (پیش‌فرض، از روی متن جدید) |
| `align` | خیر | `start` (پیش‌فرض)، `center` یا `end`. در فارسی `start` یعنی راست |
| `style` | خیر | همان شیء `style` خروجی `ocr`، بدون تغییر |
| `override` | خیر | مقدارهای ساده که بر `style` مقدم‌اند |

کلیدهای مجاز `override`: `font_size_px`، `bold`، `italic`، `underline`، `text_color`، `background_color`.

نمونه‌ی `options`:
```json
{
  "response": "json",
  "output_format": "png",
  "items": [
    {
      "id": "l1",
      "polygon": [[620, 80], [980, 80], [980, 140], [620, 140]],
      "text": "Hello world",
      "align": "center",
      "style": {
        "bold": {"status": "ok", "value": true, "confidence": 0.77},
        "text_color": {"status": "ok", "value": "#1A1A1A", "confidence": 0.92}
      },
      "override": {"background_color": "#FFFFFF"}
    }
  ]
}
```

پاسخ `200` در حالت `json`:
```json
{
  "api_version": "1",
  "request_id": "req_01HX41",
  "duration_ms": 420,
  "image": {
    "width": 1080,
    "height": 720,
    "format": "png",
    "data_base64": "iVBORw0KGgo..."
  },
  "items": [
    {"id": "l1", "status": "shrunk", "font_size_px": 58.0}
  ]
}
```

`status` هر کادر:
- `ok`: با اندازه‌ی اولیه جا شد.
- `shrunk`: فونت کوچک شد تا جا شود.
- `overflow`: حتی با کوچک‌ترین اندازه (۸ پیکسل، اولیه) جا نشد و از کادر بیرون زد.
- `erased`: متن خالی بود و فقط پاک شد؛ `font_size_px` برابر `null` است.

رفتار:
- هر کادر یک خط است و سرویس متن را به چند خط نمی‌شکند. `\n` در `text` خطای `invalid_options` می‌دهد.
- فونت خروجی Vazirmatn است. مشخصه‌ی `unknown` یا ناموجود از روی پیکسل‌های همان کادر دوباره تخمین زده می‌شود و اگر نشد، مقدار ساده (غیر bold، غیر italic) به کار می‌رود.
- نقطه‌ای که در `items` نیست دست نمی‌خورد.
- پاک کردن در v1 برای پس‌زمینه‌ی ساده طراحی شده. روی پس‌زمینه‌ی شلوغ ممکن است اثر آن دیده شود.
- در حالت `image` بدنه خود فایل است و `status` کادرها برنمی‌گردد.

## ۶. `GET /v1/health`

```json
{
  "status": "ok",
  "api_version": "1",
  "service_version": "1.0.0",
  "accepting": true,
  "queue": {"running": 1, "waiting": 3, "max_waiting": 20}
}
```
- سرویس آماده `200` می‌دهد. هنگام بارگذاری مدل یا خرابی `503` با `"status": "starting"` یا `"error"`.
- صف پر، خرابی نیست: پاسخ همان `200` است با `"accepting": false`.

## ۷. `GET /v1/usage`

پارامترهای اختیاری: `from` و `to` به شکل `YYYY-MM-DD` (به وقت UTC، شامل هر دو روز). پیش‌فرض ۳۰ روز اخیر است.

```json
{
  "api_version": "1",
  "request_id": "req_01HX42",
  "from": "2026-12-01",
  "to": "2026-12-29",
  "limit": null,
  "keys": [
    {
      "name": "gap",
      "days": [
        {"date": "2026-12-29", "extract": 12, "ocr": 140, "render": 95, "errors": 2}
      ]
    }
  ]
}
```
- هر کلید فقط مصرف خودش را می‌بیند و کلید مدیر همه را.
- `"limit": null` یعنی نامحدود.
- آمار فقط مربوط به همین سرور است. برای جمع کل باید از همه‌ی سرورها پرسید.

`GET /status` همین آمار و وضعیت صف را در یک صفحه‌ی HTML نشان می‌دهد. ورود با HTTP Basic است و رمز آن کلید مدیر است.

## ۸. خطاها

```json
{
  "api_version": "1",
  "request_id": "req_01HX43",
  "error": {
    "code": "busy",
    "message": "Queue is full, try again later.",
    "retryable": true
  }
}
```
کد برنامه باید به `code` تکیه کند، نه به متن `message`.

| HTTP | `code` | معنی | `retryable` |
|---|---|---|---|
| 400 | `invalid_request` | بدنه ناقص یا خراب است | `false` |
| 400 | `invalid_options` | `options` نادرست است | `false` |
| 400 | `invalid_image` | فایل عکس باز نمی‌شود | `false` |
| 400 | `engine_not_supported` | این موتور برای این کار نیست یا روی این سرور فعال نیست | `false` |
| 401 | `unauthorized` | کلید نیست یا نادرست است | `false` |
| 404 | `not_found` | مسیر وجود ندارد | `false` |
| 405 | `method_not_allowed` | متد نادرست است | `false` |
| 413 | `image_too_large` | حجم یا ابعاد بیش از حد است | `false` |
| 415 | `unsupported_format` | قالب عکس پشتیبانی نمی‌شود | `false` |
| 500 | `internal_error` | خطای داخلی | `true` |
| 502 | `engine_error` | موتور بیرونی (NVIDIA) خطا داد | `true` |
| 503 | `busy` | صف پر است. هدر `Retry-After` دارد | `true` |
| 503 | `starting` | مدل هنوز بارگذاری نشده | `true` |
| 504 | `timeout` | بیش از ۶۰ ثانیه (اولیه) طول کشید، با احتساب صف | `true` |

## ۹. کار با چند سرور
1. پروژه‌ی صدازننده فهرستی از آدرس‌ها و یک کلید دارد و درخواست‌ها را به نوبت بین آن‌ها پخش می‌کند.
2. اگر `retryable` برابر `true` بود یا اتصال برقرار نشد، همان درخواست را به سرور بعدی بفرستد. تکرار بی‌خطر است، چون هیچ درخواستی داده‌ی پروژه را تغییر نمی‌دهد.
3. هر سرور حداکثر یک بار امتحان شود و بعد خطا به کاربر برسد.
4. اگر `retryable` برابر `false` بود، سرور دیگر هم همان جواب را می‌دهد و تکرار نشود. استثنا `engine_not_supported` است، اگر تنظیم سرورها یکی نباشد.

## ۱۰. قانون نسخه
- در v1 فقط فیلد، مقدار یا endpoint جدید اضافه می‌شود. هیچ فیلدی حذف نمی‌شود و معنی یا نوعش عوض نمی‌شود.
- پروژه‌ها باید فیلد ناشناخته‌ی پاسخ را نادیده بگیرند.
- تغییر ناسازگار یعنی `/v2`، و v1 کنار آن کار می‌کند.
- عوض شدن موتور یا مدل فقط `engine` و کیفیت نتیجه را تغییر می‌دهد، نه ساختار JSON را.
