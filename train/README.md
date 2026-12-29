# آموزش مدل رقم و خط

`script.onnx` در هر ستون یک خط می‌گوید فارسی است، لاتین یا رقم فارسی، و رقم‌ها را می‌خواند. داده کاملاً ساختگی است.

پوشه‌ی فونت‌ها فایل‌های `ttf` عربی و لاتین از [google/fonts](https://github.com/google/fonts) دارد. فونت‌های Vazirmatn، Noto Naskh Arabic، Lalezar، Noto Nastaliq Urdu و Gulzar عمداً در آموزش نیستند، چون تست با آن‌هاست.

```bash
pip install jax optax onnx fonttools opencv-python-headless pillow
```
```bash
python train/train_script.py FONT_DIR models/script.onnx 24000 6
```
