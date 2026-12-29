"""Decode an uploaded image safely."""
import io
import warnings

import numpy as np
from PIL import Image, ImageOps

FORMATS = ("JPEG", "PNG", "WEBP")


class ImageError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def decode(data, max_pixels=20_000_000):
    """BGR array with the EXIF rotation applied and transparent parts white."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the size is checked right below
            im = Image.open(io.BytesIO(data))
    except Image.DecompressionBombError:
        raise ImageError("image_too_large", "The image has too many pixels.") from None
    except Exception:
        raise ImageError("unsupported_format" if data else "invalid_image", "Not a JPEG, PNG or WebP image.") from None
    if im.format not in FORMATS:
        raise ImageError("unsupported_format", "Not a JPEG, PNG or WebP image.")
    if im.width * im.height > max_pixels:
        raise ImageError("image_too_large", f"The image has more than {max_pixels / 1e6:g} megapixels.")
    if min(im.size) < 8:
        raise ImageError("invalid_image", "The image is smaller than 8 pixels.")
    try:
        im = ImageOps.exif_transpose(im)
        if im.mode.startswith("I"):  # 16-bit grey
            a = np.asarray(im, np.float32)
            im = Image.fromarray((a / max(1.0, a.max() / 255 if a.max() > 255 else 1.0)).astype(np.uint8))
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            im = im.convert("RGBA")
            white = Image.new("RGB", im.size, "white")
            white.paste(im, mask=im.getchannel("A"))
            im = white
        return np.asarray(im.convert("RGB"))[:, :, ::-1].copy()
    except Exception:
        raise ImageError("invalid_image", "The image file is damaged.") from None


def encode(img, fmt, quality=90):
    b, kw = io.BytesIO(), {}
    if fmt == "png":
        kw = {"compress_level": 3}
    elif fmt == "jpeg":
        kw = {"quality": quality, "subsampling": 0 if quality >= 90 else 2}
    else:
        kw = {"quality": quality, "method": 3}
        if max(img.shape[:2]) > 16383:
            raise ImageError("invalid_options", "webp allows at most 16383 pixels per side.")
    Image.fromarray(img[:, :, ::-1]).save(b, fmt.upper(), **kw)
    return b.getvalue()
