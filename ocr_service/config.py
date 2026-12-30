"""Settings, all from environment variables, so that one image runs anywhere."""
import os
from dataclasses import dataclass, field


class ConfigError(Exception):
    pass


def number(name, default, low, high, kind=int):
    raw = os.environ.get(name, "")
    try:
        v = kind(raw) if raw else default
    except ValueError:
        raise ConfigError(f"{name} must be a number") from None
    if not low <= v <= high:
        raise ConfigError(f"{name} must be between {low} and {high}")
    return v


def read_keys(text):
    """`name:key` entries separated by commas or new lines. Lines starting with # are comments."""
    keys = {}
    for item in text.replace(",", "\n").splitlines():
        item = item.strip()
        if not item or item.startswith("#"):
            continue
        name, _, key = (x.strip() for x in item.partition(":"))
        if not name or len(key) < 16:
            raise ConfigError(f"API key of {name or 'an unnamed entry'!r} must look like name:key, with at least 16 characters")
        if name in keys or key in keys.values():
            raise ConfigError(f"API key of {name!r} is listed twice")
        keys[name] = key
    return keys


@dataclass(frozen=True)
class Config:
    keys: dict = field(repr=False)
    admin_key: str = field(default="", repr=False)
    host: str = "127.0.0.1"
    port: int = 8080
    models: str = "models"
    data: str = "data"
    engine: str = "paddle"
    threads: int = 1
    workers: int = 1
    nice: int = 10
    max_waiting: int = 20
    max_bytes: int = 10 * 1024 * 1024
    max_pixels: int = 20_000_000
    timeout: float = 60.0
    cache_ttl: float = 600.0
    slow_url: str = ""  # the llama.cpp server for handwriting; empty: not installed
    slow_timeout: float = 300.0
    slow_waiting: int = 3

    @classmethod
    def from_env(cls):
        text = os.environ.get("OCR_KEYS", "")
        path = os.environ.get("OCR_KEYS_FILE", "")
        if path:
            try:
                with open(path, encoding="utf-8") as f:
                    text += "\n" + f.read()
            except OSError as e:
                raise ConfigError(f"cannot read OCR_KEYS_FILE: {e.strerror}") from None
        keys = read_keys(text)
        if not keys:
            raise ConfigError("no API key: set OCR_KEYS or OCR_KEYS_FILE (name:key)")
        admin = os.environ.get("OCR_ADMIN_KEY", "")
        if admin and (len(admin) < 16 or admin in keys.values()):
            raise ConfigError("OCR_ADMIN_KEY must have at least 16 characters and differ from the API keys")
        return cls(
            keys=keys, admin_key=admin,
            host=os.environ.get("OCR_HOST", cls.host), port=number("OCR_PORT", cls.port, 1, 65535),
            models=os.environ.get("OCR_MODELS", cls.models), data=os.environ.get("OCR_DATA", cls.data),
            engine=os.environ.get("OCR_ENGINE", cls.engine),
            threads=number("OCR_THREADS", cls.threads, 1, 64), workers=number("OCR_WORKERS", cls.workers, 1, 64),
            nice=number("OCR_NICE", cls.nice, 0, 19), max_waiting=number("OCR_MAX_WAITING", cls.max_waiting, 0, 1000),
            max_bytes=int(number("OCR_MAX_MB", 10, 0.1, 100, float) * 1024 * 1024),
            max_pixels=int(number("OCR_MAX_MEGAPIXELS", 20, 0.1, 100, float) * 1e6),
            timeout=number("OCR_TIMEOUT", cls.timeout, 1, 600, float),
            cache_ttl=number("OCR_CACHE_SECONDS", cls.cache_ttl, 0, 86400, float),
            slow_url=os.environ.get("OCR_HANDWRITING_URL", ""),
            slow_timeout=number("OCR_HANDWRITING_TIMEOUT", cls.slow_timeout, 10, 1800, float),
            slow_waiting=number("OCR_HANDWRITING_WAITING", cls.slow_waiting, 0, 100))
