"""HTTP API v1. The contract is docs/api-v1.md."""
import asyncio
import base64
import contextlib
import datetime
import hashlib
import hmac
import html
import logging
import secrets
import time
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, field_validator, model_validator
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException

from . import result
from .config import Config
from .engines.base import DeadlineExceeded, EngineError
from .geometry import size
from .image import ImageError, decode, encode
from .jobs import Busy, Jobs
from .render import render
from .store import Cache, Usage

VERSION = "0.6.0"
log = logging.getLogger("ocr")

# code: (HTTP status, retryable)
ERRORS = {
    "invalid_request": (400, False), "invalid_options": (400, False), "invalid_image": (400, False),
    "engine_not_supported": (400, False), "unauthorized": (401, False), "not_found": (404, False),
    "method_not_allowed": (405, False), "image_too_large": (413, False), "unsupported_format": (415, False),
    "internal_error": (500, True), "engine_error": (502, True), "busy": (503, True), "starting": (503, True),
    "timeout": (504, True)}


class ApiError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engine: Literal["default", "paddle", "handwriting", "nvidia-ocr", "nvidia-parse"] = "default"
    cache: StrictBool = True


class OcrOptions(Options):
    words: StrictBool = True
    style: StrictBool = True
    merge_fragments: StrictBool = True


Number = Annotated[float, Field(allow_inf_nan=False)]
Polygon = Annotated[list[Annotated[list[Number], Field(min_length=2, max_length=2)]], Field(min_length=4, max_length=4)]
Colour = Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")]
FontSize = Annotated[float, Field(ge=1, le=1000)]


class Override(BaseModel):
    model_config = ConfigDict(extra="forbid")
    font_size_px: FontSize | None = None
    bold: StrictBool | None = None
    italic: StrictBool | None = None
    underline: StrictBool | None = None
    text_color: Colour | None = None
    background_color: Colour | None = None


class GivenStyle(Override):
    """The plain values of a `style` object from `ocr`; what is unknown there is absent here."""
    model_config = ConfigDict(extra="ignore")
    slant_deg: Annotated[float, Field(ge=-90, le=90)] | None = None

    @model_validator(mode="before")
    @classmethod
    def plain(cls, v):
        if not isinstance(v, dict) or not all(isinstance(x, dict) for x in v.values()):
            raise ValueError("send the `style` object of `ocr` unchanged, or use `override`")
        return {k: x.get("value") for k, x in v.items() if x.get("status") == "ok"}


class RenderItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Annotated[str, Field(min_length=1, max_length=200)]
    polygon: Polygon | None = None
    lines: Annotated[list[Polygon], Field(min_length=1, max_length=200)] | None = None
    text: Annotated[str, Field(max_length=5000)]
    direction: Literal["rtl", "ltr", "auto"] = "auto"
    align: Literal["start", "center", "end"] = "start"
    style: GivenStyle = Field(default_factory=lambda: GivenStyle.model_construct())
    override: Override = Field(default_factory=Override)

    @field_validator("text")
    @classmethod
    def one_line(cls, v):
        if any(ord(c) < 32 and c != "\t" or c in "\x7f\u2028\u2029" for c in v):
            raise ValueError("line breaks and control characters are not allowed")
        return v

    @model_validator(mode="after")
    def one_place(self):
        if (self.polygon is None) == (self.lines is None):
            raise ValueError("send either `polygon` or `lines`")
        return self

    def quads(self, shape):
        out = [np.float32(q) for q in self.lines or [self.polygon]]
        far = max(shape[:2])
        for q in out:
            w, h = size(q)
            if np.abs(q).max() > 2 * far or not cv2.isContourConvex(q) or min(w, h) < 3 or w > 300 * h:
                raise ApiError("invalid_options", f"items: the polygon of {self.id[:50]!r} is not a usable box.")
        return out


class RenderOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: Annotated[list[RenderItem], Field(min_length=1, max_length=500)]
    output_format: Literal["png", "jpeg", "webp"] = "png"
    quality: Annotated[int, Field(ge=1, le=100, strict=True)] = 90
    response: Literal["json", "image"] = "json"

    @model_validator(mode="after")
    def unique(self):
        if len({x.id for x in self.items}) < len(self.items):
            raise ValueError("every item needs its own `id`")
        if sum(len(x.lines or [1]) for x in self.items) > 1000:
            raise ValueError("more than 1000 lines in all items together")
        return self


def default_engines(cfg):
    from .engines.ppocr import PPOCR
    found = {"paddle": PPOCR(cfg.models, cfg.threads)}
    if cfg.slow_url:
        from .engines.handwriting import Handwriting
        found["handwriting"] = Handwriting(cfg.slow_url, found["paddle"], cfg.slow_timeout)
    return found


def default_styler(cfg):
    from .style import Style
    return Style(cfg.models, cfg.threads)


def create_app(cfg=None, engines=default_engines, styler=default_styler):
    cfg = cfg or Config.from_env()
    jobs, cache = Jobs(cfg.workers, cfg.max_waiting), Cache(cfg.cache_ttl)
    slow_jobs = Jobs(1, cfg.slow_waiting)  # of its own, so that handwriting never holds up the fast engine
    state = {"status": "starting", "engines": {}}

    @contextlib.asynccontextmanager
    async def lifespan(app):
        state["usage"] = Usage(cfg.data)

        def load():
            cv2.setNumThreads(cfg.threads)
            return engines(cfg), styler(cfg)

        async def start():
            try:
                state["engines"], state["styler"] = await asyncio.get_running_loop().run_in_executor(jobs.pool, load)
                if cfg.engine not in state["engines"]:
                    raise RuntimeError(f"default engine {cfg.engine!r} is not available")
                state["status"] = "ok"
            except Exception:
                log.exception("could not load the engines")
                state["status"] = "error"
        task = asyncio.create_task(start())
        yield
        task.cancel()
        jobs.close()
        slow_jobs.close()
        state["usage"].close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def reply(request, body, status=200, headers=None):
        rid = request.state.request_id
        return JSONResponse({"api_version": "1", "request_id": rid, **body}, status, {"X-Request-Id": rid, **(headers or {})})

    def failure(request, code, message):
        status, retry = ERRORS[code]
        headers = {"Retry-After": "2"} if code in ("busy", "starting") else {}
        if code == "unauthorized":
            headers["WWW-Authenticate"] = "Basic" if request.url.path == "/status" else "Bearer"
        return reply(request, {"error": {"code": code, "message": message, "retryable": retry}}, status, headers)

    @app.middleware("http")
    async def outer(request, call_next):
        request.state.request_id = "req_" + secrets.token_hex(8)
        try:
            return await call_next(request)
        except Exception:
            log.exception("%s failed", request.state.request_id)
            return failure(request, "internal_error", "Internal error.")

    @app.exception_handler(ApiError)
    async def api_error(request, e):
        return failure(request, e.code, e.message)

    @app.exception_handler(HTTPException)
    async def http_error(request, e):
        code = {404: "not_found", 405: "method_not_allowed"}.get(e.status_code, "invalid_request")
        return failure(request, code, str(e.detail))

    def caller(request):
        """Name of the project, or None for the admin."""
        kind, _, token = request.headers.get("authorization", "").partition(" ")
        if kind.lower() == "bearer":
            token, found = token.strip().encode(), ""
            for name, key in cfg.keys.items():
                if hmac.compare_digest(key.encode(), token):
                    found = name
            if found:
                return found
            if cfg.admin_key and hmac.compare_digest(cfg.admin_key.encode(), token):
                return None
        raise ApiError("unauthorized", "Missing or wrong API key.")

    async def form(request, model):
        """The image bytes and the checked options."""
        limit = cfg.max_bytes + 1024 * 1024  # room for the options
        too_large = ApiError("image_too_large", f"The image is larger than {cfg.max_bytes / 1048576:g} MB.")
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > limit:
            raise too_large
        seen = 0

        async def receive():
            nonlocal seen
            m = await request.receive()
            seen += len(m.get("body", b""))
            if seen > limit:
                raise too_large
            return m
        if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
            raise ApiError("invalid_request", "Send multipart/form-data with an `image` file.")
        try:
            async with Request(request.scope, receive).form(max_files=1, max_fields=1, max_part_size=1024 * 1024) as f:
                extra = set(f) - {"image", "options"}
                if extra:
                    raise ApiError("invalid_request", f"Unknown form field: {sorted(extra)[0][:50]}")
                if isinstance(f.get("image"), (str, type(None))):
                    raise ApiError("invalid_request", "The `image` file is missing.")
                data, raw = await f["image"].read(), f.get("options", "{}")
        except (MultiPartException, HTTPException) as e:
            raise ApiError("invalid_request", str(getattr(e, "message", "") or getattr(e, "detail", "Bad form."))) from None
        if len(data) > cfg.max_bytes:
            raise too_large
        if not isinstance(raw, str):
            raise ApiError("invalid_options", "`options` must be text, not a file.")
        try:
            return data, model.model_validate_json(raw or "{}")
        except ValidationError as e:
            first = e.errors(include_url=False, include_input=False)[0]
            where = ".".join(map(str, first["loc"]))
            raise ApiError("invalid_options", f"{where + ': ' if where else ''}{first['msg']}") from None

    @contextlib.asynccontextmanager
    async def counted(request, kind):
        """Check the key and count the request, failed ones too."""
        name = caller(request)
        if name is None:
            raise ApiError("unauthorized", "The admin key only reads usage.")
        ok = False
        try:
            if state["status"] != "ok":
                raise ApiError("starting", "The models are not ready.")
            yield name
            ok = True
        finally:
            await asyncio.to_thread(state["usage"].add, name, kind, *([] if ok else ["errors"]))

    async def run(request, work, began, slow=False):
        limit = cfg.slow_timeout if slow else cfg.timeout
        try:
            return await (slow_jobs if slow else jobs).run(work, began + limit)
        except Busy:
            raise ApiError("busy", "The queue is full, try again later.") from None
        except DeadlineExceeded:
            raise ApiError("timeout", f"Not finished within {limit:g} seconds.") from None
        except ImageError as e:
            raise ApiError(e.code, str(e)) from None
        except EngineError:
            log.exception("%s engine error", request.state.request_id)
            raise ApiError("engine_error", "The OCR engine failed.") from None

    async def recognise(request, kind, model, make):
        began = time.monotonic()
        async with counted(request, kind) as name:
            data, opts = await form(request, model)
            chosen = cfg.engine if opts.engine == "default" else opts.engine
            engine = state["engines"].get(chosen)
            if engine is None or kind not in getattr(engine, "kinds", ("extract", "ocr")):
                raise ApiError("engine_not_supported", f"Engine {chosen} is not available for {kind} on this server.")
            key = (kind, name, chosen, opts.model_dump_json(exclude={"cache", "engine"}), hashlib.sha256(data).digest())
            body = cache.get(key) if opts.cache else None
            hit = body is not None
            if not hit:
                def work(check):
                    img = decode(data, cfg.max_pixels)
                    check()
                    return make(engine, img, opts, check)
                body = await run(request, work, began, chosen == "handwriting")
                if opts.cache:
                    cache.put(key, body)
            return reply(request, {"engine": {"name": engine.name, "model": engine.model}, "cached": hit,
                                   "duration_ms": round((time.monotonic() - began) * 1000), **body})

    @app.post("/v1/extract")
    async def extract(request: Request):
        def read(engine, img, o, check):
            if engine.name == "handwriting":
                text, cut = engine.read(img, check)
                return {"text": text, "truncated": cut}
            return {"text": result.text_of(result.arranged(engine(img, check=check)))}
        return await recognise(request, "extract", Options, read)

    def read_page(engine, img, o, check):
        lines = engine(img, merge=o.merge_fragments, check=check)
        if o.style:
            for x in lines:
                check()
                x.style = state["styler"](img, x.quad, x.text)
        return result.build(lines, img.shape, o.words, o.style)

    @app.post("/v1/ocr")
    async def ocr(request: Request):
        return await recognise(request, "ocr", OcrOptions, read_page)

    @app.post("/v1/render")
    async def render_page(request: Request):
        began = time.monotonic()
        async with counted(request, "render"):
            data, opts = await form(request, RenderOptions)

            def work(check):
                img = decode(data, cfg.max_pixels)
                items = [{"id": x.id, "quads": x.quads(img.shape), "text": x.text, "direction": x.direction, "align": x.align,
                          "style": x.style.model_dump(), "override": x.override.model_dump()} for x in opts.items]
                check()
                done = render(img, items, check)
                check()
                return img.shape, encode(img, opts.output_format, opts.quality), done
            shape, file, done = await run(request, work, began)
            if opts.response == "image":
                return Response(file, media_type="image/" + opts.output_format,
                                headers={"X-Request-Id": request.state.request_id})
            return reply(request, {
                "duration_ms": round((time.monotonic() - began) * 1000),
                "image": {"width": shape[1], "height": shape[0], "format": opts.output_format,
                          "data_base64": await asyncio.to_thread(lambda: base64.b64encode(file).decode())},
                "items": done})

    @app.get("/v1/health")
    async def health():
        slow = state["engines"].get("handwriting")
        extra = {} if slow is None else {"handwriting": {
            "ready": await asyncio.to_thread(slow.ready), "running": slow_jobs.running, "waiting": slow_jobs.waiting}}
        return JSONResponse({
            "status": state["status"], "api_version": "1", "service_version": VERSION,
            "accepting": state["status"] == "ok" and jobs.accepting,
            "queue": {"running": jobs.running, "waiting": jobs.waiting, "max_waiting": cfg.max_waiting}, **extra},
            200 if state["status"] == "ok" else 503)

    def period(request):
        today = datetime.datetime.now(datetime.timezone.utc).date()
        try:
            end = datetime.date.fromisoformat(request.query_params.get("to") or today.isoformat())
            start = datetime.date.fromisoformat(request.query_params.get("from") or (end - datetime.timedelta(29)).isoformat())
        except (ValueError, OverflowError):
            raise ApiError("invalid_request", "Dates must look like 2026-12-29.") from None
        if start > end:
            raise ApiError("invalid_request", "`from` is after `to`.")
        return start.isoformat(), end.isoformat()

    @app.get("/v1/usage")
    async def usage(request: Request):
        name = caller(request)
        start, end = period(request)
        rows = await asyncio.to_thread(state["usage"].report, [name] if name else list(cfg.keys), start, end)
        return reply(request, {"from": start, "to": end, "limit": None, "keys": rows})

    @app.get("/status")
    async def status(request: Request):
        kind, _, token = request.headers.get("authorization", "").partition(" ")
        try:
            password = base64.b64decode(token, validate=True).partition(b":")[2] if kind.lower() == "basic" else b""
        except ValueError:
            password = b""
        if not cfg.admin_key or not hmac.compare_digest(password, cfg.admin_key.encode()):
            raise ApiError("unauthorized", "The admin key is needed.")
        start, end = period(request)
        rows = await asyncio.to_thread(state["usage"].report, list(cfg.keys), start, end)
        cells = "".join(
            f"<tr><td>{html.escape(k['name'])}<td>{d['date']}" + "".join(f"<td>{d[c]}" for c in Usage.COLUMNS)
            for k in rows for d in reversed(k["days"]))
        return HTMLResponse(f"""<!DOCTYPE html><html lang="fa" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>وضعیت OCR</title>
<style>body{{font-family:Vazirmatn,Tahoma,sans-serif;margin:2rem auto;max-width:50rem;padding:0 1rem}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ccc;padding:.4rem;text-align:right}}</style>
<h1>وضعیت OCR</h1><p>وضعیت: <b>{state["status"]}</b> | نسخه: {VERSION} | در حال اجرا: {jobs.running} | در صف: {jobs.waiting} از {jobs.max_waiting}</p>
<table><tr><th>پروژه<th>روز (UTC)<th>extract<th>ocr<th>render<th>خطا</tr>{cells}</table></html>""",
                            headers={"X-Request-Id": request.state.request_id, "Cache-Control": "no-store"})
    return app
