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
from typing import Literal

import cv2
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException

from . import result
from .config import Config
from .engines.base import DeadlineExceeded, EngineError
from .image import ImageError, decode
from .jobs import Busy, Jobs
from .store import Cache, Usage

VERSION = "0.4.0"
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
    engine: Literal["default", "paddle", "nvidia-ocr", "nvidia-parse"] = "default"
    cache: StrictBool = True


class OcrOptions(Options):
    words: StrictBool = True
    style: StrictBool = True
    merge_fragments: StrictBool = True


def default_engines(cfg):
    from .engines.ppocr import PPOCR
    return {"paddle": PPOCR(cfg.models, cfg.threads)}


def default_styler(cfg):
    from .style import Style
    return Style(cfg.models, cfg.threads)


def create_app(cfg=None, engines=default_engines, styler=default_styler):
    cfg = cfg or Config.from_env()
    jobs, cache = Jobs(cfg.workers, cfg.max_waiting), Cache(cfg.cache_ttl)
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

    async def recognise(request, kind, model, make):
        name = caller(request)
        if name is None:
            raise ApiError("unauthorized", "The admin key only reads usage.")
        began = time.monotonic()
        ok = False
        try:
            if state["status"] != "ok":
                raise ApiError("starting", "The models are not ready.")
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
                try:
                    body = await jobs.run(work, began + cfg.timeout)
                except Busy:
                    raise ApiError("busy", "The queue is full, try again later.") from None
                except DeadlineExceeded:
                    raise ApiError("timeout", f"Not finished within {cfg.timeout:g} seconds.") from None
                except ImageError as e:
                    raise ApiError(e.code, str(e)) from None
                except EngineError:
                    log.exception("%s engine error", request.state.request_id)
                    raise ApiError("engine_error", "The OCR engine failed.") from None
                if opts.cache:
                    cache.put(key, body)
            ok = True
            return reply(request, {"engine": {"name": engine.name, "model": engine.model}, "cached": hit,
                                   "duration_ms": round((time.monotonic() - began) * 1000), **body})
        finally:
            await asyncio.to_thread(state["usage"].add, name, kind, *([] if ok else ["errors"]))

    @app.post("/v1/extract")
    async def extract(request: Request):
        return await recognise(request, "extract", Options, lambda engine, img, o, check: {
            "text": result.text_of(result.arranged(engine(img, check=check)))})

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

    @app.get("/v1/health")
    async def health():
        return JSONResponse({
            "status": state["status"], "api_version": "1", "service_version": VERSION,
            "accepting": state["status"] == "ok" and jobs.accepting,
            "queue": {"running": jobs.running, "waiting": jobs.waiting, "max_waiting": cfg.max_waiting}},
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
