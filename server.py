"""Hardened FastAPI server powering Folio (local & Vercel serverless)."""

from __future__ import annotations

import io
import json
import os
import time
import zipfile
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_engine import RAGEngine, SUPPORTED_EXTENSIONS

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
IS_VERCEL = bool(os.getenv("VERCEL"))
# Vercel Functions cap request bodies at 4.5 MB; keep local generous at 15 MB
MAX_FILE_BYTES = (4 if IS_VERCEL else 15) * 1024 * 1024
ALLOW_RUNTIME_KEY_OVERRIDE = os.getenv("ALLOW_RUNTIME_KEY_OVERRIDE", "false" if IS_VERCEL else "true").lower() == "true"

# Load optional local .env file (never used on Vercel — Vercel injects env vars securely)
if not IS_VERCEL:
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        for raw_line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ and value:
                os.environ[key] = value

engine = RAGEngine(BASE_DIR)

# Disable Swagger/ReDoc in production deployments to shrink public attack surface
app = FastAPI(
    title="Folio",
    version="1.0.0",
    docs_url=None if IS_VERCEL else "/docs",
    redoc_url=None if IS_VERCEL else "/redoc",
    openapi_url=None if IS_VERCEL else "/openapi.json",
)

# Simple in-memory per-IP rate limiter (pair with Vercel WAF Rate Limiting for distributed traffic)
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def _check_rate_limit(request: Request, bucket: str, max_requests: int, window_sec: int = 60) -> None:
    forwarded = request.headers.get("x-forwarded-for", "")
    client_ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")
    key = f"{bucket}:{client_ip}"
    now = time.monotonic()
    q = _RATE_BUCKETS[key]
    while q and now - q[0] > window_sec:
        q.popleft()
    if len(q) >= max_requests:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a moment and try again.")
    q.append(now)


# Strict Content-Security-Policy (no 'unsafe-inline' scripts or styles, no framing, same-origin only)
_CSP_DIRECTIVES = [
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' https://fonts.googleapis.com",
    "font-src 'self' https://fonts.gstatic.com",
    "img-src 'self' data: blob:",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
]
if IS_VERCEL:
    _CSP_DIRECTIVES.append("upgrade-insecure-requests")
CSP_HEADER = "; ".join(_CSP_DIRECTIVES)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    # Guard against oversized non-multipart JSON payloads early
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_FILE_BYTES + 1024 * 1024:
        return JSONResponse(status_code=413, content={"detail": "Request payload too large."})

    response = await call_next(request)
    response.headers["Content-Security-Policy"] = CSP_HEADER
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    if IS_VERCEL:
        response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains; preload"
    return response


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=16)
    active_doc_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=10)
    mode: str | None = Field(default=None, pattern="^(local|gemini)$")
    model: str | None = Field(default=None, max_length=64)
    strict_grounding: bool | None = None


class DocumentToggleRequest(BaseModel):
    enabled: bool


class SettingsUpdateRequest(BaseModel):
    mode: str | None = Field(default=None, pattern="^(local|gemini)$")
    model: str | None = Field(default=None, max_length=64)
    top_k: int | None = Field(default=None, ge=1, le=10)
    chunk_size: int | None = Field(default=None, ge=300, le=1400)
    chunk_overlap: int | None = Field(default=None, ge=0, le=250)
    strict_grounding: bool | None = None
    use_gemini_embeddings: bool | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    api_key: str | None = Field(default=None, max_length=256)


class TestKeyRequest(BaseModel):
    api_key: str | None = Field(default=None, max_length=256)
    model: str | None = Field(default=None, max_length=64)


@app.get("/api/health")
def health() -> dict[str, Any]:
    s = engine.get_public_settings()
    return {
        "status": "ok",
        "effective_mode": s["effective_mode"],
        "has_api_key": s["has_api_key"],
        "documents": s["total_documents"],
        "chunks": s["total_chunks"],
        "allow_key_override": ALLOW_RUNTIME_KEY_OVERRIDE,
    }


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    data = engine.get_public_settings()
    data["allow_key_override"] = ALLOW_RUNTIME_KEY_OVERRIDE
    data["max_file_mb"] = MAX_FILE_BYTES // (1024 * 1024)
    return data


@app.post("/api/settings")
def update_settings(req: SettingsUpdateRequest, request: Request) -> dict[str, Any]:
    _check_rate_limit(request, "settings", max_requests=20, window_sec=60)
    payload = req.model_dump(exclude_none=True)

    # Never allow anonymous internet users on Vercel to override server API key
    if not ALLOW_RUNTIME_KEY_OVERRIDE:
        payload.pop("api_key", None)
        # In public deployments, prevent expensive global re-chunking from anonymous users
        payload.pop("chunk_size", None)
        payload.pop("chunk_overlap", None)

    updated, reindexed = engine.update_settings(payload)
    updated["allow_key_override"] = ALLOW_RUNTIME_KEY_OVERRIDE
    return {"settings": updated, "reindexed": reindexed}


@app.post("/api/settings/test-key")
def test_api_key(req: TestKeyRequest, request: Request) -> dict[str, Any]:
    if not ALLOW_RUNTIME_KEY_OVERRIDE:
        raise HTTPException(
            status_code=403,
            detail="Runtime API key testing is disabled on public deployments. Configure GEMINI_API_KEY in Vercel Environment Variables.",
        )
    _check_rate_limit(request, "test-key", max_requests=6, window_sec=60)
    return engine.test_api_key(api_key=req.api_key, model=req.model)


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    return {
        "documents": engine.list_documents(),
        "total_chunks": len(engine.chunks),
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "max_file_mb": MAX_FILE_BYTES // (1024 * 1024),
    }


@app.post("/api/documents/upload")
async def upload_documents(request: Request, files: list[UploadFile] = File(...)) -> dict[str, Any]:
    _check_rate_limit(request, "upload", max_requests=10, window_sec=60)
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > 5:
        raise HTTPException(status_code=400, detail="Maximum 5 files per upload.")

    ingested: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for f in files:
        name = f.filename or "upload.txt"
        try:
            content = await f.read(MAX_FILE_BYTES + 1)
            if len(content) > MAX_FILE_BYTES:
                raise ValueError(f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit.")
            if not content:
                raise ValueError("File is empty.")
            doc = engine.ingest_bytes(name, content, is_sample=False)
            ingested.append({
                "doc_id": doc.doc_id,
                "filename": doc.filename,
                "extension": doc.extension,
                "size_bytes": doc.size_bytes,
                "chunk_count": doc.chunk_count,
                "enabled": doc.enabled,
                "is_sample": doc.is_sample,
                "uploaded_at": doc.uploaded_at,
                "page_count": doc.page_count,
            })
        except ValueError as exc:
            errors.append({"filename": name, "error": str(exc)})
        except Exception:
            errors.append({"filename": name, "error": "Could not parse this document."})

    if not ingested and errors:
        raise HTTPException(status_code=400, detail=errors[0]["error"])

    return {
        "uploaded": ingested,
        "errors": errors,
        "documents": engine.list_documents(),
        "total_chunks": len(engine.chunks),
    }


@app.post("/api/documents/reset-samples")
def reset_samples(request: Request) -> dict[str, Any]:
    _check_rate_limit(request, "docs", max_requests=10, window_sec=60)
    added = engine.seed_sample_docs()
    return {
        "added": added,
        "documents": engine.list_documents(),
        "total_chunks": len(engine.chunks),
    }


@app.patch("/api/documents/{doc_id}")
def toggle_document(doc_id: str, req: DocumentToggleRequest) -> dict[str, Any]:
    doc = engine.set_document_enabled(doc_id, req.enabled)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"doc_id": doc.doc_id, "enabled": doc.enabled}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, Any]:
    ok = engine.delete_document(doc_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": doc_id, "total_chunks": len(engine.chunks)}


@app.get("/api/documents/{doc_id}/chunks")
def get_document_chunks(doc_id: str) -> dict[str, Any]:
    if doc_id not in engine.documents:
        raise HTTPException(status_code=404, detail="Document not found.")
    doc = engine.documents[doc_id]
    return {
        "doc_id": doc.doc_id,
        "filename": doc.filename,
        "chunks": engine.get_document_chunks(doc_id),
    }


@app.post("/api/chat")
def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    _check_rate_limit(request, "chat", max_requests=25, window_sec=60)

    # Sanitize conversation history roles and lengths to prevent prompt/token abuse
    safe_history: list[dict[str, str]] = []
    for turn in req.history[-10:]:
        role = turn.get("role", "")
        content = (turn.get("content") or "").strip()[:3000]
        if role in {"user", "assistant"} and content:
            safe_history.append({"role": role, "content": content})

    def event_generator():
        try:
            for event in engine.stream_chat(
                message=req.message.strip(),
                history=safe_history,
                active_doc_ids=req.active_doc_ids,
                top_k=req.top_k,
                mode=req.mode,
                model=req.model,
                strict_grounding=req.strict_grounding,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception:
            yield f"data: {json.dumps({'type': 'error', 'message': 'An unexpected error occurred while processing your request.'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_file))


@app.get("/logos")
def serve_logos() -> FileResponse:
    logos_file = STATIC_DIR / "logos.html"
    if not logos_file.exists():
        raise HTTPException(status_code=404, detail="Logos page not found.")
    return FileResponse(str(logos_file))


@app.get("/api/logos-pack.zip")
def download_logos_zip() -> Response:
    logos_dir = STATIC_DIR / "logos"
    if not logos_dir.exists():
        raise HTTPException(status_code=404, detail="Logos directory not found.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(logos_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in {".png", ".jpg"}:
                zf.write(f, arcname=f.name)
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="folio-logos-pack.zip"'},
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="127.0.0.1", port=port, reload=False)
