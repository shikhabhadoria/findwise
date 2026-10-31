"""FastAPI entrypoint assembling middleware, routers, static workbench, and lifespan hooks."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from findwise import __version__
from findwise.api.routes_auth import router as auth_router
from findwise.api.routes_catalog import router as catalog_router
from findwise.api.routes_ops import router as ops_router
from findwise.api.routes_qa import router as qa_router
from findwise.api.service import RAGApplicationService
from findwise.config import PROJECT_ROOT, Settings, get_settings
from findwise.logging_config import configure_logging
from findwise.security.middleware import SecurityHeadersMiddleware

WEB_DIR = PROJECT_ROOT / "web"


def create_app(
    settings: Settings | None = None,
    service: RAGApplicationService | None = None,
    skip_warmup: bool = False,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not hasattr(app.state, "service") or app.state.service is None:
            app.state.service = service or RAGApplicationService(cfg)
        if not skip_warmup:
            app.state.service.warm_up()
        yield

    app = FastAPI(
        title="Findwise: Agentic Hybrid RAG Platform",
        description=(
            "Production-grade Agentic RAG engine combining 6 IR algorithms, 3 score-fusion methods, "
            "MMR diversification, LTR reranking, CRAG self-correction, Self-RAG verification, "
            "semantic caching, and multi-tier public rate limiting."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    if service is not None:
        app.state.service = service

    app.add_middleware(SecurityHeadersMiddleware, max_body_bytes=cfg.max_request_body_bytes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        svc = getattr(request.app.state, "service", None)
        if svc is not None:
            svc.telemetry.record_error(request.url.path, exc.status_code, str(exc.detail))
        return JSONResponse(
            {"error": exc.detail, "request_id": getattr(request.state, "request_id", None)},
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        svc = getattr(request.app.state, "service", None)
        if svc is not None:
            svc.telemetry.record_error(request.url.path, 422, "validation error")
        return JSONResponse(
            {
                "error": "Invalid request payload. Check required fields and parameter bounds.",
                "details": exc.errors()[:4],
                "request_id": getattr(request.state, "request_id", None),
            },
            status_code=422,
        )

    app.include_router(auth_router)
    app.include_router(catalog_router)
    app.include_router(qa_router)
    app.include_router(ops_router)

    assets_dir = WEB_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/", include_in_schema=False)
    def index_page():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/login", include_in_schema=False)
    def login_page():
        return FileResponse(WEB_DIR / "login.html")

    @app.get("/monitor", include_in_schema=False)
    def monitor_page():
        return FileResponse(WEB_DIR / "monitor.html")

    return app


app = create_app()
