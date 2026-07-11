"""FastAPI entrypoint for the commercial MVP platform skeleton."""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.api import (
    dataset_api,
    evaluation_api,
    inference_api,
    model_api,
    record_api,
    report_api,
    system_api,
    upload_api,
)
from backend.app.database.sqlite import initialize_database
from backend.app.utils.paths import STORAGE_DIR, ensure_storage_dirs


LOGGER = logging.getLogger(__name__)


def _cors_origins() -> list[str]:
    """Keep the local MVP closed to arbitrary browser origins by default."""
    raw = os.getenv("MATERIALINSPECT_CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app() -> FastAPI:
    app = FastAPI(title="MaterialInspect AI MVP API", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"success": False, "message": "请求参数不合法。", "data": {"details": exc.errors()}},
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "请求未完成。"
        return JSONResponse(status_code=exc.status_code, content={"success": False, "message": detail, "data": {}})

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_: Request, exc: Exception) -> JSONResponse:
        LOGGER.exception("Unhandled API error")
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": "服务器处理请求时发生异常。", "data": {}},
        )

    @app.on_event("startup")
    def startup() -> None:
        ensure_storage_dirs()
        initialize_database()

    app.include_router(upload_api.router)
    app.include_router(inference_api.router)
    app.include_router(dataset_api.router)
    app.include_router(model_api.router)
    app.include_router(evaluation_api.router)
    app.include_router(record_api.router)
    app.include_router(report_api.router)
    app.include_router(system_api.router)

    # Models, datasets, and the SQLite database remain private on disk. Only
    # user-facing artifacts are mounted as static files.
    ensure_storage_dirs()
    app.mount("/storage/uploads", StaticFiles(directory=STORAGE_DIR / "uploads"), name="uploads")
    app.mount("/storage/outputs", StaticFiles(directory=STORAGE_DIR / "outputs"), name="outputs")
    app.mount("/storage/reports", StaticFiles(directory=STORAGE_DIR / "reports"), name="reports")

    return app


app = create_app()
