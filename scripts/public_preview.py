"""Password-protected single-origin entrypoint for temporary public previews."""

from __future__ import annotations

import hmac
import os
from base64 import b64decode
from pathlib import Path

from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.main import app


class PreviewBasicAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Railway health checks cannot attach credentials. This endpoint only
        # exposes readiness/model availability and contains no user data.
        if request.url.path == "/api/system/health":
            return await call_next(request)
        expected_user = os.getenv("MATERIALINSPECT_PREVIEW_USER", "preview")
        expected_password = os.getenv("MATERIALINSPECT_PREVIEW_PASSWORD", "")
        authorization = request.headers.get("authorization", "")
        supplied_user = ""
        supplied_password = ""
        if authorization.startswith("Basic "):
            try:
                supplied_user, supplied_password = b64decode(authorization[6:]).decode("utf-8").split(":", 1)
            except (ValueError, UnicodeDecodeError):
                pass
        authorized = bool(expected_password) and hmac.compare_digest(supplied_user, expected_user) and hmac.compare_digest(
            supplied_password, expected_password
        )
        if not authorized:
            return JSONResponse(
                status_code=401,
                content={"success": False, "message": "请输入预览访问账号和密码。", "data": {}},
                headers={"WWW-Authenticate": 'Basic realm="MaterialInspect Preview"'},
            )
        return await call_next(request)


app.add_middleware(PreviewBasicAuthMiddleware)
frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
