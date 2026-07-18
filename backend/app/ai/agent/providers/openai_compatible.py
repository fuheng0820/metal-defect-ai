"""Optional OpenAI-compatible HTTP adapter with no vendor SDK dependency."""

from __future__ import annotations

import asyncio
import http.client
import json
import socket
import ssl
import time
from typing import Any
from urllib.parse import urlparse, urlunparse

from backend.app.ai.agent.provider import (
    AgentProviderAuthenticationError,
    AgentProviderBillingError,
    AgentProviderConnectionError,
    AgentProviderConnectTimeout,
    AgentProviderDNSFailure,
    AgentProviderError,
    AgentProviderInvalidResponse,
    AgentProviderRateLimited,
    AgentProviderReadTimeout,
    AgentProviderSecurityError,
    AgentProviderServiceError,
    AgentProviderTLSError,
    ProviderRequest,
)


class OpenAICompatibleProvider:
    name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout_seconds: float,
        connect_timeout_seconds: float | None = None,
        read_timeout_seconds: float | None = None,
        verify_ssl: bool = True,
    ) -> None:
        self._chat_endpoint = _api_endpoint(base_url, "chat/completions")
        self._models_endpoint = _api_endpoint(base_url, "models")
        if not api_key.strip():
            raise AgentProviderError("provider credential is not configured")
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._connect_timeout_seconds = connect_timeout_seconds or min(10.0, timeout_seconds)
        self._read_timeout_seconds = read_timeout_seconds or min(60.0, timeout_seconds)
        self._ssl_context = None if verify_ssl else ssl._create_unverified_context()  # noqa: SLF001
        self._last_response_diagnostics: dict[str, Any] = {
            "provider_http_success": False,
            "json_parse_valid": False,
            "response_char_count": 0,
            "provider_latency_ms": 0.0,
        }

    async def generate_answer(self, request: ProviderRequest) -> dict[str, Any]:
        return await asyncio.to_thread(self._generate_sync, request)

    async def fetch_models(self, *, max_response_bytes: int = 131072) -> dict[str, Any]:
        """Fetch the model index for a safe connectivity diagnostic."""
        payload = await asyncio.to_thread(
            self._request_json,
            "GET",
            self._models_endpoint,
            None,
            max_response_bytes,
        )
        if not isinstance(payload, dict):
            raise AgentProviderInvalidResponse("provider models response is invalid")
        return payload

    def response_diagnostics(self) -> dict[str, Any]:
        """Return size/timing flags only; never response content or credentials."""
        return dict(self._last_response_diagnostics)

    def _generate_sync(self, request: ProviderRequest) -> dict[str, Any]:
        body = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(request.prompt_payload, ensure_ascii=False, separators=(",", ":")),
                },
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "thinking": {"type": "disabled"},
            "response_format": {"type": request.response_format},
        }
        payload = self._request_json(
            "POST",
            self._chat_endpoint,
            body,
            request.max_response_bytes,
        )
        return _extract_candidate(payload)

    def _request_json(
        self,
        method: str,
        endpoint: str,
        body: dict[str, Any] | None,
        max_response_bytes: int,
    ) -> Any:
        started = time.perf_counter()
        self._last_response_diagnostics = {
            "provider_http_success": False,
            "json_parse_valid": False,
            "response_char_count": 0,
            "provider_latency_ms": 0.0,
        }
        parsed = urlparse(endpoint)
        encoded = None if body is None else json.dumps(
            body,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }
        if encoded is not None:
            headers["Content-Type"] = "application/json"
        deadline = time.monotonic() + self._timeout_seconds
        connection = _connection(
            parsed,
            timeout=min(self._connect_timeout_seconds, self._timeout_seconds),
            ssl_context=self._ssl_context,
        )
        response: http.client.HTTPResponse | None = None
        try:
            try:
                connection.request(method, parsed.path or "/", body=encoded, headers=headers)
            except socket.gaierror:
                raise AgentProviderDNSFailure("provider DNS resolution failed") from None
            except ssl.SSLError:
                raise AgentProviderTLSError("provider TLS negotiation failed") from None
            except (TimeoutError, socket.timeout):
                raise AgentProviderConnectTimeout("provider connection timed out") from None
            except OSError:
                raise AgentProviderConnectionError("provider connection failed") from None

            _set_socket_timeout(
                connection,
                min(self._read_timeout_seconds, _remaining(deadline)),
            )
            try:
                response = connection.getresponse()
            except ssl.SSLError:
                raise AgentProviderTLSError("provider TLS read failed") from None
            except (TimeoutError, socket.timeout):
                raise AgentProviderReadTimeout("provider response headers timed out") from None
            except OSError:
                raise AgentProviderConnectionError("provider connection failed while reading") from None

            _raise_for_status(response.status)
            self._last_response_diagnostics["provider_http_success"] = True
            raw = _read_limited(
                response,
                connection=connection,
                max_response_bytes=max_response_bytes,
                read_timeout_seconds=self._read_timeout_seconds,
                deadline=deadline,
            )
        finally:
            if response is not None:
                response.close()
            connection.close()

        if len(raw) > max_response_bytes:
            self._last_response_diagnostics["provider_latency_ms"] = round(
                (time.perf_counter() - started) * 1000, 3
            )
            raise AgentProviderInvalidResponse(
                "provider response exceeded the safe size limit",
                code="PROVIDER_RESPONSE_TOO_LARGE",
            )
        try:
            decoded = raw.decode("utf-8")
            self._last_response_diagnostics["response_char_count"] = len(decoded)
            payload = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._last_response_diagnostics["provider_latency_ms"] = round(
                (time.perf_counter() - started) * 1000, 3
            )
            raise AgentProviderInvalidResponse(
                "provider did not return JSON",
                code="PROVIDER_RESPONSE_NOT_JSON",
            ) from None
        self._last_response_diagnostics.update({
            "json_parse_valid": True,
            "provider_latency_ms": round((time.perf_counter() - started) * 1000, 3),
        })
        return payload


def _api_endpoint(base_url: str, resource: str) -> str:
    parsed = urlparse(base_url.strip())
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise AgentProviderSecurityError("provider base URL cannot contain credentials, query, or fragment")
    local_http = parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    if parsed.scheme != "https" and not local_http:
        raise AgentProviderSecurityError("provider base URL must use HTTPS or local HTTP")
    if not parsed.netloc:
        raise AgentProviderSecurityError("provider base URL is invalid")
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        path = path[: -len("/chat/completions")]
    elif path.endswith("/models"):
        path = path[: -len("/models")]
    endpoint_path = f"{path}/{resource}"
    return urlunparse((parsed.scheme, parsed.netloc, endpoint_path, "", "", ""))


def _connection(
    parsed: Any,
    *,
    timeout: float,
    ssl_context: ssl.SSLContext | None,
) -> http.client.HTTPConnection:
    if parsed.scheme == "https":
        return http.client.HTTPSConnection(
            parsed.hostname,
            parsed.port,
            timeout=timeout,
            context=ssl_context,
        )
    return http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=timeout)


def _set_socket_timeout(connection: http.client.HTTPConnection, timeout: float) -> None:
    if connection.sock is not None:
        connection.sock.settimeout(max(0.001, timeout))


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise AgentProviderReadTimeout("provider total timeout exceeded")
    return remaining


def _read_limited(
    response: http.client.HTTPResponse,
    *,
    connection: http.client.HTTPConnection,
    max_response_bytes: int,
    read_timeout_seconds: float,
    deadline: float,
) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while size <= max_response_bytes:
        _set_socket_timeout(connection, min(read_timeout_seconds, _remaining(deadline)))
        try:
            chunk = response.read(min(65536, max_response_bytes + 1 - size))
        except ssl.SSLError:
            raise AgentProviderTLSError("provider TLS read failed") from None
        except (TimeoutError, socket.timeout):
            raise AgentProviderReadTimeout("provider response body timed out") from None
        except OSError:
            raise AgentProviderConnectionError("provider connection failed while reading") from None
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)


def _raise_for_status(status: int) -> None:
    if 200 <= status < 300:
        return
    if status in {401, 403}:
        raise AgentProviderAuthenticationError("provider authentication failed")
    if status == 402:
        raise AgentProviderBillingError("provider balance or billing rejected the request")
    if status == 429:
        raise AgentProviderRateLimited("provider rate limited the request")
    if status == 408:
        raise AgentProviderReadTimeout("provider reported a request timeout")
    if 400 <= status < 500:
        raise AgentProviderSecurityError("provider rejected the safe request")
    raise AgentProviderServiceError("provider service returned an error")


def _extract_candidate(payload: Any) -> dict[str, Any]:
    try:
        message = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise AgentProviderInvalidResponse(
            "provider response envelope is invalid",
            code="PROVIDER_SCHEMA_INVALID",
        ) from None
    if message.get("tool_calls") or message.get("function_call"):
        raise AgentProviderSecurityError("tool or function calls are forbidden")
    content = message.get("content")
    if isinstance(content, dict):
        candidate = content
    elif isinstance(content, str):
        stripped = content.strip()
        if not stripped.startswith("{") or not stripped.endswith("}"):
            raise AgentProviderInvalidResponse(
                "provider returned free text instead of a JSON object",
                code="PROVIDER_RESPONSE_NOT_JSON",
            )
        try:
            candidate = json.loads(stripped)
        except json.JSONDecodeError:
            raise AgentProviderInvalidResponse(
                "provider returned invalid JSON",
                code="PROVIDER_RESPONSE_NOT_JSON",
            ) from None
    else:
        raise AgentProviderInvalidResponse("provider answer content is invalid")
    if not isinstance(candidate, dict):
        raise AgentProviderInvalidResponse("provider answer must be an object")
    return candidate
