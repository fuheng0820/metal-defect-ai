"""Vendor-neutral provider protocol for structured answer candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class AgentProviderError(RuntimeError):
    pass


class AgentProviderTimeout(AgentProviderError):
    pass


class AgentProviderConnectTimeout(AgentProviderTimeout):
    pass


class AgentProviderReadTimeout(AgentProviderTimeout):
    pass


class AgentProviderRateLimited(AgentProviderError):
    pass


class AgentProviderAuthenticationError(AgentProviderError):
    pass


class AgentProviderServiceError(AgentProviderError):
    pass


class AgentProviderBillingError(AgentProviderServiceError):
    pass


class AgentProviderConnectionError(AgentProviderServiceError):
    pass


class AgentProviderDNSFailure(AgentProviderConnectionError):
    pass


class AgentProviderTLSError(AgentProviderConnectionError):
    pass


class AgentProviderSecurityError(AgentProviderError):
    pass


class AgentProviderInvalidResponse(AgentProviderError):
    def __init__(self, message: str, *, code: str = "PROVIDER_SCHEMA_INVALID") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ProviderRequest:
    query: str
    system_prompt: str
    prompt_payload: dict[str, Any]
    model: str
    max_output_tokens: int
    temperature: float
    response_format: str = "json_object"
    max_response_bytes: int = 131072


class AgentProvider(Protocol):
    name: str

    async def generate_answer(self, request: ProviderRequest) -> dict[str, Any]:
        """Return a parsed candidate object; never free text to the API layer."""
        ...
