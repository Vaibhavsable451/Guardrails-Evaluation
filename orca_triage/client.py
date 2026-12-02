"""Provider routing, retries, and token/cost accounting."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

from .provider import FakeLLMProvider, LLMError, LLMResponse


PROVIDER_RATES = {
    "orca-primary": {"input": 3.00, "output": 15.00},
    "orca-fallback": {"input": 0.50, "output": 1.50},
}


@dataclass(frozen=True)
class CallRecord:
    feature: str
    provider: str
    attempt: int
    input_tokens: int
    output_tokens: int
    error: str | None = None


@dataclass(frozen=True)
class ClientCompletion:
    response: LLMResponse
    provider: str


class CompletionClient(Protocol):
    records: list[CallRecord]
    fallback: FakeLLMProvider

    def complete(self, prompt: str, case_note: str, *, feature: str) -> ClientCompletion: ...


class ProvidersExhausted(RuntimeError):
    """Raised when neither configured provider can complete a request."""


class LLMClient:
    def __init__(
        self,
        primary: FakeLLMProvider,
        fallback: FakeLLMProvider,
        *,
        primary_max_attempts: int = 2,
        fallback_max_attempts: int = 1,
        backoff_seconds: float = 0.05,
    ) -> None:
        if primary_max_attempts < 1 or fallback_max_attempts < 1:
            raise ValueError("provider attempt limits must be at least one")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds cannot be negative")
        self.primary = primary
        self.fallback = fallback
        self.primary_max_attempts = primary_max_attempts
        self.fallback_max_attempts = fallback_max_attempts
        self.backoff_seconds = backoff_seconds
        self.records: list[CallRecord] = []

    def complete(self, prompt: str, case_note: str, *, feature: str) -> ClientCompletion:
        last_error: LLMError | None = None
        for attempt in range(1, self.primary_max_attempts + 1):
            try:
                response = self.primary.complete(prompt, case_note)
            except LLMError as error:
                last_error = error
                self.records.append(CallRecord(feature, self.primary.name, attempt, 0, 0, str(error)))
                if attempt < self.primary_max_attempts:
                    time.sleep(self.backoff_seconds * (2 ** (attempt - 1)))
                continue
            self._record_success(feature, self.primary.name, attempt, response)
            return ClientCompletion(response=response, provider=self.primary.name)

        for attempt in range(1, self.fallback_max_attempts + 1):
            try:
                response = self.fallback.complete(prompt, case_note)
            except LLMError as error:
                last_error = error
                self.records.append(CallRecord(feature, self.fallback.name, attempt, 0, 0, str(error)))
                continue
            self._record_success(feature, self.fallback.name, attempt, response)
            return ClientCompletion(response=response, provider=self.fallback.name)

        detail = str(last_error) if last_error else "no provider response"
        raise ProvidersExhausted(f"Primary and fallback providers exhausted: {detail}")

    def _record_success(
        self, feature: str, provider: str, attempt: int, response: LLMResponse
    ) -> None:
        self.records.append(
            CallRecord(
                feature,
                provider,
                attempt,
                response.input_tokens,
                response.output_tokens,
            )
        )

    def usage(self, feature: str | None = None) -> dict[str, int]:
        records = [
            record
            for record in self.records
            if feature is None or record.feature == feature
        ]
        return {
            "input_tokens": sum(record.input_tokens for record in records),
            "output_tokens": sum(record.output_tokens for record in records),
        }

    def cost_usd(self, feature: str | None = None) -> float:
        total = 0.0
        for record in self.records:
            if feature is not None and record.feature != feature:
                continue
            rates = PROVIDER_RATES.get(record.provider)
            if rates is None:
                raise ValueError(f"No cost rates configured for provider {record.provider!r}")
            total += (
                record.input_tokens * rates["input"]
                + record.output_tokens * rates["output"]
            ) / 1_000_000
        return total

    def fallback_successes(self, feature: str | None = None) -> int:
        return sum(
            record.provider == self.fallback.name
            and record.error is None
            and (feature is None or record.feature == feature)
            for record in self.records
        )


def build_default_client(*, backoff_seconds: float = 0.05) -> LLMClient:
    """Build the assignment's providers using the specified rates and settings."""
    primary = FakeLLMProvider(
        "orca-primary", failure_rate=0.15, malformed_rate=0.05, seed=28
    )
    fallback = FakeLLMProvider(
        "orca-fallback", failure_rate=0.02, malformed_rate=0.25, seed=4
    )
    return LLMClient(primary, fallback, backoff_seconds=backoff_seconds)
