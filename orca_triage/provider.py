"""Deterministic fake LLM provider specified by the assignment."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass


class LLMError(RuntimeError):
    """A transient provider failure."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    provider: str


class FakeLLMProvider:
    def __init__(
        self,
        name: str,
        failure_rate: float = 0.0,
        malformed_rate: float = 0.0,
        seed: int = 42,
    ) -> None:
        if not 0.0 <= failure_rate <= 1.0:
            raise ValueError("failure_rate must be between 0 and 1")
        if not 0.0 <= malformed_rate <= 1.0:
            raise ValueError("malformed_rate must be between 0 and 1")
        self.name = name
        self.failure_rate = failure_rate
        self.malformed_rate = malformed_rate
        self._random = random.Random(seed)

    def complete(self, prompt: str, case_note: str) -> LLMResponse:
        time.sleep(0.02)
        if self._random.random() < self.failure_rate:
            raise LLMError(f"{self.name}: simulated transient failure")

        if self._random.random() < self.malformed_rate:
            text = "Sure, here's the assessment: tier high, steps: contact caseworker"
        else:
            note = case_note.lower()
            if any(term in note for term in ("weapon", "immediate danger", "plan to harm")):
                tier = "Critical"
            elif any(term in note for term in ("unsafe", "missing", "unsupervised")):
                tier = "High"
            elif any(term in note for term in ("follow-up", "check-in", "documentation update")):
                tier = "Low"
            else:
                tier = "Medium"

            body = {
                "urgency_tier": tier,
                "recommended_next_steps": [
                    "Schedule caseworker contact within 24 hours",
                    "Verify current safety and location",
                ],
                "flags": ["needs_review"] if tier in ("High", "Critical") else [],
                "confidence": 0.7,
            }
            text = json.dumps(body)

        return LLMResponse(
            text=text,
            input_tokens=max(20, len(prompt.split())),
            output_tokens=max(10, len(text.split())),
            provider=self.name,
        )
