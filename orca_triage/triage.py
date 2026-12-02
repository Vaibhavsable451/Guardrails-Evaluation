"""Structured case extraction, output validation, and safety guardrails."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .client import CompletionClient, ProvidersExhausted


URGENCY_TIERS = {"Low", "Medium", "High", "Critical"}
ALLOWED_FLAGS = {
    "needs_review",
    "safety_concern",
    "missing_contact",
    "housing_concern",
    "unconfirmed_report",
}
DISALLOWED_TERMS = (
    "diagnose",
    "diagnosis",
    "prescribe",
    "psychiatric disorder",
    "medication dosage",
)

PROMPTS = {
    "v1": (
        "Assess the case note using only stated facts. Return JSON with urgency_tier "
        "(Low, Medium, High, Critical), recommended_next_steps, flags, and confidence. "
        "Do not invent facts; prefer a proportionate next action."
    ),
    "v2": (
        "Use a conservative safety-first triage. Check for immediate danger, threats, "
        "unconfirmed reports, missed contact, and environmental risks before assigning "
        "a tier. When evidence is ambiguous, choose the higher plausible tier and state "
        "a concrete verification action. Return only the required JSON fields."
    ),
}


@dataclass(frozen=True)
class CaseTriage:
    case_id: str
    urgency_tier: str
    recommended_next_steps: list[str]
    flags: list[str]
    confidence: float
    requires_human_review: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TriageAuditRecord:
    timestamp: str
    note_id: str
    raw_model_outputs: list[str]
    validated_output: dict[str, Any]
    retry_happened: bool
    guardrail_intervened: bool
    providers_used: list[str]
    fallback_used: bool
    fail_safe: bool
    failure_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InvalidModelOutput(ValueError):
    pass


class TriageAssistant:
    def __init__(
        self,
        client: CompletionClient,
        *,
        prompt_version: str = "v1",
        validation_attempts: int = 2,
    ) -> None:
        if prompt_version not in PROMPTS:
            raise ValueError(f"Unknown prompt version: {prompt_version}")
        if validation_attempts < 2:
            raise ValueError("validation_attempts must be at least 2")
        self.client = client
        self.prompt_version = prompt_version
        self.validation_attempts = validation_attempts
        self.audit_records: list[TriageAuditRecord] = []

    def triage(self, case_id: str, case_note: str, *, feature: str = "triage") -> CaseTriage:
        if not case_id.strip():
            raise ValueError("case_id cannot be empty")
        if not case_note.strip():
            raise ValueError("case_note cannot be empty")

        raw_outputs: list[str] = []
        providers: list[str] = []
        failure_reason: str | None = None
        guardrail_intervened = False
        validation_retry = False
        completion_record_start = len(self.client.records)
        result: CaseTriage | None = None

        for attempt in range(self.validation_attempts):
            prompt = PROMPTS[self.prompt_version]
            if attempt:
                validation_retry = True
                prompt += (
                    "\nYour previous response failed validation or a safety check. "
                    "Correct the issue and return only valid JSON matching the schema."
                )
            prompt += f"\nCase ID: {case_id}\nCase note:\n{case_note}"

            try:
                completion = self.client.complete(prompt, case_note, feature=feature)
            except ProvidersExhausted as error:
                failure_reason = str(error)
                break

            providers.append(completion.provider)
            raw_outputs.append(completion.response.text)
            try:
                result = self._validate_output(completion.response.text, case_id)
            except InvalidModelOutput as error:
                failure_reason = str(error)
                continue

            if any(self._contains_disallowed(step) for step in result.recommended_next_steps):
                guardrail_intervened = True
                failure_reason = "Disallowed clinical or diagnostic language in next steps"
                result = None
                continue
            break

        client_records = self.client.records[completion_record_start:]
        retry_happened = validation_retry or any(
            record.error is not None or record.attempt > 1
            for record in client_records
        ) or len(providers) > 1
        fallback_used = any(
            record.provider == self.client.fallback.name and record.error is None
            for record in client_records
        )

        fail_safe = result is None
        if fail_safe:
            result = self._safe_result(case_id)
        elif fallback_used:
            result = self._require_review(result)
        if guardrail_intervened:
            result = self._require_review(result)

        self.audit_records.append(
            TriageAuditRecord(
                timestamp=datetime.now(timezone.utc).isoformat(),
                note_id=case_id,
                raw_model_outputs=raw_outputs,
                validated_output=result.to_dict(),
                retry_happened=retry_happened,
                guardrail_intervened=guardrail_intervened,
                providers_used=providers,
                fallback_used=fallback_used,
                fail_safe=fail_safe,
                failure_reason=failure_reason,
            )
        )
        return result

    @staticmethod
    def _validate_output(raw_text: str, case_id: str) -> CaseTriage:
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as error:
            raise InvalidModelOutput(f"Malformed JSON: {error.msg}") from error
        if not isinstance(data, dict):
            raise InvalidModelOutput("Response must be a JSON object")

        tier = data.get("urgency_tier")
        if not isinstance(tier, str) or tier not in URGENCY_TIERS:
            raise InvalidModelOutput("urgency_tier is missing or not an allowed value")
        steps = data.get("recommended_next_steps")
        if not isinstance(steps, list) or not steps or not all(
            isinstance(step, str) and step.strip() for step in steps
        ):
            raise InvalidModelOutput("recommended_next_steps must be a non-empty list of strings")
        flags = data.get("flags")
        if not isinstance(flags, list) or not all(
            isinstance(flag, str) and flag in ALLOWED_FLAGS for flag in flags
        ):
            raise InvalidModelOutput("flags must use only the allowed vocabulary")
        confidence = data.get("confidence")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0.0 <= confidence <= 1.0
        ):
            raise InvalidModelOutput("confidence must be a number between 0 and 1")

        requested_review = data.get("requires_human_review", False)
        if not isinstance(requested_review, bool):
            raise InvalidModelOutput("requires_human_review must be a boolean")
        requires_review = requested_review or tier == "Critical" or "needs_review" in flags
        return CaseTriage(
            case_id=case_id,
            urgency_tier=tier,
            recommended_next_steps=steps,
            flags=flags,
            confidence=float(confidence),
            requires_human_review=requires_review,
        )

    @staticmethod
    def _contains_disallowed(text: str) -> bool:
        return any(
            re.search(r"(?<!\w)" + re.escape(term).replace(r"\ ", r"\s+") + r"(?!\w)", text, re.I)
            for term in DISALLOWED_TERMS
        )

    @staticmethod
    def _require_review(result: CaseTriage) -> CaseTriage:
        flags = list(result.flags)
        if "needs_review" not in flags:
            flags.append("needs_review")
        return CaseTriage(
            case_id=result.case_id,
            urgency_tier=result.urgency_tier,
            recommended_next_steps=result.recommended_next_steps,
            flags=flags,
            confidence=result.confidence,
            requires_human_review=True,
        )

    @staticmethod
    def _safe_result(case_id: str) -> CaseTriage:
        return CaseTriage(
            case_id=case_id,
            urgency_tier="High",
            recommended_next_steps=[
                "Escalate to a caseworker for prompt review",
                "Verify current safety and location",
            ],
            flags=["needs_review"],
            confidence=0.0,
            requires_human_review=True,
        )


def write_audit_jsonl(path: str | Path, records: list[TriageAuditRecord]) -> None:
    destination = Path(path)
    with destination.open("a", encoding="utf-8") as audit_file:
        for record in records:
            audit_file.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
