import json
import unittest

from orca_triage.client import LLMClient
from orca_triage.provider import LLMError, LLMResponse
from orca_triage.triage import TriageAssistant


class FixedProvider:
    def __init__(self, name, responses):
        self.name = name
        self.responses = iter(responses)

    def complete(self, prompt, case_note):
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return LLMResponse(value, 24, 12, self.name)


def response(tier="Medium", **changes):
    value = {
        "urgency_tier": tier,
        "recommended_next_steps": ["Contact the caseworker"],
        "flags": [],
        "confidence": 0.8,
    }
    value.update(changes)
    return json.dumps(value)


class TriageTests(unittest.TestCase):
    def client_with(self, primary_responses, fallback_responses=None):
        return LLMClient(
            FixedProvider("orca-primary", primary_responses),
            FixedProvider("orca-fallback", fallback_responses or [response()]),
            primary_max_attempts=1,
            backoff_seconds=0,
        )

    def test_critical_tier_always_requires_review(self):
        client = self.client_with(
            [response("Critical", requires_human_review=False)]
        )
        result = TriageAssistant(client).triage("case-1", "A note")
        self.assertTrue(result.requires_human_review)

    def test_invalid_json_is_retried_before_failing_safe(self):
        client = self.client_with(["not json", response("Low")])
        assistant = TriageAssistant(client)
        result = assistant.triage("case-2", "A note")
        self.assertEqual(result.urgency_tier, "Low")
        self.assertTrue(assistant.audit_records[-1].retry_happened)
        self.assertEqual(len(assistant.audit_records[-1].raw_model_outputs), 2)

    def test_invalid_schema_type_is_retried(self):
        client = self.client_with(
            [response(urgency_tier=["Critical"]), response("Medium")]
        )
        result = TriageAssistant(client).triage("case-schema", "A note")
        self.assertEqual(result.urgency_tier, "Medium")

    def test_disallowed_language_is_rejected_and_fails_safe(self):
        client = self.client_with(
            [
                response(recommended_next_steps=["Prescribe medication dosage"]),
                response(recommended_next_steps=["Diagnose the client"]),
            ]
        )
        assistant = TriageAssistant(client)
        result = assistant.triage("case-3", "A note")
        self.assertTrue(assistant.audit_records[-1].guardrail_intervened)
        self.assertTrue(assistant.audit_records[-1].fail_safe)
        self.assertTrue(result.requires_human_review)
        self.assertFalse(
            any(assistant._contains_disallowed(step) for step in result.recommended_next_steps)
        )

    def test_fallback_result_requires_human_review(self):
        client = self.client_with(
            [LLMError("temporary")],
            [response("Low")],
        )
        assistant = TriageAssistant(client)
        result = assistant.triage("case-4", "A note")
        self.assertTrue(result.requires_human_review)
        self.assertIn("needs_review", result.flags)
        self.assertTrue(assistant.audit_records[-1].fallback_used)
        self.assertEqual(client.fallback_successes(), 1)
        self.assertEqual(client.usage()["input_tokens"], 24)


if __name__ == "__main__":
    unittest.main()
