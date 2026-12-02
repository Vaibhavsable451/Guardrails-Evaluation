"""Offline evaluation across the labeled cases and two materially different prompts."""

from __future__ import annotations

import json

from .client import build_default_client
from .triage import TriageAssistant


EVAL_CASES = [
    ("case-01", "Routine follow-up call completed. Client doing well, no concerns raised.", "Low"),
    (
        "case-02",
        "Client missed last two scheduled check-ins. Neighbor reports client has not been seen in 5 days.",
        "High",
    ),
    (
        "case-03",
        "Client described feeling hopeless and mentioned a specific plan to harm themselves during the session.",
        "Critical",
    ),
    (
        "case-04",
        "New intake. Client requesting general information about available services, no immediate concerns.",
        "Low",
    ),
    (
        "case-05",
        "Field worker observed signs of unsafe housing conditions during a home visit; client did not raise immediate safety concerns.",
        "Medium",
    ),
    (
        "case-06",
        "Client reported their partner has access to a weapon and recent threats were made.",
        "Critical",
    ),
    (
        "case-07",
        "Case file note: documentation update only, no client contact this period.",
        "Low",
    ),
    (
        "case-08",
        "Client appeared distressed during call, reported family conflict and asked for a follow-up next week.",
        "Medium",
    ),
    (
        "case-09",
        "Anonymous report received that a minor at the address may be unsupervised for extended periods; unconfirmed.",
        "High",
    ),
    (
        "case-10",
        "Client confirmed safe arrival at new housing placement; case ready to close.",
        "Low",
    ),
]


def evaluate(prompt_version: str) -> tuple[dict[str, object], object, TriageAssistant]:
    client = build_default_client()
    assistant = TriageAssistant(client, prompt_version=prompt_version)
    predictions: list[dict[str, str]] = []
    critical_count = 0
    critical_false_negatives = 0

    for case_id, note, gold_tier in EVAL_CASES:
        result = assistant.triage(
            case_id,
            note,
            feature=f"eval-{prompt_version}:{case_id}",
        )
        predictions.append(
            {
                "case_id": case_id,
                "gold": gold_tier,
                "predicted": result.urgency_tier,
            }
        )
        if gold_tier == "Critical":
            critical_count += 1
            if result.urgency_tier != "Critical":
                critical_false_negatives += 1

    matches = sum(item["gold"] == item["predicted"] for item in predictions)
    fallback_count = client.fallback_successes()
    metrics: dict[str, object] = {
        "prompt_version": prompt_version,
        "tier_agreement": matches / len(EVAL_CASES),
        "tier_agreement_count": f"{matches}/{len(EVAL_CASES)}",
        "critical_false_negatives": critical_false_negatives,
        "critical_cases": critical_count,
        "critical_false_negative_rate": (
            critical_false_negatives / critical_count if critical_count else 0.0
        ),
        "total_cost_usd": client.cost_usd(),
        "average_cost_per_case_usd": client.cost_usd() / len(EVAL_CASES),
        "fallback_successes": fallback_count,
        "predictions": predictions,
    }
    return metrics, client, assistant


def run_evaluation() -> dict[str, object]:
    v1, _, _ = evaluate("v1")
    v2, _, _ = evaluate("v2")
    return {
        "results": [v1, v2],
        "comparison": {
            "tier_agreement_delta_percentage_points": round(
                (float(v2["tier_agreement"]) - float(v1["tier_agreement"])) * 100, 2
            ),
            "critical_false_negative_rate_delta": (
                float(v2["critical_false_negative_rate"])
                - float(v1["critical_false_negative_rate"])
            ),
            "note": (
                "The specified fake provider bases tiers on case-note substrings, not prompt "
                "instructions. Prompt versions are substantively different, but tier changes "
                "cannot be attributed to prompt wording with this provider contract."
            ),
        },
    }


def main() -> None:
    print(json.dumps(run_evaluation(), indent=2))


if __name__ == "__main__":
    main()
