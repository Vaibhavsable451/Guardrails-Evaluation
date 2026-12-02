"""Command-line entry point for one-off case triage."""

from __future__ import annotations

import argparse
import json

from .client import build_default_client
from .triage import TriageAssistant, write_audit_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline ORCA case triage.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    triage_parser = subparsers.add_parser("triage", help="Triage one case note")
    triage_parser.add_argument("--case-id", required=True)
    triage_parser.add_argument("--note", required=True)
    triage_parser.add_argument("--prompt-version", choices=("v1", "v2"), default="v1")
    triage_parser.add_argument("--audit-path", default="orca-audit.jsonl")
    args = parser.parse_args()

    client = build_default_client()
    assistant = TriageAssistant(client, prompt_version=args.prompt_version)
    result = assistant.triage(args.case_id, args.note)
    write_audit_jsonl(args.audit_path, assistant.audit_records)
    print(
        json.dumps(
            {
                "triage": result.to_dict(),
                "audit_path": args.audit_path,
                "token_usage": client.usage(),
                "cost_usd": client.cost_usd(),
            },
            indent=2,
        )
    )
