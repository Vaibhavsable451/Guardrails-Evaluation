"""LangGraph workflow for triage and human-review routing."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .client import LLMClient
from .langchain_adapter import LangChainClient
from .triage import TriageAssistant


class TriageGraphState(TypedDict, total=False):
    case_id: str
    case_note: str
    feature: str
    triage: dict[str, Any]
    audit: dict[str, Any]
    workflow_status: str


class LangGraphTriagePipeline:
    def __init__(self, client: LLMClient, *, prompt_version: str = "v1") -> None:
        self.client = client
        self.assistant = TriageAssistant(
            LangChainClient(client),
            prompt_version=prompt_version,
        )
        workflow = StateGraph(TriageGraphState)
        workflow.add_node("triage", self._triage)
        workflow.add_node("human_review", self._mark_human_review)
        workflow.add_node("ready", self._mark_ready)
        workflow.add_edge(START, "triage")
        workflow.add_conditional_edges(
            "triage",
            self._review_required,
            {
                "human_review": "human_review",
                "ready": "ready",
            },
        )
        workflow.add_edge("human_review", END)
        workflow.add_edge("ready", END)
        self.graph = workflow.compile()

    def invoke(
        self,
        case_id: str,
        case_note: str,
        *,
        feature: str = "triage",
    ) -> TriageGraphState:
        return self.graph.invoke(
            {"case_id": case_id, "case_note": case_note, "feature": feature}
        )

    def _triage(self, state: TriageGraphState) -> dict[str, Any]:
        result = self.assistant.triage(
            state["case_id"],
            state["case_note"],
            feature=state.get("feature", "triage"),
        )
        return {
            "triage": result.to_dict(),
            "audit": self.assistant.audit_records[-1].to_dict(),
        }

    @staticmethod
    def _review_required(state: TriageGraphState) -> str:
        if state["triage"]["requires_human_review"]:
            return "human_review"
        return "ready"

    @staticmethod
    def _mark_human_review(state: TriageGraphState) -> dict[str, str]:
        return {"workflow_status": "requires_human_review"}

    @staticmethod
    def _mark_ready(state: TriageGraphState) -> dict[str, str]:
        return {"workflow_status": "ready_for_caseworker"}
