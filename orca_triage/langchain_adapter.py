"""LangChain chat-model adapter for the deterministic provider client."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ConfigDict

from .client import ClientCompletion, LLMClient
from .provider import LLMResponse


class OrcaChatModel(BaseChatModel):
    """Expose the existing retrying provider client through LangChain's chat API."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    client: LLMClient

    @property
    def _llm_type(self) -> str:
        return "orca-fake-provider"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager
        human_messages = [message for message in messages if isinstance(message, HumanMessage)]
        if not human_messages:
            raise ValueError("A human case note message is required")
        case_note = self._message_text(human_messages[-1])
        prompt = "\n\n".join(
            f"{message.type.upper()}: {self._message_text(message)}"
            for message in messages
        )
        feature = kwargs.get("feature", "triage")
        if not isinstance(feature, str) or not feature:
            raise ValueError("feature must be a non-empty string")

        completion = self.client.complete(prompt, case_note, feature=feature)
        metadata = {
            "provider": completion.provider,
            "input_tokens": completion.response.input_tokens,
            "output_tokens": completion.response.output_tokens,
        }
        message = AIMessage(
            content=completion.response.text,
            response_metadata=metadata,
        )
        generation = ChatGeneration(message=message)
        return ChatResult(
            generations=[generation],
            llm_output={"provider": completion.provider},
        )

    @staticmethod
    def _message_text(message: BaseMessage) -> str:
        if isinstance(message.content, str):
            return message.content
        return "\n".join(
            str(block.get("text", "")) if isinstance(block, dict) else str(block)
            for block in message.content
        )


class LangChainClient:
    """Keep the triage client's completion interface while using LangChain."""

    def __init__(self, client: LLMClient) -> None:
        self.base_client = client
        self.fallback = client.fallback
        self.records = client.records
        self._chat_model = OrcaChatModel(client=client)
        self._prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "{prompt}"),
                ("human", "{case_note}"),
            ]
        )

    def complete(self, prompt: str, case_note: str, *, feature: str) -> ClientCompletion:
        chain = self._prompt | self._chat_model.bind(feature=feature)
        message = chain.invoke(
            {"prompt": self._instructions_only(prompt, case_note), "case_note": case_note}
        )
        metadata = message.response_metadata
        provider = metadata.get("provider")
        input_tokens = metadata.get("input_tokens")
        output_tokens = metadata.get("output_tokens")
        if (
            not isinstance(provider, str)
            or not isinstance(input_tokens, int)
            or not isinstance(output_tokens, int)
            or not isinstance(message.content, str)
        ):
            raise RuntimeError("LangChain response omitted provider or token metadata")
        return ClientCompletion(
            response=LLMResponse(
                text=message.content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                provider=provider,
            ),
            provider=provider,
        )

    @staticmethod
    def _instructions_only(prompt: str, case_note: str) -> str:
        note_suffix = f"\nCase note:\n{case_note}"
        if prompt.endswith(note_suffix):
            before_note = prompt[: -len(note_suffix)]
            case_marker = before_note.rfind("\nCase ID: ")
            if case_marker >= 0:
                return before_note[:case_marker]
        return prompt

    def usage(self, feature: str | None = None) -> dict[str, int]:
        return self.base_client.usage(feature)

    def cost_usd(self, feature: str | None = None) -> float:
        return self.base_client.cost_usd(feature)

    def fallback_successes(self, feature: str | None = None) -> int:
        return self.base_client.fallback_successes(feature)
