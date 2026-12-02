from importlib.util import find_spec
import unittest

if find_spec("langchain_core") is not None and find_spec("langgraph") is not None:
    from orca_triage.client import LLMClient
    from orca_triage.langgraph_pipeline import LangGraphTriagePipeline
    from orca_triage.provider import FakeLLMProvider
else:
    LangGraphTriagePipeline = None


@unittest.skipIf(LangGraphTriagePipeline is None, "Install the optional app dependencies")
class LangGraphPipelineTests(unittest.TestCase):
    def test_critical_triage_routes_to_human_review(self):
        client = LLMClient(
            FakeLLMProvider("orca-primary", seed=21),
            FakeLLMProvider("orca-fallback", seed=22),
            backoff_seconds=0,
        )
        pipeline = LangGraphTriagePipeline(client)
        state = pipeline.invoke("case-critical", "Client reports a weapon and threats.")
        self.assertEqual(state["triage"]["urgency_tier"], "Critical")
        self.assertEqual(state["workflow_status"], "requires_human_review")


if __name__ == "__main__":
    unittest.main()
