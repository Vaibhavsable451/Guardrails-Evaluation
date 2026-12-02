"""Streamlit interface for the LangChain/LangGraph triage pipeline."""

import os

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import streamlit as st

from orca_triage.client import build_default_client
from orca_triage.langgraph_pipeline import LangGraphTriagePipeline


st.set_page_config(page_title="ORCA Case Triage", page_icon="🛟")
st.title("ORCA Case Triage")
st.caption("Offline demo using the deterministic fake LLM providers.")

with st.form("triage-form"):
    case_id = st.text_input("Case ID")
    case_note = st.text_area("Case intake note", height=180)
    prompt_version = st.selectbox("Triage prompt", ["v1", "v2"])
    submitted = st.form_submit_button("Run triage")

if submitted:
    if not case_id.strip() or not case_note.strip():
        st.error("Enter both a case ID and a case note.")
    else:
        client = build_default_client()
        pipeline = LangGraphTriagePipeline(client, prompt_version=prompt_version)
        st.session_state["triage_run"] = {
            "state": pipeline.invoke(case_id.strip(), case_note.strip()),
            "usage": client.usage(),
            "cost_usd": client.cost_usd(),
        }

run = st.session_state.get("triage_run")
if run:
    state = run["state"]
    result = state["triage"]
    st.subheader("Recommendation")
    st.metric("Urgency", result["urgency_tier"])
    st.write("**Next steps**")
    for step in result["recommended_next_steps"]:
        st.write(f"- {step}")
    st.write("**Flags:**", ", ".join(result["flags"]) or "None")
    st.write("**Confidence:**", result["confidence"])
    st.write("**Human review required:**", result["requires_human_review"])
    st.info(f"Workflow status: {state['workflow_status']}")

    usage = run["usage"]
    st.caption(
        f"Token usage: {usage['input_tokens']} input / {usage['output_tokens']} output"
        f" · Estimated cost: ${run['cost_usd']:.8f}"
    )
    with st.expander("Audit record"):
        st.json(state["audit"])
