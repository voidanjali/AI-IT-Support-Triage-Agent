from __future__ import annotations

import contextlib
import io
import os
import streamlit as st

from agent import ReActAgent

st.set_page_config(page_title="AI IT Support Triage Agent", page_icon="💻", layout="wide")


@st.cache_resource
def get_agent() -> ReActAgent:
    return ReActAgent()


agent = get_agent()
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("💻 AI IT Support Triage Agent")
st.caption("Resume-ready agentic AI project with ReAct loop, tools, memory, guardrails, and Streamlit UI")

with st.sidebar:
    st.header("Configuration")
    st.write(f"Provider: `{os.getenv('LLM_PROVIDER', 'openai')}`")
    st.write(f"OpenAI model: `{os.getenv('OPENAI_MODEL', 'gpt-4.1-mini')}`")
    st.write(f"Anthropic model: `{os.getenv('ANTHROPIC_MODEL', 'claude-3-5-haiku-20241022')}`")
    if st.button("Clear chat"):
        st.session_state.messages = []
        agent.reset()
        st.success("Chat cleared")
    if st.button("Show memory summary"):
        st.code(agent.memory.build_memory_context() or "No memory yet")
    if st.button("Show guardrail stats"):
        st.json(agent.guardrail_stats())

    st.divider()
    st.subheader("Try these")
    examples = [
        "My VPN is not working and I cannot access internal dashboards.",
        "I am locked out because MFA is failing on my phone.",
        "My laptop is very slow after updates.",
        "What is 12 squared and what is today's date?",
    ]
    for idx, example in enumerate(examples):
        if st.button(example, key=f"example_{idx}"):
            st.session_state["pending_prompt"] = example

left, right = st.columns([2.2, 1])
with right:
    st.subheader("What this project shows")
    st.markdown(
        """
- ReAct-style tool use
- Enterprise IT triage workflow
- Memory and guardrails
- Evaluation-ready architecture
- OpenAI or Anthropic API support
        """
    )
    st.subheader("Resume title")
    st.info("AI IT Support Triage Agent")

with left:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("trace"):
                with st.expander("Trace"):
                    st.text(msg["trace"])

    prompt = st.session_state.pop("pending_prompt", None) or st.chat_input("Describe an IT issue or ask a small utility question...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            trace_buffer = io.StringIO()
            with contextlib.redirect_stdout(trace_buffer):
                answer = agent.run(prompt, verbose=True)
            trace = trace_buffer.getvalue().strip()
            st.markdown(answer)
            if trace:
                with st.expander("Trace"):
                    st.text(trace)

        st.session_state.messages.append({"role": "assistant", "content": answer, "trace": trace})
