"""Page 8: AI Marketing Chatbot (DeepSeek + Function Calling).

Chat interface with:
- st.chat_message for human / assistant bubbles
- st.session_state for persistent conversation history
- Collapsible expanders showing each tool call & result
- Graceful error display when DEEPSEEK_API_KEY is not set
"""

from __future__ import annotations

import sys
from pathlib import Path

_here = Path(__file__).resolve()
for _p in _here.parents:
    if (_p / "dashboard" / "paths.py").is_file():
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
        break

import json

import streamlit as st

st.set_page_config(page_title="Marketing Chatbot", layout="wide")
st.title("Marketing Intelligence Chatbot")
st.caption("Powered by DeepSeek LLM with 5 analytical tools across the dataset")

SUGGESTED_QUESTIONS = [
    "What is Apple's monthly post volume trend?",
    "What are the top 5 high-opportunity combinations on Instagram?",
    "What is the biggest high-risk combination for CyberMonday?",
    "Compare iPhone and Galaxy S24 on battery aspect sentiment.",
    "Generate a strategy plan summary.",
    "Analyse this review: 'Great product, but delivery was terrible and support is non-existent.'",
]

with st.sidebar:
    st.subheader("Try these questions")
    for q in SUGGESTED_QUESTIONS:
        if st.button(q, key=f"sq_{hash(q)}", use_container_width=True):
            st.session_state.setdefault("chatbot_pending_input", q)

    if st.button("Clear conversation", type="secondary"):
        st.session_state["chatbot_history"] = []
        st.session_state["chatbot_messages_display"] = []
        st.rerun()

if "chatbot_history" not in st.session_state:
    st.session_state["chatbot_history"] = []
if "chatbot_messages_display" not in st.session_state:
    st.session_state["chatbot_messages_display"] = []


def _render_display_messages():
    for msg in st.session_state["chatbot_messages_display"]:
        role = msg["role"]
        if role == "user":
            with st.chat_message("user"):
                st.write(msg["content"])
        elif role == "assistant":
            with st.chat_message("assistant"):
                st.write(msg["content"])
        elif role == "tool_call":
            with st.expander(f"Tool call: `{msg['tool_name']}`", expanded=False):
                st.code(msg.get("args", ""), language="json")
        elif role == "tool_result":
            with st.expander(f"Tool result: `{msg['tool_name']}`", expanded=False):
                try:
                    parsed = json.loads(msg["content"])
                    st.json(parsed)
                except Exception:
                    st.code(msg["content"])


_render_display_messages()

pending = st.session_state.pop("chatbot_pending_input", None)
user_input = st.chat_input("Ask me anything about the marketing dataset...") or pending

if user_input:
    st.session_state["chatbot_messages_display"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    history = st.session_state["chatbot_history"].copy()

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        tool_calls_made: list[dict] = []
        tool_results_made: list[dict] = []

        try:
            from dashboard.chatbot.deepseek_client import chat

            for chunk in chat(user_input, history=history):
                if chunk.startswith("[TOOL_CALL:"):
                    tool_name = chunk[len("[TOOL_CALL:") : -1]
                    tool_calls_made.append({"tool_name": tool_name})
                    response_placeholder.markdown(f"*Calling tool `{tool_name}`...*")
                elif chunk.startswith("[TOOL_RESULT:"):
                    inner = chunk[len("[TOOL_RESULT:") :]
                    first_colon = inner.index(":")
                    tool_name = inner[:first_colon]
                    result_json = inner[first_colon + 1 :]
                    tool_results_made.append({"tool_name": tool_name, "content": result_json})
                elif chunk.startswith("[ERROR]"):
                    full_response = chunk
                else:
                    full_response += chunk
                    response_placeholder.markdown(full_response + "_")

            response_placeholder.markdown(full_response)

        except EnvironmentError as exc:
            full_response = f"**Configuration error**: {exc}"
            response_placeholder.warning(full_response)
        except Exception as exc:
            full_response = f"**Unexpected error**: {exc}"
            response_placeholder.error(full_response)

    for tc in tool_calls_made:
        with st.expander(f"Tool called: `{tc['tool_name']}`", expanded=False):
            st.caption("Arguments were sent to the tool.")
        st.session_state["chatbot_messages_display"].append(
            {"role": "tool_call", "tool_name": tc["tool_name"], "args": ""}
        )

    for tr in tool_results_made:
        with st.expander(f"Tool result: `{tr['tool_name']}`", expanded=False):
            try:
                st.json(json.loads(tr["content"]))
            except Exception:
                st.code(tr["content"])
        st.session_state["chatbot_messages_display"].append(
            {"role": "tool_result", "tool_name": tr["tool_name"], "content": tr["content"]}
        )

    st.session_state["chatbot_messages_display"].append({"role": "assistant", "content": full_response})
    st.session_state["chatbot_history"].append({"role": "user", "content": user_input})
    st.session_state["chatbot_history"].append({"role": "assistant", "content": full_response})
