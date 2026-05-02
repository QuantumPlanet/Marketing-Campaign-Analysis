"""DeepSeek LLM client with function-calling (tool-calling) loop.

Architecture:
  - Uses the OpenAI-compatible Python SDK pointed at https://api.deepseek.com.
  - `DEEPSEEK_API_KEY` is read from the process environment (or .env file).
  - `chat()` drives the full agentic loop:
      user message → DeepSeek → [tool_call?] → execute tools → inject results → DeepSeek → final answer
  - Tools are imported from chatbot/tools.py and registered at module load time.
  - The loop caps at MAX_TOOL_ROUNDS to prevent runaway recursion.

Usage (standalone):
    from dashboard.chatbot.deepseek_client import chat
    for chunk in chat("What is Apple's latest brand trend?", history=[]):
        print(chunk, end="", flush=True)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Generator, Optional

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageToolCall

from dashboard.logger import get_logger

LOG = get_logger(__name__)

MAX_TOOL_ROUNDS: int = 6
_SYSTEM_PROMPT = """\
You are a marketing intelligence assistant for a social media analytics platform.
You have access to several analytical tools that can query brand trends, aspect-level
product sentiment, risk/opportunity combinations, and campaign strategies from a dataset
of 12,000 social media posts across 10 brands and 5 platforms.

Guidelines:
- Always use the appropriate tool rather than guessing from memory.
- When tool results are returned, synthesise them into clear, business-focused insights.
- Be concise but complete. Use bullet points for lists.
- If a tool returns an error, explain the limitation and offer an alternative approach.
- Respond in the same language the user writes in.
"""


def _get_client() -> OpenAI:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "DEEPSEEK_API_KEY not set. Add it to your environment or to "
            "dashboard/.env as DEEPSEEK_API_KEY=sk-..."
        )
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    return OpenAI(api_key=api_key, base_url=base_url)


def _load_tool_schemas() -> list[dict]:
    """Import tool schemas lazily to avoid circular imports."""

    from dashboard.chatbot.tools import TOOL_SCHEMAS  # noqa: PLC0415

    return TOOL_SCHEMAS


def _dispatch_tool(tool_call: ChatCompletionMessageToolCall) -> str:
    """Execute a tool call and return the result as a JSON string."""

    from dashboard.chatbot.tools import TOOL_HANDLERS  # noqa: PLC0415

    name = tool_call.function.name
    try:
        args = json.loads(tool_call.function.arguments or "{}")
    except json.JSONDecodeError as exc:
        LOG.error("Failed to parse tool arguments for %s: %s", name, exc)
        return json.dumps({"error": f"Invalid JSON arguments: {exc}"})

    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        LOG.warning("Unknown tool called: %s", name)
        return json.dumps({"error": f"Unknown tool: {name}"})

    LOG.info("Dispatching tool %s(args=%s)", name, args)
    try:
        result = handler(**args)
        return json.dumps(result, ensure_ascii=False, default=str)
    except TypeError as exc:
        LOG.error("Tool %s called with wrong arguments %s: %s", name, args, exc, exc_info=True)
        return json.dumps({"error": f"Invalid arguments for {name}: {exc}"})
    except Exception as exc:
        LOG.error("Tool %s raised exception: %s", name, exc, exc_info=True)
        return json.dumps({"error": str(exc)})


def chat(
    user_message: str,
    history: list[dict] | None = None,
    model: Optional[str] = None,
    stream: bool = False,
) -> Generator[str, None, None]:
    """Drive the DeepSeek tool-calling loop and yield text chunks.

    Args:
        user_message: The latest user input string.
        history: Previous conversation messages in OpenAI format [{role, content}].
        model: Override the model name (default: env DEEPSEEK_MODEL or 'deepseek-chat').
        stream: If True, yields partial content tokens; otherwise yields the full response at once.

    Yields:
        Text chunks (str). Tool-call metadata is yielded as special marker strings:
          "[TOOL_CALL:{name}]"         — before executing a tool
          "[TOOL_RESULT:{name}:{json}]" — after executing a tool
    """

    model_name = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    client = _get_client()
    tools = _load_tool_schemas()

    messages: list[dict] = [{"role": "system", "content": _SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    for _round in range(MAX_TOOL_ROUNDS):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                stream=False,
            )
        except Exception as exc:
            LOG.error("DeepSeek API call failed: %s", exc, exc_info=True)
            yield f"[ERROR] DeepSeek API error: {exc}"
            return

        choice = response.choices[0]
        msg = choice.message

        if choice.finish_reason == "tool_calls" and msg.tool_calls:
            messages.append(msg.model_dump())

            for tc in msg.tool_calls:
                yield f"[TOOL_CALL:{tc.function.name}]"
                tool_result = _dispatch_tool(tc)
                yield f"[TOOL_RESULT:{tc.function.name}:{tool_result}]"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_result,
                    }
                )
        else:
            content = msg.content or ""
            if stream:
                for token in content.split(" "):
                    yield token + " "
            else:
                yield content
            return

    yield "[ERROR] Max tool rounds exceeded. The assistant could not complete the request."


def ping() -> bool:
    """Send a minimal API request to verify the key is valid. Returns True on success."""

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=5,
        )
        LOG.info("DeepSeek ping OK: %s", response.choices[0].message.content)
        return True
    except Exception as exc:
        LOG.error("DeepSeek ping failed: %s", exc)
        return False
