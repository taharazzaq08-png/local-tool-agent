"""
Tool-using agent — native tool-calling approach.

Uses the LLM's built-in function-calling mechanism to decide, on its own,
whether a tool is needed and which one to call. This is the standard,
industry-default pattern for small-to-moderate tool counts (roughly under
20-30 tools). Reliability depends on model capability — see README for a
documented comparison against the classification-based approach.

Usage:
    python agent_native.py
"""

import ollama
from datetime import datetime


CHAT_MODEL = "qwen3:8b"   # native tool-calling needs a reasonably capable model


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

def calculator(expression):
    """Evaluate a basic arithmetic expression and return a formatted result."""
    expression = expression.replace("×", "*").replace("÷", "/")
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"{result:,}" if isinstance(result, (int, float)) else str(result)
    except Exception as e:
        return f"Error: {e}"


def get_current_datetime():
    """Return the current real-world date and time."""
    return datetime.now().strftime("%A, %B %d, %Y — %I:%M %p")


tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluates a basic arithmetic expression and returns the exact, "
                "correctly formatted result. Use this for ANY math question. "
                "Do NOT use this for non-math questions (e.g. dates, facts, geography)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "e.g. '8473 * 962'"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": (
                "Returns the current real-world date and time. ONLY use this if the "
                "question is specifically about today's date, current time, or 'now'. "
                "Do NOT use this for unrelated questions like geography, facts, or "
                "general knowledge, and do NOT use this for math questions."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    }
]


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------

def ask_agent(question):
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": question}],
        tools=tools,
        options={"temperature": 0}
    )
    model_message = response["message"]

    if not model_message.get("tool_calls"):
        return model_message.get("content", "[No answer produced]")

    call = model_message["tool_calls"][0]
    tool_name = call["function"]["name"]
    tool_args = call["function"]["arguments"]

    print(f"[Model requested: {tool_name}({tool_args})]")

    if tool_name == "calculator":
        tool_result = calculator(tool_args["expression"])
    elif tool_name == "get_current_datetime":
        tool_result = get_current_datetime()
    else:
        tool_result = f"Error: unknown tool '{tool_name}'"

    print(f"[Tool result: {tool_result}]")

    # Finalize with a fresh prompt rather than continuing the tool-call
    # conversation directly — this avoids a "I don't have real-time access"
    # refusal reflex observed when the model is asked to relay a tool result
    # within the same tool-call-shaped conversation.
    finalize_prompt = f"""Fact: {tool_result}

Question: {question}

Answer the question directly using the fact above. State it as a known,
current fact — you DO have this information, it was just given to you."""

    final_response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": finalize_prompt}],
        options={"temperature": 0}
    )
    return final_response["message"]["content"]


if __name__ == "__main__":
    print(ask_agent("What is 8473 multiplied by 962?"))
    print()
    print(ask_agent("What's today's date?"))
    print()
    print(ask_agent("What's the capital of France?"))
