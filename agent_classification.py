"""
Tool-using agent — classification-based approach.

Instead of relying on the LLM's native tool-calling judgment, this version
explicitly classifies the question first (CALCULATOR / DATETIME / NONE),
then only invokes a tool if the classification matches. This was built to
compensate for a small local model (llama3.2:3b) being unreliable at
native tool-selection judgment — see README for the full comparison with
the native tool-calling approach in agent_native.py.

Usage:
    python agent_classification.py
"""

import ollama
from datetime import datetime


CHAT_MODEL = "llama3.2:3b"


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


# --------------------------------------------------------------------------
# Classification step
# --------------------------------------------------------------------------

def classify_question(question):
    """Classify the question as CALCULATOR, DATETIME, or NONE, independent
    of the model's native tool-calling mechanism."""
    prompt = f"""Classify the following question into exactly ONE category.
Respond with ONLY one word: CALCULATOR, DATETIME, or NONE.

- CALCULATOR: the question requires doing arithmetic/math.
- DATETIME: the question asks about today's date, current time, or "now".
- NONE: anything else (facts, geography, general knowledge, etc.)

Question: {question}

Category:"""

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0}
    )
    category = response["message"]["content"].strip().upper()

    for valid in ["CALCULATOR", "DATETIME", "NONE"]:
        if valid in category:
            return valid
    return "NONE"


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------

def ask_agent(question):
    category = classify_question(question)
    print(f"[Classified as: {category}]")

    if category == "CALCULATOR":
        extract_prompt = f"Extract ONLY the arithmetic expression from this question, nothing else: {question}"
        extract_response = ollama.chat(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": extract_prompt}],
            options={"temperature": 0}
        )
        expression = extract_response["message"]["content"].strip()
        tool_result = calculator(expression)
        print(f"[Tool result: {tool_result}]")

    elif category == "DATETIME":
        tool_result = get_current_datetime()
        print(f"[Tool result: {tool_result}]")

    else:
        direct_response = ollama.chat(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": question}],
            options={"temperature": 0}
        )
        return direct_response["message"]["content"]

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
