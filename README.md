# Local Tool-Using Agent

A minimal tool-using agent built from scratch, running entirely locally via [Ollama](https://ollama.com) — no paid APIs. Demonstrates the core "agent" pattern behind tools like ChatGPT's calculator/date awareness: the LLM decides it needs a tool, real Python code executes it, and the result is fed back for a grounded final answer.

This project intentionally includes **two working approaches**, built and compared deliberately, because they surfaced a genuine, testable finding about model size and tool-calling reliability.

## The core pattern

```
User question
     |
     v
LLM decides: answer directly, OR request a tool (+ arguments)
     |
     v
If a tool was requested:
     -> Python code actually executes it (the LLM never runs anything itself)
     -> the real result is handed back to the LLM
     |
     v
LLM writes the final answer, grounded in the real tool result
```

## Two approaches, compared

### `agent_native.py` — native tool-calling (industry-default pattern)

Uses the LLM's built-in function-calling mechanism to decide, entirely on its own, whether a tool is needed and which one. This is the standard approach used in most real-world projects for small-to-moderate tool counts.

### `agent_classification.py` — explicit classification step

Classifies the question first (`CALCULATOR` / `DATETIME` / `NONE`) via a dedicated, separate LLM call, and only invokes a tool if the classification matches. Built specifically to compensate for a smaller local model being unreliable at native tool-selection judgment.

### What testing both revealed

| Model | Approach | Result |
|---|---|---|
| `llama3.2:3b` | Native tool-calling | Called the wrong tool for unrelated questions (e.g. triggered a date lookup for a geography question) |
| `llama3.2:3b` | Explicit classification | Correctly skipped tools when none applied |
| `qwen3:8b` | Native tool-calling | Correctly skipped tools on its own — no classification step needed |

**Conclusion:** the wrong-tool-selection problem was a model-capability limitation, not a flaw in native tool-calling as a design. Native tool-calling is the simpler, standard approach and works reliably once the model is capable enough; the classification workaround is a legitimate compensating pattern for smaller/local models, at the cost of extra latency (an additional LLM call per question) and more code to maintain.

## Other bugs found and fixed along the way

- **Infinite tool-calling loop**: continuing to offer `tools` on every round let the model re-request the same tool indefinitely instead of finalizing. Fixed by removing tool access once a result is available, forcing a text response.
- **"I don't have real-time access" refusal reflex**: even with the correct tool result already provided, the model sometimes fell back on a trained-in refusal habit rather than using it. Fixed by finalizing with a fresh, plainly-framed prompt ("Fact: ... Question: ... Answer using the fact above") instead of continuing the tool-call-shaped conversation.
- **Number formatting errors**: the model occasionally misplaced digits/commas when restating a correct number in prose. Fixed by formatting numbers in code (`f"{result:,}"`) before handing them to the model, removing the need for it to reformat anything itself.
- **Non-standard math symbols** (e.g. `×` instead of `*`): normalized in the calculator tool before evaluation.

## Setup

```bash
ollama pull llama3.2:3b
ollama pull qwen3:8b       # optional, needed only for agent_native.py
pip install -r requirements.txt
```

## Usage

```bash
python agent_classification.py
python agent_native.py
```

## When to use which, in practice

- **Small tool count (roughly under ~20-30) + capable model available:** native tool-calling — simpler, standard, less code.
- **Resource-constrained or smaller local model:** an explicit classification/routing step, as demonstrated here, is a reasonable compensating pattern.
- **Large tool count (50-100+), enterprise scale:** neither of these alone is standard practice — production systems typically use a tiered pipeline (intent classification → hybrid embedding + keyword retrieval → re-ranking) to keep tool context small and selection accurate. Out of scope for this project, but a natural next step.

## Possible next steps

- Add a third tool and re-test both approaches as tool count grows
- Add embedding-based tool retrieval for a larger tool inventory
- Combine this with the [RAG project]([../](https://github.com/taharazzaq08-png/local-rag-pipeline)) — document search as one callable tool among several
