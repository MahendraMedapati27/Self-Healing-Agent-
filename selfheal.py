"""
SelfHeal — A Self-Healing Multi-Agent System
==============================================
A minimal, dependency-light framework that demonstrates the
"Supervisor + Worker + Automatic Error Recovery" agentic pattern.

Design:
- BaseAgent: contract every worker agent implements.
- Specialist agents: CalculatorAgent, SafeEvalAgent, SummarizerAgent.
- SupervisorAgent: routes tasks, watches for failures, and HEALS the
  pipeline at runtime by retrying with a different strategy/agent
  instead of just crashing or returning an error to the user.
- PlannerLLM: a thin wrapper that calls the real Anthropic Claude API
  if ANTHROPIC_API_KEY is set, and transparently falls back to a
  deterministic offline planner otherwise. This lets the whole file
  run end-to-end with zero API key (great for CI/tests) while still
  being production-real when a key is present.

Run:
    python selfheal.py
Test:
    python -m pytest test_selfheal.py -v
"""

from __future__ import annotations
import os
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("selfheal")


# ---------------------------------------------------------------------------
# 1. Shared task/result contracts
# ---------------------------------------------------------------------------

@dataclass
class AgentResult:
    success: bool
    output: Any = None
    error: Optional[str] = None
    agent_name: str = ""
    attempt: int = 0


@dataclass
class HealingTrace:
    """Records every attempt so we can explain *how* the system healed itself."""
    events: list = field(default_factory=list)

    def log_attempt(self, agent_name: str, attempt: int, success: bool, detail: str):
        self.events.append(
            {"agent": agent_name, "attempt": attempt, "success": success, "detail": detail}
        )

    def summary(self) -> str:
        lines = []
        for e in self.events:
            status = "OK" if e["success"] else "FAIL"
            lines.append(f"  [{e['attempt']}] {e['agent']:<16} {status}  {e['detail']}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Base agent contract
# ---------------------------------------------------------------------------

class BaseAgent:
    name: str = "base"

    def run(self, task: str) -> Any:
        """Should raise an exception on failure — the Supervisor decides what to do."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 3. Worker agents (each has a real, distinct failure mode)
# ---------------------------------------------------------------------------

class CalculatorAgent(BaseAgent):
    """Fast path: uses Python's arithmetic eval on numeric-only expressions.
    Deliberately strict — fails (raises) on anything symbolic or unsafe,
    which is exactly the trigger the Supervisor needs to demonstrate healing.
    """
    name = "CalculatorAgent"
    ALLOWED_CHARS = set("0123456789+-*/(). ")

    def run(self, task: str) -> float:
        expr = task.strip()
        if not expr or any(ch not in self.ALLOWED_CHARS for ch in expr):
            raise ValueError(f"Unsupported expression for fast-path calculator: {expr!r}")
        return eval(expr, {"__builtins__": {}}, {})


class SafeEvalAgent(BaseAgent):
    """Fallback path: handles a wider grammar (e.g. 'sqrt', '^') that the
    fast CalculatorAgent rejects. This is the agent the Supervisor
    reroutes to when CalculatorAgent fails.
    """
    name = "SafeEvalAgent"

    def run(self, task: str) -> float:
        import math
        expr = task.strip().replace("^", "**").replace("sqrt", "math.sqrt")
        allowed_names = {"math": math}
        try:
            return eval(expr, {"__builtins__": {}}, allowed_names)
        except Exception as e:
            raise ValueError(f"SafeEvalAgent could not parse {task!r}: {e}")


class SummarizerAgent(BaseAgent):
    """Text summarization. Uses the real Claude API when a key is present,
    otherwise a deterministic offline heuristic — so tests never depend
    on network access or billing.
    """
    name = "SummarizerAgent"

    def __init__(self, llm: "PlannerLLM"):
        self.llm = llm

    def run(self, task: str) -> str:
        if len(task.strip()) < 5:
            raise ValueError("Text too short to summarize meaningfully.")
        return self.llm.summarize(task)


# ---------------------------------------------------------------------------
# 4. LLM wrapper with automatic online/offline fallback
# ---------------------------------------------------------------------------

class PlannerLLM:
    """Wraps the Anthropic API. If no key is configured, falls back to a
    deterministic offline summarizer/classifier so the whole pipeline
    still runs (useful for demos, CI, and offline development).
    """

    def __init__(self):
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        self.client = None
        if self.api_key:
            try:
                import anthropic
                self.client = anthropic.Anthropic(api_key=self.api_key)
            except Exception as e:  # pragma: no cover
                log.warning(f"Falling back to offline mode: {e}")
                self.client = None

    @property
    def online(self) -> bool:
        return self.client is not None

    def summarize(self, text: str) -> str:
        if self.online:
            msg = self.client.messages.create(
                model="claude-sonnet-5",
                max_tokens=120,
                messages=[{"role": "user", "content": f"Summarize in one sentence:\n\n{text}"}],
            )
            return msg.content[0].text.strip()
        first_sentence = text.strip().split(".")[0].strip()
        return f"(offline-mode summary) {first_sentence}. [{len(text.split())} words total]"

    def classify_task(self, task: str) -> str:
        """Returns 'math' or 'text'. Used by the Supervisor's router."""
        if self.online:
            msg = self.client.messages.create(
                model="claude-sonnet-5",
                max_tokens=10,
                messages=[{
                    "role": "user",
                    "content": f"Reply with exactly one word, 'math' or 'text'. Task: {task}"
                }],
            )
            label = msg.content[0].text.strip().lower()
            return "math" if "math" in label else "text"
        stripped = task.strip()
        math_chars = set("0123456789+-*/^()")
        ratio = sum(c in math_chars for c in stripped) / max(len(stripped), 1)
        return "math" if ratio > 0.3 else "text"


# ---------------------------------------------------------------------------
# 5. Supervisor — this is where the "self-healing" happens
# ---------------------------------------------------------------------------

class SupervisorAgent:
    """
    Routes each task to a primary worker. If the primary worker raises,
    the Supervisor does NOT propagate the crash — it:
      1. Logs the failure to the HealingTrace
      2. Selects a fallback strategy for that failure type
      3. Retries (bounded by max_retries)
      4. Returns a structured AgentResult either way
    """

    def __init__(self, llm: Optional[PlannerLLM] = None, max_retries: int = 2):
        self.llm = llm or PlannerLLM()
        self.max_retries = max_retries
        self.calculator = CalculatorAgent()
        self.safe_eval = SafeEvalAgent()
        self.summarizer = SummarizerAgent(self.llm)

        # Recovery map: when key fails, try value next.
        self.fallback_chain = {"CalculatorAgent": self.safe_eval}

    def _primary_agent_for(self, task_type: str) -> BaseAgent:
        return self.calculator if task_type == "math" else self.summarizer

    def handle(self, task: str):
        trace = HealingTrace()
        task_type = self.llm.classify_task(task)
        agent: BaseAgent = self._primary_agent_for(task_type)

        attempt = 0
        last_error = None
        while attempt <= self.max_retries:
            attempt += 1
            try:
                output = agent.run(task)
                trace.log_attempt(agent.name, attempt, True, f"output={output!r}")
                return (
                    AgentResult(success=True, output=output, agent_name=agent.name, attempt=attempt),
                    trace,
                )
            except Exception as e:
                last_error = str(e)
                trace.log_attempt(agent.name, attempt, False, last_error)
                log.warning(f"{agent.name} failed (attempt {attempt}): {last_error}")

                # --- HEALING STEP ---
                next_agent = self.fallback_chain.get(agent.name)
                if next_agent is not None:
                    log.info(f"Healing: rerouting {task!r} -> {next_agent.name}")
                    agent = next_agent
                    continue
                break

        return (
            AgentResult(success=False, error=last_error, agent_name=agent.name, attempt=attempt),
            trace,
        )


# ---------------------------------------------------------------------------
# 6. Demo entrypoint
# ---------------------------------------------------------------------------

def demo():
    supervisor = SupervisorAgent()
    mode = "LIVE (Claude API)" if supervisor.llm.online else "OFFLINE (deterministic fallback)"
    print(f"\n=== SelfHeal Multi-Agent Demo — mode: {mode} ===\n")

    tasks = [
        "12 * (4 + 3)",             # CalculatorAgent handles this directly
        "sqrt(144) + 2^3",          # CalculatorAgent FAILS -> heals to SafeEvalAgent
        "Agentic AI systems combine planning, memory, and tool use so that an "
        "LLM can pursue multi-step goals instead of answering a single prompt.",
    ]

    for i, task in enumerate(tasks, 1):
        print(f"--- Task {i}: {task[:60]}{'...' if len(task) > 60 else ''}")
        result, trace = supervisor.handle(task)
        print(trace.summary())
        if result.success:
            print(f"  => FINAL RESULT ({result.agent_name}, attempt {result.attempt}): {result.output}\n")
        else:
            print(f"  => FINAL FAILURE after {result.attempt} attempts: {result.error}\n")


if __name__ == "__main__":
    demo()
