import os
import pytest
from selfheal import (
    CalculatorAgent, SafeEvalAgent, SummarizerAgent,
    SupervisorAgent, PlannerLLM, AgentResult,
)

# Force offline mode for deterministic CI runs regardless of local env
os.environ.pop("ANTHROPIC_API_KEY", None)


def test_calculator_agent_basic():
    assert CalculatorAgent().run("2 + 2") == 4


def test_calculator_agent_rejects_symbolic():
    with pytest.raises(ValueError):
        CalculatorAgent().run("sqrt(4)")


def test_safe_eval_agent_handles_sqrt_and_power():
    assert SafeEvalAgent().run("sqrt(144) + 2^3") == 20.0


def test_llm_offline_mode_active_without_key():
    assert PlannerLLM().online is False


def test_llm_offline_classifier_routes_math():
    assert PlannerLLM().classify_task("12 * (4 + 3)") == "math"


def test_llm_offline_classifier_routes_text():
    assert PlannerLLM().classify_task("Explain what an autonomous agent is.") == "text"


def test_supervisor_heals_from_calculator_to_safe_eval():
    sup = SupervisorAgent()
    result, trace = sup.handle("sqrt(144) + 2^3")
    assert result.success is True
    assert result.agent_name == "SafeEvalAgent"
    assert result.attempt == 2
    assert trace.events[0]["success"] is False
    assert trace.events[1]["success"] is True


def test_supervisor_succeeds_first_try_when_possible():
    sup = SupervisorAgent()
    result, _ = sup.handle("10 / 2")
    assert result.success is True
    assert result.agent_name == "CalculatorAgent"
    assert result.attempt == 1


def test_supervisor_summarizes_text_offline():
    sup = SupervisorAgent()
    text = "Agentic AI systems plan, use tools, and act autonomously toward a goal."
    result, _ = sup.handle(text)
    assert result.success is True
    assert result.agent_name == "SummarizerAgent"
    assert "offline-mode summary" in result.output


def test_summarizer_rejects_too_short_text():
    with pytest.raises(ValueError):
        SummarizerAgent(PlannerLLM()).run("hi")


def test_agent_result_dataclass_defaults():
    r = AgentResult(success=True, output=42)
    assert r.agent_name == ""
    assert r.attempt == 0
