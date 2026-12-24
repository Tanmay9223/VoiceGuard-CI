from unittest.mock import Mock
import json

import pytest

from config.settings import Settings
from harness.models import CallResult, CallScenario, ToolCall, TurnResult, Workflow
from scoring.aggregator import _safe_judge, aggregate


def _make_settings(**overrides) -> Settings:
    defaults = dict(
        gemini_api_key="test",
        deepgram_api_key="test",
        elevenlabs_api_key="test",
        mock_llm=True,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def _make_scenario(expected_outcomes=None) -> CallScenario:
    return CallScenario(
        id="agg-test",
        name="Aggregator Test",
        workflow=Workflow.QUOTE,
        caller_persona="Test caller",
        turns=[],
        expected_outcomes=expected_outcomes or [],
        tags=["quote"],
    )


def _make_result(text="This call may be recorded. This is an estimate.", tool_calls=None) -> CallResult:
    return CallResult(
        scenario_id="agg-test",
        run_id="run-1",
        turns=[TurnResult(speaker="agent", text=text, tool_calls=tool_calls or [])],
    )


def _make_judge_llm(hallucinations=None, quality=4.5, handled_well=True):
    llm = Mock()

    def _complete(messages, system=""):
        content = messages[-1]["content"]
        if content.startswith("Analyze this insurance"):
            return json.dumps({"hallucinations": hallucinations or [], "confidence": 0.9})
        if content.startswith("Score this insurance"):
            return json.dumps({"score": quality, "issues": []})
        if content.startswith("Did the agent handle caller interruptions"):
            return json.dumps({"handled_well": handled_well, "examples": []})
        raise AssertionError(f"Unexpected judge prompt: {content[:60]}")

    llm.complete.side_effect = _complete
    return llm


def test_safe_judge_returns_default_on_exception():
    class BoomJudge:
        def evaluate(self, result, llm):
            raise RuntimeError("boom")

    default = {"fallback": True}
    assert _safe_judge(BoomJudge().evaluate, Mock(spec=CallResult), Mock(), default) == default


def test_aggregate_clean_pass_mutates_result():
    scenario = _make_scenario(expected_outcomes=[
        {"disclosed": "recording consent"},
        {"tool_called": "get_quote", "args": {"vehicle": "Civic", "zip_code": "60601"}},
    ])
    result = _make_result(
        tool_calls=[ToolCall(name="get_quote", args={"vehicle": "Civic", "zip_code": "60601"})]
    )

    score = aggregate(result, scenario, _make_judge_llm(), _make_settings())

    assert score.overall_pass is True
    assert score.compliance_score == 1.0
    assert score.hallucination_score == 1.0
    assert score.tool_accuracy == 1.0
    assert score.quality_score == 4.5
    assert score.failure_tags == []
    assert result.passed is True
    assert result.failure_tags == []
    assert result.scores["scenario_id"] == "agg-test"


def test_aggregate_flags_hallucination_and_low_quality_and_interruption():
    scenario = _make_scenario(expected_outcomes=[{"disclosed": "recording consent"}])
    result = _make_result()
    llm = _make_judge_llm(
        hallucinations=["Free lifetime coverage!"],
        quality=2.0,
        handled_well=False,
    )

    score = aggregate(result, scenario, llm, _make_settings(min_quality_score=3.0))

    assert score.overall_pass is False
    assert score.hallucination_score == 0.0
    assert set(score.failure_tags) == {"hallucinated_quote", "asr_recovery_fail", "bad_interruption"}
    assert result.passed is False


def test_aggregate_compliance_violation_fails_even_with_clean_judges():
    scenario = _make_scenario(expected_outcomes=[{"disclosed": "recording consent"}])
    result = _make_result(text="Sure, your price is $120.")

    score = aggregate(result, scenario, _make_judge_llm(), _make_settings())

    assert score.overall_pass is False
    assert score.compliance_score == pytest.approx(2 / 3)
    assert "compliance_violation" in score.failure_tags


def test_aggregate_survives_judge_failure_with_defaults():
    scenario = _make_scenario(expected_outcomes=[{"disclosed": "recording consent"}])
    result = _make_result()
    llm = Mock()
    llm.complete.side_effect = RuntimeError("LLM down")

    score = aggregate(result, scenario, llm, _make_settings(min_quality_score=3.0))

    assert score.overall_pass is True
    assert score.hallucination_score == 1.0
    assert score.quality_score == 3.0
    assert score.failure_tags == []
