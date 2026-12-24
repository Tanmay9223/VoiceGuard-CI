import json
import logging
from unittest.mock import Mock

import pytest

from harness.models import CallResult, ToolCall, TurnResult
from harness.providers import LLMProvider
from scoring.llm_judge import (
    ConversationQualityJudge,
    HallucinationJudge,
    InterruptionHandlingJudge,
    _JUDGE_SYSTEM,
    _call_judge,
)


def test_call_judge_strips_markdown_fences_and_sends_system_prompt():
    llm_mock = Mock(spec=LLMProvider)
    expected = {"score": 5, "issues": [], "reasoning": "Good"}
    llm_mock.complete.return_value = f"```json\n{json.dumps(expected)}\n```"

    result = _call_judge(llm_mock, "Test prompt")

    assert result == expected
    llm_mock.complete.assert_called_once_with(
        [{"role": "user", "content": "Test prompt"}], system=_JUDGE_SYSTEM
    )


def test_call_judge_invalid_json_raises_and_logs(caplog):
    llm_mock = Mock(spec=LLMProvider)
    llm_mock.complete.return_value = "invalid json string"

    with caplog.at_level(logging.ERROR):
        with pytest.raises(ValueError, match="Judge returned invalid JSON"):
            _call_judge(llm_mock, "Test prompt")

    assert "[Judge] Failed to parse JSON: 'invalid json string'" in caplog.text


def test_hallucination_judge_includes_tool_results_and_logs_findings(caplog):
    llm_mock = Mock(spec=LLMProvider)
    llm_mock.complete.return_value = json.dumps({
        "hallucinations": ["Zero deductible forever"],
        "confidence": 0.92,
    })
    call_result = CallResult(
        scenario_id="halluc-1",
        run_id="r1",
        turns=[
            TurnResult(speaker="caller", text="What is my deductible?"),
            TurnResult(
                speaker="agent",
                text="Zero deductible forever.",
                tool_calls=[ToolCall(name="get_quote", args={"vehicle": "Civic"}, response={"deductible": 500})],
            ),
        ],
    )

    with caplog.at_level(logging.WARNING):
        data = HallucinationJudge().evaluate(call_result, llm_mock)

    prompt = llm_mock.complete.call_args.args[0][0]["content"]
    assert '"deductible": 500' in prompt
    assert "[AGENT]: Zero deductible forever." in prompt
    assert "[CALLER]:" not in prompt
    assert data["hallucinations"] == ["Zero deductible forever"]
    assert "1 hallucination(s) in scenario halluc-1" in caplog.text


def test_conversation_quality_judge_slices_last_ten_turns():
    llm_mock = Mock(spec=LLMProvider)
    llm_mock.complete.return_value = json.dumps({"score": 4.0, "issues": []})
    turns = [TurnResult(speaker="caller", text=f"turn-{i}") for i in range(14)]
    call_result = CallResult(scenario_id="q1", run_id="r1", turns=turns)

    data = ConversationQualityJudge().evaluate(call_result, llm_mock)

    prompt = llm_mock.complete.call_args.args[0][0]["content"]
    assert "turn-0" not in prompt
    assert "turn-3" not in prompt
    assert "turn-4" in prompt
    assert "turn-13" in prompt
    assert data["score"] == 4.0


def test_interruption_handling_judge_passes_full_transcript():
    llm_mock = Mock(spec=LLMProvider)
    llm_mock.complete.return_value = json.dumps({
        "interruptions_detected": True,
        "handled_well": False,
        "examples": ["Ignored caller question"],
    })
    call_result = CallResult(
        scenario_id="int-1",
        run_id="r1",
        turns=[
            TurnResult(speaker="caller", text="Wait stop"),
            TurnResult(speaker="agent", text="Continuing anyway"),
        ],
    )

    data = InterruptionHandlingJudge().evaluate(call_result, llm_mock)

    prompt = llm_mock.complete.call_args.args[0][0]["content"]
    assert "[CALLER]: Wait stop" in prompt
    assert "[AGENT]: Continuing anyway" in prompt
    assert data["handled_well"] is False
