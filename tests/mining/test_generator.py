import json
from unittest.mock import Mock

import pytest
import yaml

from harness.loader import ScenarioLoader
from harness.models import Workflow
from mining.generator import generate_scenario
from mining.models import FailureEvent, ProductionCall, ProductionTurn


@pytest.fixture
def sample_failure():
    call = ProductionCall(
        call_id="call-123",
        turns=[
            ProductionTurn(speaker="caller", text="Hello"),
            ProductionTurn(speaker="agent", text="Hi, how can I help?"),
        ],
    )
    return FailureEvent(
        call_id="call-123",
        failure_tags=["missed_disclosure"],
        call_data=call,
    )


def test_generate_scenario_malformed_json_returns_none(sample_failure, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    llm = Mock()
    llm.complete.return_value = "invalid json {[[[]]}"

    result = generate_scenario(sample_failure, llm)

    assert result is None
    assert not (tmp_path / "scenarios/regression/pending").exists()


def test_generate_scenario_writes_schema_valid_yaml_and_strips_fences(sample_failure, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    payload = {
        "workflow": "quote",
        "caller_persona": "A user asking for an auto quote.",
        "opening_line": "Hi, can I get a quote?",
        "expected_outcomes": [{"disclosed": "premium disclaimer"}],
    }
    llm = Mock()
    llm.complete.return_value = f"```json\n{json.dumps(payload)}\n```"

    out_path = generate_scenario(sample_failure, llm)

    assert out_path is not None
    assert out_path.exists()
    assert out_path.name == "regression-call-123.yaml"

    raw = yaml.safe_load(out_path.read_text())
    assert raw["tags"] == ["regression", "missed_disclosure"]
    assert raw["failure_class"] == "missed_disclosure"

    # Must conform to the repository's real ScenarioLoader schema
    scenario = ScenarioLoader().load(out_path)
    assert scenario.id == "regression-call-123"
    assert scenario.workflow == Workflow.QUOTE
    assert scenario.turns[0].text == "Hi, can I get a quote?"
    assert scenario.expected_outcomes == [{"args": {}, "disclosed": "premium disclaimer"}]
