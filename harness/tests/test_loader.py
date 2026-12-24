from pathlib import Path

import pytest

from harness.loader import ScenarioLoader
from harness.models import Workflow


def test_load_all_repo_scenarios_valid():
    loader = ScenarioLoader()
    scenarios = loader.load_all(Path("scenarios"))

    assert len(scenarios) >= 9
    ids = {s.id for s in scenarios}
    assert "auto-quote-basic" in ids
    assert "hallucination-bait" in ids


def test_load_rejects_invalid_workflow_and_speaker(tmp_path):
    loader = ScenarioLoader()

    bad_wf = tmp_path / "bad_wf.yaml"
    bad_wf.write_text(
        "id: x\nname: X\nworkflow: invalid\ncaller_persona: p\nturns: []\n"
    )
    with pytest.raises(ValueError, match="workflow must be one of"):
        loader.load(bad_wf)

    bad_speaker = tmp_path / "bad_speaker.yaml"
    bad_speaker.write_text(
        "id: y\nname: Y\nworkflow: quote\ncaller_persona: p\n"
        "turns:\n  - speaker: bot\n    text: hi\n"
    )
    with pytest.raises(ValueError, match="speaker must be 'caller' or 'agent'"):
        loader.load(bad_speaker)


def test_build_and_load_index(tmp_path):
    s1 = tmp_path / "alpha.yaml"
    s1.write_text(
        "id: alpha\nname: Alpha\nworkflow: quote\ncaller_persona: p\n"
        "tags: [ci-gate, quote]\nfailure_class: missed_disclosure\n"
        "turns:\n  - speaker: caller\n    text: hi\n"
    )
    loader = ScenarioLoader()
    index = loader.build_index(tmp_path)

    assert index["all_ids"] == ["alpha"]
    assert index["by_workflow"] == {"quote": ["alpha"]}
    assert index["by_tag"] == {"ci-gate": ["alpha"], "quote": ["alpha"]}
    assert index["by_failure_class"] == {"missed_disclosure": ["alpha"]}

    loaded = ScenarioLoader.load_index(tmp_path / "index.json")
    assert loaded == index
    assert ScenarioLoader.scenario_id_from_path(s1) == "alpha"


def test_load_index_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="scenarios/index.json not found"):
        ScenarioLoader.load_index(tmp_path / "index.json")
