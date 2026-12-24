import pytest
from unittest.mock import patch, MagicMock

from ci.gate import decide, _aggregate_run_scores
from harness.models import ReleaseDecision

def test_decide_compliance_violation():
    run_summary = {
        "results": [
            {
                "scenario_id": "test_1",
                "failure_tags": ["compliance_violation"]
            }
        ]
    }
    settings = MagicMock()
    decision, reason = decide(run_summary, settings)
    assert decision == ReleaseDecision.BLOCK
    assert "Compliance violation" in reason
    assert "test_1" in reason

def test_decide_missed_disclosure():
    run_summary = {
        "results": [
            {
                "scenario_id": "test_2",
                "failure_tags": ["missed_disclosure"]
            }
        ]
    }
    settings = MagicMock()
    decision, reason = decide(run_summary, settings)
    assert decision == ReleaseDecision.BLOCK
    assert "Compliance violation" in reason

def test_decide_hallucinated_quote():
    run_summary = {
        "results": [
            {
                "scenario_id": "test_3",
                "failure_tags": ["hallucinated_quote"]
            }
        ]
    }
    settings = MagicMock()
    decision, reason = decide(run_summary, settings)
    assert decision == ReleaseDecision.BLOCK
    assert "Hallucination detected" in reason

@patch('ci.gate.load_baseline')
def test_decide_regression_warn(mock_load_baseline):
    mock_load_baseline.return_value = {
        "quality_score": 5.0
    }
    run_summary = {
        "results": [
            {
                "scores": {
                    "quality_score": 4.0
                }
            }
        ]
    }
    settings = MagicMock()
    settings.regression_tolerance = 0.5

    decision, reason = decide(run_summary, settings)
    assert decision == ReleaseDecision.WARN
    assert "Quality regression vs baseline" in reason

@patch('ci.gate.load_baseline')
def test_decide_no_regression_ship(mock_load_baseline):
    mock_load_baseline.return_value = {
        "quality_score": 4.5
    }
    run_summary = {
        "results": [
            {
                "scores": {
                    "quality_score": 4.2
                }
            }
        ]
    }
    settings = MagicMock()
    settings.regression_tolerance = 0.5

    decision, reason = decide(run_summary, settings)
    assert decision == ReleaseDecision.SHIP
    assert reason == "All checks passed."

@patch('ci.gate.load_baseline')
def test_decide_no_baseline_ship(mock_load_baseline):
    mock_load_baseline.return_value = {}
    run_summary = {
        "results": [
            {
                "scores": {
                    "quality_score": 4.0
                }
            }
        ]
    }
    settings = MagicMock()

    decision, reason = decide(run_summary, settings)
    assert decision == ReleaseDecision.SHIP
    assert reason == "All checks passed."

def test_aggregate_run_scores():
    run_summary = {
        "results": [
            {
                "scores": {
                    "compliance_score": 1.0,
                    "quality_score": 5.0,
                    "hallucination_score": 0.0,
                    "tool_accuracy": 1.0
                }
            },
            {
                "scores": {
                    "compliance_score": 0.0,
                    "quality_score": 3.0,
                    "hallucination_score": 0.2,
                    "tool_accuracy": 0.8
                }
            }
        ]
    }

    aggregated = _aggregate_run_scores(run_summary)
    assert aggregated["compliance_score"] == 0.5
    assert aggregated["quality_score"] == 4.0
    assert aggregated["hallucination_score"] == pytest.approx(0.1)
    assert aggregated["tool_accuracy"] == 0.9

def test_aggregate_run_scores_empty():
    run_summary = {"results": []}
    assert _aggregate_run_scores(run_summary) == {}


@patch('ci.gate.load_baseline')
def test_decide_empty_run_with_baseline_ships(mock_load_baseline):
    mock_load_baseline.return_value = {
        "compliance_score": 1.0,
        "quality_score": 4.0,
    }
    settings = MagicMock()
    settings.regression_tolerance = 0.2

    decision, reason = decide({"results": []}, settings)
    assert decision == ReleaseDecision.SHIP
    assert reason == "All checks passed."


def test_decide_missing_scenario_id_fallback():
    run_summary = {
        "results": [
            {"failure_tags": ["hallucinated_quote"]}
        ]
    }
    settings = MagicMock()
    decision, reason = decide(run_summary, settings)
    assert decision == ReleaseDecision.BLOCK
    assert "unknown" in reason


def test_run_scenarios_persists_release_decision(tmp_path):
    import json
    from pathlib import Path
    from harness import run as harness_run

    fake_result = MagicMock()
    fake_result.scenario_id = "s1"
    fake_result.passed = False
    fake_result.failure_tags = ["missed_disclosure"]
    fake_result.error = None
    fake_result.scores = {"compliance_score": 0.0, "hallucination_score": 1.0, "quality_score": 4.0, "tool_accuracy": 1.0}
    fake_result.turns = []

    fake_scenario = MagicMock()
    fake_scenario.id = "s1"

    fake_settings = MagicMock()
    fake_settings.mock_llm = True
    fake_settings.use_audio_pipeline = False
    fake_settings.regression_tolerance = 0.2

    with patch("config.settings.get_settings", return_value=fake_settings), \
         patch("harness.providers.build_llm_provider", return_value=MagicMock()), \
         patch("harness.loader.ScenarioLoader") as mock_loader_cls, \
         patch("harness.runner.CallRunner") as mock_runner_cls, \
         patch("scoring.aggregator.aggregate"):
        mock_loader_cls.return_value.load.return_value = fake_scenario
        mock_runner_cls.return_value.run.return_value = fake_result

        harness_run._run_scenarios([Path("dummy.yaml")], tmp_path)

    out_files = list(tmp_path.glob("run-*.json"))
    assert len(out_files) == 1
    data = json.loads(out_files[0].read_text())
    assert data["release_decision"] == ReleaseDecision.BLOCK.value
    assert "Compliance violation" in data["decision_reason"]


def test_baseline_save_load_priority_and_delta(tmp_path):
    import json
    import os
    import time
    from ci import baseline as bl

    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"quality_score": 4.0, "compliance_score": 1.0}))

    with patch.object(bl, "_BASELINES_DIR", tmp_path), patch.object(bl, "_SEED_PATH", seed):
        # Falls back to seed when no commit baseline exists
        assert bl.load_baseline()["quality_score"] == 4.0

        # Saved commit baseline overrides seed.json
        old_path = bl.save_baseline({"quality_score": 4.2, "compliance_score": 1.0}, commit_sha="aaa111")
        new_path = bl.save_baseline({"quality_score": 4.6, "compliance_score": 1.0}, commit_sha="bbb222")
        now = time.time()
        os.utime(old_path, (now - 60, now - 60))
        os.utime(new_path, (now, now))

        loaded = bl.load_baseline()
        assert loaded["quality_score"] == 4.6

        deltas = bl.regression_delta(
            {"compliance_score": 0.9, "hallucination_score": 1.0, "quality_score": 4.3, "tool_accuracy": 0.95},
            {"compliance_score": 1.0, "hallucination_score": 1.0, "quality_score": 4.6, "tool_accuracy": 0.90},
        )
        assert deltas == {
            "compliance_score": -0.1,
            "hallucination_score": 0.0,
            "quality_score": -0.3,
            "tool_accuracy": 0.05,
        }


def test_baseline_load_empty_when_no_files(tmp_path):
    from ci import baseline as bl

    with patch.object(bl, "_BASELINES_DIR", tmp_path), patch.object(bl, "_SEED_PATH", tmp_path / "seed.json"):
        assert bl.load_baseline() == {}


@pytest.mark.parametrize("tags, quality, fail_on, expected_code", [
    (["compliance_violation"], 4.0, "block", 1),
    (["compliance_violation"], 4.0, "warn", 1),
    ([], 3.0, "block", 0),
    ([], 3.0, "warn", 1),
    ([], 3.0, "any", 1),
    ([], 4.0, "warn", 0),
    ([], 4.0, "any", 0),
])
def test_gate_main_exit_codes(tmp_path, monkeypatch, tags, quality, fail_on, expected_code):
    import json
    from ci import gate

    run_file = tmp_path / "run-abc.json"
    run_file.write_text(json.dumps({
        "run_id": "abc",
        "results": [{
            "scenario_id": "s1",
            "failure_tags": tags,
            "scores": {"compliance_score": 1.0, "hallucination_score": 1.0, "quality_score": quality, "tool_accuracy": 1.0},
        }],
    }))

    settings = MagicMock()
    settings.regression_tolerance = 0.2
    monkeypatch.setattr(
        "sys.argv",
        ["ci.gate", "--run-id", "abc", "--fail-on", fail_on, "--results-dir", str(tmp_path)],
    )

    with patch("config.settings.get_settings", return_value=settings), \
         patch("ci.gate.load_baseline", return_value={"quality_score": 4.0}):
        with pytest.raises(SystemExit) as exc:
            gate.main()

    assert exc.value.code == expected_code


def test_gate_main_missing_result_exits_1(tmp_path, monkeypatch):
    from ci import gate

    monkeypatch.setattr(
        "sys.argv",
        ["ci.gate", "--run-id", "missing", "--results-dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as exc:
        gate.main()
    assert exc.value.code == 1
