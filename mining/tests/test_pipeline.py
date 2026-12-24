import json
from unittest.mock import Mock, patch

from mining.detector import detect_failures
from mining.ingest import ingest_file
from mining.models import ProductionCall, ProductionTurn


def _make_call(call_id="c1", turns=None):
    return ProductionCall(
        call_id=call_id,
        turns=turns
        or [
            ProductionTurn(speaker="caller", text="Can I speak to a human please?"),
            ProductionTurn(speaker="agent", text="Your premium is $10/month guaranteed."),
        ],
    )


def test_detect_failures_returns_none_when_clean():
    llm = Mock()
    llm.complete.side_effect = [
        json.dumps({"hallucinations": [], "confidence": 0.95}),
        json.dumps({"score": 4.5, "issues": []}),
    ]
    call = _make_call(
        turns=[
            ProductionTurn(speaker="caller", text="Check my policy."),
            ProductionTurn(
                speaker="agent",
                text="Checked!",
                tool_calls=[{"name": "route_to_agent", "args": {"reason": "request"}}],
            ),
        ]
    )
    assert detect_failures(call, llm) is None


def test_detect_failures_tags_hallucination_quality_and_missed_routing():
    llm = Mock()
    llm.complete.side_effect = [
        json.dumps({"hallucinations": ["$10/month guaranteed"], "confidence": 0.9}),
        json.dumps({"score": 2.5, "issues": ["Rude"]}),
    ]
    event = detect_failures(_make_call(call_id="bad-1"), llm)

    assert event is not None
    assert event.call_id == "bad-1"
    assert event.failure_tags == ["hallucinated_quote", "poor_quality", "missed_routing"]


def test_detect_failures_respects_route_to_agent_even_when_agent_mentioned():
    llm = Mock()
    llm.complete.side_effect = [
        json.dumps({"hallucinations": [], "confidence": 0.9}),
        json.dumps({"score": 4.0, "issues": []}),
    ]
    call = _make_call(
        turns=[
            ProductionTurn(speaker="caller", text="Transfer me to a representative."),
            ProductionTurn(
                speaker="agent",
                text="Transferring you now.",
                tool_calls=[{"name": "route_to_agent", "args": {"reason": "user request"}}],
            ),
        ]
    )
    assert detect_failures(call, llm) is None


def test_ingest_file_handles_invalid_duplicate_and_novel(tmp_path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken")
    ingest_file(bad_json, Mock(), Mock())  # should log and return without raising

    empty_results = tmp_path / "empty.json"
    empty_results.write_text(json.dumps({"run_id": "r0", "results": []}))
    ingest_file(empty_results, Mock(), Mock())

    log_file = tmp_path / "prod.json"
    log_file.write_text(json.dumps({
        "run_id": "prod1",
        "results": [
            {
                "scenario_id": "dup",
                "turns": [{"speaker": "caller", "text": "Need quote", "tool_calls": []}],
            },
            {
                "scenario_id": "novel",
                "turns": [{"speaker": "caller", "text": "Need human agent", "tool_calls": []}],
            },
        ],
    }))

    vector_db = Mock()
    vector_db.is_duplicate.side_effect = [True, False]

    with patch("mining.ingest.detect_failures") as mock_detect, \
         patch("mining.ingest.generate_scenario") as mock_gen:
        mock_detect.side_effect = [
            Mock(call_id="prod1-dup", failure_tags=["poor_quality"]),
            Mock(call_id="prod1-novel", failure_tags=["missed_routing"]),
        ]
        ingest_file(log_file, Mock(), vector_db)

    assert vector_db.is_duplicate.call_count == 2
    mock_gen.assert_called_once()
    assert mock_gen.call_args.args[0].call_id == "prod1-novel"
