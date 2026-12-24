import json
from unittest.mock import MagicMock, patch

import pytest

from mining.dedup import VectorDB, _cosine_similarity
from mining.models import FailureEvent, ProductionCall, ProductionTurn


def _make_failure(call_id: str, text: str = "Hello, I need a quote.") -> FailureEvent:
    call = ProductionCall(call_id=call_id, turns=[ProductionTurn(speaker="caller", text=text)])
    return FailureEvent(call_id=call_id, failure_tags=["missed_disclosure"], call_data=call)


def _mock_llm_returning(vector: list[float]) -> MagicMock:
    llm = MagicMock()
    embedding = MagicMock(values=vector)
    llm._client.models.embed_content.return_value = MagicMock(embeddings=[embedding])
    return llm


@pytest.mark.parametrize("vec_a, vec_b, expected", [
    ([1.0, 0.0], [1.0, 0.0], 1.0),
    ([1.0, 0.0], [0.0, 1.0], 0.0),
    ([1.0, 0.0], [-1.0, 0.0], -1.0),
    ([0.0, 0.0], [1.0, 2.0], 0.0),
])
def test_cosine_similarity(vec_a, vec_b, expected):
    assert _cosine_similarity(vec_a, vec_b) == pytest.approx(expected)


def test_vectordb_init_malformed_json(tmp_path, caplog):
    db_file = tmp_path / "vector_db.json"
    db_file.write_text("invalid json")

    with patch("mining.dedup.DB_PATH", db_file):
        db = VectorDB(llm=MagicMock())

    assert "Failed to load vector DB:" in caplog.text
    assert db._cache == {}


def test_is_duplicate_persists_novel_and_detects_repeat(tmp_path):
    db_file = tmp_path / "vector_db.json"

    with patch("mining.dedup.DB_PATH", db_file):
        db = VectorDB(llm=_mock_llm_returning([1.0, 0.0]))
        assert db.is_duplicate(_make_failure("call-1"), threshold=0.85) is False
        assert json.loads(db_file.read_text()) == {"call-1": [1.0, 0.0]}

        # Reloading from disk detects the near-identical vector as duplicate
        db_reloaded = VectorDB(llm=_mock_llm_returning([0.99, 0.01]))
        assert db_reloaded.is_duplicate(_make_failure("call-2"), threshold=0.85) is True
        assert "call-2" not in json.loads(db_file.read_text())

        # Orthogonal vector is treated as novel and appended
        db_novel = VectorDB(llm=_mock_llm_returning([0.0, 1.0]))
        assert db_novel.is_duplicate(_make_failure("call-3"), threshold=0.85) is False
        assert set(json.loads(db_file.read_text()).keys()) == {"call-1", "call-3"}


def test_is_duplicate_returns_false_on_embedding_error(tmp_path):
    db_file = tmp_path / "vector_db.json"
    llm = MagicMock()
    llm._client.models.embed_content.side_effect = RuntimeError("API error")

    with patch("mining.dedup.DB_PATH", db_file):
        db = VectorDB(llm=llm)
        assert db.is_duplicate(_make_failure("call-err")) is False
    assert not db_file.exists()
