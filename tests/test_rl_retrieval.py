from types import SimpleNamespace

import numpy as np
import pytest

from sql_agent_rl.rl.flywheel import retrieval


def test_sql_skeleton_drops_names_and_constants_but_keeps_operators():
    left = "SELECT t.name FROM pupils t WHERE t.id = 3 ORDER BY t.name DESC"
    right = "SELECT p.title FROM papers p WHERE p.code = 4 ORDER BY p.title DESC"
    assert retrieval.skeleton_text(left) == retrieval.skeleton_text(right)
    assert retrieval.skeleton_text(left) != retrieval.skeleton_text(right.replace("DESC", "ASC"))


@pytest.mark.integration
@pytest.mark.mock
def test_faiss_filters_ineligible_candidates_and_ranks_by_cosine(monkeypatch):
    pytest.importorskip("faiss")
    tasks = {key: SimpleNamespace(gold_sql=sql) for key, sql in zip(
        ("a", "b", "c", "d"), ("SELECT id FROM table_name", "SELECT DISTINCT id FROM table_name",
                            "SELECT COUNT(id) FROM table_name", "SELECT id FROM table_name ORDER BY id"), strict=True)}
    monkeypatch.setattr(retrieval, "encode_skeletons", lambda *_: np.asarray(
        [[1, 0], [0.8, 0.6], [0, 1], [0.6, 0.8]], dtype=np.float32,
    ))
    index = retrieval.SkeletonIndex(tasks, "unused", batch_size=1, max_length=4, device="cpu")
    assert index.rank("a", {"d", "c"}) == ["d", "c"]
    assert index.rank("a", {"b", "c", "d"}, min_score=0.7) == ["b"]
    assert index.rank("a", {"b", "c", "d"}, min_score=0.9) == []
    assert index.rank_with_scores("a", {"b"})[0][1] == pytest.approx(0.8)


@pytest.mark.integration
@pytest.mark.mock
def test_deduplicated_persistent_cache_and_incremental_encoding(monkeypatch, tmp_path):
    pytest.importorskip("faiss")
    from contextlib import contextmanager

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    cache = tmp_path / "cache" / "vectors.sqlite3"
    calls, events = [], []

    def encode(text, *args):
        calls.append(list(text))
        return np.asarray([[1.0, 0.0] if "WHERE" in item else [0.0, 1.0]
                           for item in text], dtype=np.float32)

    @contextmanager
    def context():
        events.append("sleep")
        try:
            yield
        finally:
            events.append("wake")

    monkeypatch.setattr(retrieval, "encode_skeletons", encode)
    tasks = {
        "a": SimpleNamespace(gold_sql="SELECT name FROM pupils WHERE id = 1"),
        "b": SimpleNamespace(gold_sql="SELECT title FROM books WHERE code = 2"),
    }

    def build(pool, length=2048):
        return retrieval.SkeletonIndex(pool, str(model), batch_size=4, max_length=length,
                                       device="cpu", cache_path=cache, encoding_context=context)

    first = build(tasks)
    assert first.stats["unique_skeletons"] == first.stats["encoded_skeletons"] == 1
    assert len(calls) == 1 and len(calls[0]) == 1
    assert first.rank("a", {"b"}, min_score=0.9) == ["b"]
    second = build(tasks)
    assert second.stats["encoded_skeletons"] == 0 and events == ["sleep", "wake"]
    np.testing.assert_array_equal(first.vectors, second.vectors)
    tasks["c"] = SimpleNamespace(gold_sql="SELECT COUNT(id) FROM pupils")
    third = build(tasks)
    assert third.stats["cached_skeletons"] == 1 and third.stats["encoded_skeletons"] == 1
    assert len(calls) == 2 and len(calls[1]) == 1
    assert third.rank("a", {"b", "c"}, min_score=0.9) == ["b"]
    tasks["d"] = SimpleNamespace(gold_sql="SELECT name FROM pupils WHERE id = 4")
    assert build(tasks).stats["encoded_skeletons"] == 0
    assert build(tasks, length=1024).stats["encoded_skeletons"] == 2
    (model / "config.json").write_text('{"changed": true}')
    assert build(tasks).stats["encoded_skeletons"] == 2
    assert len(calls) == 4 and events == ["sleep", "wake"] * 4
