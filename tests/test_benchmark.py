"""Model-free tests for the retrieval benchmark: metrics, labels and a BM25 run."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmark"))

from metrics import (first_relevant_rank, is_relevant, mrr_at_k, normalise,  # noqa: E402
                     paired_bootstrap, recall_at_k)
from run_benchmark import build_systems, label, load_corpus, load_questions, make_engine  # noqa: E402


# ---- metrics, checked against values worked out by hand
def test_first_relevant_rank():
    assert first_relevant_rank([7, 3, 9], {9, 3}) == 2
    assert first_relevant_rank([7, 3], {1}) is None


def test_recall_and_mrr_by_hand():
    ranks = [1, 4, None, 2]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 3) == 0.5
    assert recall_at_k(ranks, 5) == 0.75
    assert mrr_at_k(ranks) == pytest.approx((1 + 1 / 4 + 0 + 1 / 2) / 4)


def test_mrr_ignores_hits_below_the_cutoff():
    assert mrr_at_k([11], k=10) == 0.0


def test_relevance_ignores_line_breaks():
    assert is_relevant("the answer\n  is here today", ["answer is here"])
    assert not is_relevant("the answer is", ["answer is here"])


def test_bootstrap_separates_real_gaps_from_noise():
    better = np.ones(40)
    worse = np.zeros(40)
    change, low, _ = paired_bootstrap(better, worse)
    assert change == 1.0 and low > 0
    noise = np.array([1.0, -1.0] * 20)
    _, low, high = paired_bootstrap(noise, np.zeros(40))
    assert low < 0 < high


# ---- labels
def test_every_label_is_a_unique_passage_in_its_own_document():
    docs = {d["id"]: normalise(d["text"]) for d in load_corpus()}
    questions = load_questions()
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        for passage in q["evidence"]:
            found_in = [name for name, text in docs.items() if normalise(passage) in text]
            assert found_in == [q["doc"]], (q["id"], passage)
            assert len(passage.split()) <= 30, (q["id"], "longer than the chunk overlap")


@pytest.mark.parametrize("chunk_size", [100, 200, 300])
def test_labels_survive_a_change_of_chunk_size(chunk_size):
    engine = make_engine(True, "", "")
    engine.add_documents(load_corpus(), chunk_size=chunk_size, overlap=30)
    assert all(label(engine, load_questions()))


# ---- one real search, end to end
def test_bm25_finds_an_exact_identifier():
    engine = make_engine(True, "", "")
    engine.add_documents(load_corpus())
    question = next(q for q in load_questions() if "no_cache" in q["question"])
    ranked = build_systems(engine, bm25_only=True)["BM25"](question["question"])
    assert first_relevant_rank(ranked, label(engine, [question])[0]) <= 3
