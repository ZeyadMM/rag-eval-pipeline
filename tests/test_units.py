"""Model-free unit tests: no downloads, run in a second."""
import asyncio

import numpy as np
import pytest

from evaluator import softmax_if_logits, split_claims
from main import MockLLMProvider, build_prompt
from rag_engine import ChunkingUtility, HybridSearchEngine, tokenize


# ---- chunking
def test_chunk_overlap_and_coverage():
    text = " ".join(f"w{i}" for i in range(25))
    chunks = ChunkingUtility.chunk_text(text, chunk_size=10, overlap=2)
    assert chunks[0].split()[0] == "w0"
    assert chunks[-1].split()[-1] == "w24"
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]  # overlap is real


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        ChunkingUtility.chunk_text("a b c", chunk_size=5, overlap=5)


def test_chunk_empty_text():
    assert ChunkingUtility.chunk_text("   ") == []


# ---- RRF
def test_rrf_rewards_docs_found_by_multiple_lists():
    a = [(1, 0.9), (2, 0.8)]
    b = [(2, 5.0), (3, 4.0)]
    fused = HybridSearchEngine.reciprocal_rank_fusion([a, b])
    assert fused[0][0] == 2  # appears in both lists


def test_tokenize_keeps_ids():
    assert tokenize("Part-No X9_42!") == ["part", "no", "x9_42"]


# ---- evaluator helpers
def test_split_claims_keeps_decimals_together():
    claims = split_claims("Scores of 0.4 to 0.7 are typical here. Short one.")
    assert claims == ["Scores of 0.4 to 0.7 are typical here."]


def test_softmax_idempotent_on_probabilities():
    p = np.array([[0.2, 0.3, 0.5]])
    assert np.allclose(softmax_if_logits(p), p)


def test_softmax_converts_logits():
    out = softmax_if_logits(np.array([[2.0, -1.0, 0.5]]))
    assert np.isclose(out.sum(), 1.0) and out.argmax() == 0


# ---- mock LLM must key off the QUESTION only, not the context
def test_mock_ignores_context_keywords():
    ctx = [{"title": "t", "text": "hybrid bm25 hybrid bm25"}]
    prompt = build_prompt("What reduces latency?", ctx)
    out = asyncio.run(_collect(MockLLMProvider(token_delay_s=0).generate_stream(prompt)))
    assert "Sub-second latency" in out


async def _collect(agen):
    return "".join([t async for t in agen])
