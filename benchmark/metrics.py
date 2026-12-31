"""Pure metric functions for the retrieval benchmark (no models, unit-tested)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def normalise(text: str) -> str:
    """Collapse whitespace so line breaks never decide whether evidence matches."""
    return " ".join(text.split())


def is_relevant(chunk_text: str, evidence: Sequence[str]) -> bool:
    """A chunk is relevant if it contains any accepted evidence passage in full."""
    chunk = normalise(chunk_text)
    return any(normalise(e) in chunk for e in evidence)


def first_relevant_rank(ranked: Sequence[int], relevant: set) -> Optional[int]:
    """1-based rank of the first relevant chunk, or None if it was not retrieved."""
    for rank, idx in enumerate(ranked, start=1):
        if idx in relevant:
            return rank
    return None


def recall_at_k(ranks: Sequence[Optional[int]], k: int) -> float:
    """Share of questions whose answer appears in the top k.

    Every question asks for one fact, so this is recall@k at question level
    (also called hit rate@k).
    """
    return float(np.mean([r is not None and r <= k for r in ranks]))


def reciprocal_ranks(ranks: Sequence[Optional[int]], k: int = 10) -> np.ndarray:
    return np.array([1.0 / r if r is not None and r <= k else 0.0 for r in ranks])


def mrr_at_k(ranks: Sequence[Optional[int]], k: int = 10) -> float:
    return float(reciprocal_ranks(ranks, k).mean())


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, resamples: int = 10_000, seed: int = 0
) -> Tuple[float, float, float]:
    """Mean of (a - b) with a 95% interval, resampling questions.

    If the interval includes 0, this question set cannot separate the two systems.
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(resamples, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def summarise(ranks: Sequence[Optional[int]]) -> Dict[str, float]:
    return {
        "recall@1": recall_at_k(ranks, 1),
        "recall@3": recall_at_k(ranks, 3),
        "recall@5": recall_at_k(ranks, 5),
        "recall@10": recall_at_k(ranks, 10),
        "mrr@10": mrr_at_k(ranks, 10),
    }


def markdown_table(header: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)
