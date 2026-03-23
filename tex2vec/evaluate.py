from __future__ import annotations

import numpy as np

from .model import Word2VecModel


# ---------------------------------------------------------------------------
# cosine similarity helpers
# ---------------------------------------------------------------------------

def _normalise(W: np.ndarray) -> np.ndarray:
    """Return L2-normalised copy of W (row-wise)."""
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)  # avoid div-by-zero for zero rows
    return W / norms


def nearest_neighbours(
    query: str,
    model: Word2VecModel,
    word_to_idx: dict,
    idx_to_word: list[str],
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """
    Return the top_n most similar words to query by cosine similarity.

    Returns a list of (word, similarity) tuples, sorted descending.
    Returns an empty list if the query word is not in the vocabulary.
    """
    idx = word_to_idx.get(query)
    if idx is None:
        print(f"'{query}' not in vocabulary")
        return []

    W_norm = _normalise(model.W)
    scores = W_norm @ W_norm[idx]      # cosine similarity to all words
    scores[idx] = -1.0                 # exclude the query itself

    top_indices = np.argpartition(scores, -top_n)[-top_n:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    return [(idx_to_word[i], float(scores[i])) for i in top_indices]


# ---------------------------------------------------------------------------
# pretty printing
# ---------------------------------------------------------------------------

def print_neighbours(
    query: str,
    model: Word2VecModel,
    word_to_idx: dict,
    idx_to_word: list[str],
    top_n: int = 10,
) -> None:
    results = nearest_neighbours(query, model, word_to_idx, idx_to_word, top_n)
    if not results:
        return
    print(f"\nNearest neighbours of '{query}':")
    for word, score in results:
        print(f"  {word:<20} {score:.4f}")
