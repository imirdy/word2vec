from __future__ import annotations

from pathlib import Path

import numpy as np


class Word2VecModel:
    """
    Holds the two embedding matrices W and W_prime, and handles
    serialisation to / from disk.

    W        (vocab_size × vector_dim), the input embeddings (the result)
    W_prime  (vocab_size × vector_dim), output embeddings (discarded after training)
    """

    def __init__(self, vocab_size: int, vector_dim: int):
        self.vocab_size = vocab_size
        self.vector_dim = vector_dim

        # small random values as start matrix
        self.W: np.ndarray = np.random.uniform(
            low = -0.5 / vector_dim,
            high = 0.5 / vector_dim,
            size = (vocab_size, vector_dim),
        ).astype(np.float32)

        # output embeddings start at zero
        self.W_prime: np.ndarray = np.zeros(
            (vocab_size, vector_dim), dtype=np.float32
        )


    # serialisation

    def save(self, path: str | Path, idx_to_word: list[str]) -> None:
        """
        Save model weights and vocabulary to a compressed .npz file.

        The vocabulary is stored as a single newline-joined string so it
        survives the numpy serialisation round-trip without dtype issues.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            W=self.W,
            W_prime=self.W_prime,
            vocab=np.array("\n".join(idx_to_word)),
        )
        print(f"model saved to {path}")

    @classmethod
    def load(cls, path: str | Path) -> tuple[Word2VecModel, list[str]]:
        """
        Load a saved model.

        Returns:
            model           Word2VecModel with W and W_prime restored
            idx_to_word     vocabulary list in index order
        """
        path = Path(path)
        data = np.load(path, allow_pickle=True)

        idx_to_word = str(data["vocab"]).split("\n")
        vocab_size = len(idx_to_word)
        vector_dim = data["W"].shape[1]

        model = cls.__new__(cls)
        model.vocab_size = vocab_size
        model.vector_dim = vector_dim
        model.W = data["W"]
        model.W_prime = data["W_prime"]

        print(f"model loaded from {path} ({vocab_size:,} words, dim={vector_dim})")
        return model, idx_to_word

    def get_vector(self, word: str, word_to_idx: dict) -> np.ndarray | None:
        idx = word_to_idx.get(word)
        if idx is None:
            return None
        return self.W[idx]

    def __repr__(self) -> str:
        return (
            f"Word2VecModel(vocab_size={self.vocab_size:,}, "
            f"vector_dim={self.vector_dim})"
        )
