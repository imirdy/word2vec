from collections import Counter


class Corpus:
    """Loads a text file, builds a vocabulary, and tokenizes the corpus."""

    def __init__(self, path: str, min_count: int):
        self.path = path
        self.min_count = min_count

        self.freq: Counter = Counter()
        self.word_to_idx: dict[str, int] = {}
        self.idx_to_word: list[str] = []
        self.tokens: list[int] = []

        self._load()

    @property
    def vocab_size(self) -> int:
        return len(self.idx_to_word)

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)


    def _load(self) -> None:
        with open(self.path, 'r') as f:
            raw_words = [w.lower() for w in f.read().split() if w.isalpha()]

        self.freq = Counter(raw_words)

        # keep only words that appear at least min_count times,
        # sort for deterministic index assignment
        self.idx_to_word = sorted(
            w for w, cnt in self.freq.items() if cnt >= self.min_count
        )
        self.word_to_idx = {w: i for i, w in enumerate(self.idx_to_word)}

        # map words to integers, drop infrequent words
        self.tokens = [
            self.word_to_idx[w] for w in raw_words if w in self.word_to_idx
        ]

    def __repr__(self) -> str:
        return (
            f"Corpus(vocab_size={self.vocab_size:,}, "
            f"n_tokens={self.n_tokens:,}, "
            f"min_count={self.min_count})"
        )
