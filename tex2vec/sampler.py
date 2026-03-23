import numpy as np


class RandomNegativeSampler:
    """
    Draws negative samples according to the smoothed unigram distribution:
    freq(w) ^ power

    Uses a large pre-sampled buffer to speed up the sampling.
    """

    BUFFER_SIZE = 10 ** 6
    POWER = 0.75

    def __init__(self, word_to_idx: dict, freq: dict):
        self.vocab_size = len(word_to_idx)
        self.noise_dist = self._build_noise_distribution(word_to_idx, freq)
        self.buffer: np.ndarray = np.array([], dtype=np.int64)
        self.ptr = 0

    def sample(self, k: int, exclude: int) -> np.ndarray:
        """Return k negative samples that are not equal to exclude."""
        samples: list[int] = []
        while len(samples) < k:
            candidate = self._get()
            if candidate != exclude:
                samples.append(candidate)
        return np.array(samples, dtype=np.int64)


    def _build_noise_distribution(self, word_to_idx: dict, freq: dict) -> np.ndarray:
        freq_array = np.zeros(self.vocab_size)
        for word, idx in word_to_idx.items():
            freq_array[idx] = freq.get(word, 0)
        powered = freq_array ** self.POWER
        return powered / powered.sum()

    def _refill_buffer(self) -> None:
        self.buffer = np.random.choice(
            self.vocab_size, size=self.BUFFER_SIZE, p=self.noise_dist
        )
        self.ptr = 0

    def _get(self) -> int:
        """Pop one element from the buffer, refilling when needed."""
        if self.ptr >= len(self.buffer):
            self._refill_buffer()
        val = self.buffer[self.ptr]
        self.ptr += 1
        return val
