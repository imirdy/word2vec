import numpy as np

from .corpus import Corpus
from .model import Word2VecModel
from .sampler import RandomNegativeSampler


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def train(
    model: Word2VecModel,
    corpus: Corpus,
    epochs: int,
    window_size: int,
    num_negatives: int,
    learning_rate: float,
) -> Word2VecModel:
    """
    Run the skip-gram with negative-sampling training loop.

    Updates model.W and model.W_prime in-place and returns the model.
    """
    sampler = RandomNegativeSampler(corpus.word_to_idx, corpus.freq)

    tokens = corpus.tokens
    n_tokens = corpus.n_tokens

    # total number of (center, context) pairs across all epochs
    # used for linear learning-rate decay
    total_steps = (
        sum(min(i, window_size) + min(n_tokens - 1 - i, window_size) for i in range(n_tokens))
        * epochs
    )

    step = 0
    lr = learning_rate

    for epoch in range(epochs):
        epoch_loss = 0.0

        for i, center in enumerate(tokens):
            for j in range(max(0, i - window_size), min(n_tokens, i + window_size + 1)):
                if i == j:
                    continue

                target = tokens[j]
                negatives = sampler.sample(num_negatives, exclude=center)

                # forward pass
                h = model.W[center]
                pos_score = h @ model.W_prime[target]
                neg_scores = model.W_prime[negatives] @ h

                pos_sig = sigmoid(pos_score)
                neg_sigs = sigmoid(neg_scores)

                # loss (negative-sampling Binary Cross-Entropy)
                # uses eps to prevent log(0)
                loss = -np.log(pos_sig + 1e-10) - np.sum(np.log(1.0 - neg_sigs + 1e-10))
                epoch_loss += loss

                # backward pass
                grad_h = (pos_sig - 1.0) * model.W_prime[target] + neg_sigs @ model.W_prime[negatives]
                grad_pos = (pos_sig - 1.0) * h
                grad_neg = np.outer(neg_sigs, h)

                # linear learning rate decay
                lr = learning_rate * (1.0 - step / total_steps)

                # Stochastic Gradient Descent updates
                model.W[center] -= lr * grad_h
                model.W_prime[target] -= lr * grad_pos
                model.W_prime[negatives] -= lr * grad_neg

                step += 1

        avg_loss = epoch_loss / max(step, 1)
        print(
            f"epoch {epoch + 1}/{epochs}  "
            f"loss: {avg_loss:.4f}  "
            f"learning rate: {lr:.6f}"
        )

    return model
