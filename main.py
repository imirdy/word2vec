"""
tex2vec - word2vec in pure NumPy

Usage
-----
Train a model from scratch:
    python main.py --train

Train and save to a custom path:
    python main.py --train --model models/my_model.npz

Load a saved model and run the demo:
    python main.py --evaluate

Load a saved model and run the demo:
    python main.py --evaluate --model models/my_model.npz

Train then immediately evaluate:
    python main.py --train --evaluate
"""

import argparse
from pathlib import Path

import yaml

from tex2vec import Corpus, Word2VecModel, train
from tex2vec import print_neighbours


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="tex2vec: skip-gram word2vec in pure NumPy"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="train a new model",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="load a saved model and run nearest-neighbour / analogy demo",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="path to the .npz model file (default: models/<dataset_stem>.npz)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="path to config.yaml (default: config.yaml)",
    )
    return parser.parse_args()


# helpers
def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def default_model_path(dataset_path: str) -> Path:
    stem = Path(dataset_path).stem
    return Path("models") / f"{stem}.npz"


# train
def run_train(cfg: dict, model_path: Path) -> tuple[Word2VecModel, Corpus]:
    print(f"Loading corpus: {cfg['dataset']}")
    corpus = Corpus(cfg["dataset"], min_count=cfg["word_min_count"])
    print(corpus)

    model = Word2VecModel(
        vocab_size=corpus.vocab_size,
        vector_dim=cfg["word_vector_dimension"],
    )
    print(model)

    train(
        model=model,
        corpus=corpus,
        epochs=cfg["training_loop_iterations"],
        window_size=cfg["window_size"],
        num_negatives=cfg["negative_sample_count"],
        learning_rate=cfg["learning_rate"],
    )

    model.save(model_path, corpus.idx_to_word)
    return model, corpus


# evaluate
def run_evaluate(model: Word2VecModel, idx_to_word: list[str]) -> None:
    word_to_idx = {w: i for i, w in enumerate(idx_to_word)}

    # nearest neighbour probes of some typical wikitex text
    neighbour_probes = ["king", "france", "computer", "music", "war", "university"]
    for word in neighbour_probes:
        print_neighbours(word, model, word_to_idx, idx_to_word, top_n=5)


def main() -> None:
    args = parse_args()

    if not args.train and not args.evaluate:
        print("nothing to do use --train, --evaluate, or both")
        print(__doc__)
        return

    cfg = load_config(args.config)
    model_path = Path(args.model) if args.model else default_model_path(cfg["dataset"])

    model: Word2VecModel | None = None
    idx_to_word: list[str] | None = None

    if args.train:
        model, corpus = run_train(cfg, model_path)
        idx_to_word = corpus.idx_to_word

    if args.evaluate:
        if model is None:
            # load from disk if we did not just train
            model, idx_to_word = Word2VecModel.load(model_path)
        run_evaluate(model, idx_to_word)


if __name__ == "__main__":
    main()
