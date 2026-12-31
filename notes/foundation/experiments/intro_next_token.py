"""
Introduction to LLMs: Next-Token Prediction Examples

1. Pure-Python bigram next-token predictor (runs with no extra libraries).
2. Optional Hugging Face GPT-2 generation example (requires transformers + torch).

Usage:
    python3 intro_next_token.py
    python3 intro_next_token.py --hf
"""

from collections import Counter, defaultdict
import sys


CORPUS = [
    "transformers learn language",
    "transformers use attention",
    "llms predict the next token",
    "llms learn from text",
]


def run_bigram_demo() -> None:
    """Count word-to-word transitions to demonstrate next-token probabilities."""
    transitions: dict[str, Counter[str]] = defaultdict(Counter)
    for sentence in CORPUS:
        words = sentence.split()
        for current_word, next_word in zip(words, words[1:]):
            transitions[current_word][next_word] += 1

    def predict_next(word: str) -> list[tuple[str, float]]:
        counts = transitions.get(word, {})
        total = sum(counts.values())
        if total == 0:
            return []
        return [(w, round(c / total, 2)) for w, c in counts.most_common()]

    print("=== Conceptual Next-Token Predictor (Bigram) ===")
    print("After 'transformers' ->", predict_next("transformers"))
    print("After 'llms'         ->", predict_next("llms"))
    print("After 'learn'        ->", predict_next("learn"))


def run_huggingface_demo() -> None:
    """Run a real pre-trained decoder-only LLM (GPT-2)."""
    try:
        from transformers import pipeline
    except ImportError:
        print("Install optional deps first: pip install transformers torch")
        return

    generator = pipeline("text-generation", model="gpt2")
    result = generator(
        "A Transformer model is useful because",
        max_new_tokens=20,
        num_return_sequences=1,
    )
    print("\n=== Hugging Face GPT-2 Output ===")
    print(result[0]["generated_text"])


if __name__ == "__main__":
    run_bigram_demo()
    if "--hf" in sys.argv:
        run_huggingface_demo()
