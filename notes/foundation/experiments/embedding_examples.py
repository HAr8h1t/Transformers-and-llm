"""
Embedding Examples: Cosine Similarity, PyTorch nn.Embedding, and Sentence Embeddings

The default cosine similarity demo uses pure Python (zero extra libraries).

Usage:
    python3 embedding_examples.py             # Pure Python cosine similarity
    python3 embedding_examples.py --torch     # Requires: pip install torch
    python3 embedding_examples.py --sentence  # Requires: pip install sentence-transformers
"""

import math
import sys


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two numeric vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def run_cosine_demo() -> None:
    # Toy 3D embeddings representing features: [animal, pet, fruit]
    embeddings = {
        "cat": [0.95, 0.90, 0.05],
        "dog": [0.92, 0.95, 0.04],
        "banana": [0.02, 0.05, 0.98],
    }

    print("=== Cosine Similarity (Toy 3D Embeddings) ===")
    print("cat vs dog   :", round(cosine_similarity(embeddings["cat"], embeddings["dog"]), 3))
    print("cat vs banana:", round(cosine_similarity(embeddings["cat"], embeddings["banana"]), 3))
    print()


def run_torch_demo() -> None:
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("torch not installed. Run: pip install torch")
        return

    vocab_size = 1000
    embedding_dim = 64
    embedding_layer = nn.Embedding(vocab_size, embedding_dim)

    token_ids = torch.tensor([12, 405, 7])
    vectors = embedding_layer(token_ids)

    print("=== PyTorch nn.Embedding Lookup ===")
    print("Input IDs shape :", token_ids.shape)
    print("Embeddings shape:", vectors.shape)
    print()


def run_sentence_demo() -> None:
    try:
        from sentence_transformers import SentenceTransformer, util
    except ImportError:
        print("sentence-transformers not installed. Run: pip install sentence-transformers")
        return

    model = SentenceTransformer("all-MiniLM-L6-v2")
    sentences = [
        "Transformers use self-attention to process text.",
        "LLMs rely on attention layers to understand language.",
        "I baked a chocolate cake yesterday.",
    ]
    query = "How do modern language models process sentences?"

    sentence_vecs = model.encode(sentences, convert_to_tensor=True)
    query_vec = model.encode(query, convert_to_tensor=True)
    scores = util.cos_sim(query_vec, sentence_vecs)[0]

    print("=== Sentence-BERT Semantic Search ===")
    for text, score in zip(sentences, scores):
        print(f"  {score.item():.3f} | {text}")
    print()


if __name__ == "__main__":
    run_cosine_demo()
    if "--torch" in sys.argv:
        run_torch_demo()
    if "--sentence" in sys.argv:
        run_sentence_demo()
