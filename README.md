# Transformers and Large Language Models (LLMs) — Seminar Notes

This repository documents my step-by-step learning on **Large Language Models (LLMs)** and the **Transformer** architecture for my seminar presentation.

Notes live in clean Markdown files (no code clutter), and runnable **terminal-only Python scripts** live inside `experiments/`.

---

## Big Picture: How Text Flows Through an LLM

```text
Raw Text  ──►  Tokenization  ──►  Token IDs  ──►  Embeddings (+ Position)  ──►  Transformer Blocks  ──►  Next Token Prediction
"player"       ["play", "er"]     [19, 20]        Dense Vectors (ℝ^d)         Self-Attention + FFN      " runs"
```

```mermaid
flowchart LR
    A[Raw Text] --> B[Tokenization]
    B --> C[Token IDs]
    C --> D[Embeddings + Position]
    D --> E[Transformer Layers]
    E --> F[Next Token Output]
```

---

## Repository Structure

```text
.
├── README.md
├── notes/
│   └── foundation/
│       ├── introduction-to-llm.md       # What LLMs & Transformers are, types, training stages
│       ├── tokenization.md              # Text → tokens → IDs, types & subword methods (BPE, WordPiece, Unigram)
│       ├── embedding.md                 # Sparse vs. dense vectors, Word2Vec, GloVe, contextual embeddings
│       └── experiments/                 # Terminal-only Python scripts for the notes above
│           ├── intro_next_token.py      # Bigram next-token predictor + optional GPT-2 demo
│           ├── tokenizer.py             # From-scratch interactive BPE tokenizer (play + er)
│           ├── tokenization_libraries.py# Optional tiktoken & Hugging Face tokenizer examples
│           └── embedding_examples.py    # Cosine similarity + optional PyTorch / Sentence-BERT demos
└── references/
    └── resources.md                     # Papers, courses, visual guides, and libraries used in these notes
```

---

## Notes Index

### Foundation

| # | Topic | Notes | Experiment Script |
|---|-------|-------|-------------------|
| 1 | Introduction to LLMs | [introduction-to-llm.md](notes/foundation/introduction-to-llm.md) | [intro_next_token.py](notes/foundation/experiments/intro_next_token.py) |
| 2 | Tokenization | [tokenization.md](notes/foundation/tokenization.md) | [tokenizer.py](notes/foundation/experiments/tokenizer.py) · [tokenization_libraries.py](notes/foundation/experiments/tokenization_libraries.py) |
| 3 | Embeddings | [embedding.md](notes/foundation/embedding.md) | [embedding_examples.py](notes/foundation/experiments/embedding_examples.py) |

### References

- [references/resources.md](references/resources.md) — Verified papers, courses, visual guides, and official documentation referenced across these notes.

---

## Quick Start (Terminal Experiments)

```bash
python3 notes/foundation/experiments/intro_next_token.py
python3 notes/foundation/experiments/tokenizer.py          # Interactive BPE tokenizer
python3 notes/foundation/experiments/tokenizer.py --demo   # Quick sample output
python3 notes/foundation/experiments/embedding_examples.py
```

---

## Planned Next Topics

As I continue preparing for the seminar, upcoming notes will cover:

- Positional Encoding (Sinusoidal, Learned, RoPE)
- Self-Attention and Multi-Head Attention
- Full Transformer Architecture (Residuals, LayerNorm, Feed-Forward Networks)
- Pre-training, Fine-tuning (LoRA / QLoRA), and Alignment
- Inference & Decoding (Temperature, Top-k, Top-p, KV Cache)
- Retrieval-Augmented Generation (RAG)