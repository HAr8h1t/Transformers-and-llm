# Embeddings

> **Previous:** [Tokenization](tokenization.md) · **Index:** [README](../../README.md) · **Experiments:** [embedding_examples.py](experiments/embedding_examples.py) · **Sources:** [References](../../references/resources.md)

---

## 1. What is an Embedding?

After [tokenization](tokenization.md), we have integer **token IDs** (for example: `cat = 102`, `dog = 847`, `banana = 5190`).

However, integer IDs are arbitrary — `cat` is not "less than" `dog`, and ID `847` does not tell the model that a dog is similar to a cat.

An **embedding** converts each token ID (or sentence) into a **dense list of real numbers (a vector)** such that items with similar meanings sit **close together** in vector space.

```text
Token: "cat"     ──►  [ 0.72,  0.15, -0.44, ... ]   (e.g. 768 numbers)
Token: "dog"     ──►  [ 0.69,  0.18, -0.41, ... ]   (very close to "cat")
Token: "banana"  ──►  [-0.51,  0.88,  0.23, ... ]   (far from "cat" and "dog")
```

### Intuitive Vector Space Diagram

Imagine squeezing thousands of dimensions down to 2D:

```text
          ▲
   "king" ●          ● "queen"
          │          │
          │          │        (similar semantic direction: gender & royalty)
          │          │
    "man" ●          ● "woman"
          │
          │                           ● "apple"
          │                             ● "banana"
          └───────────────────────────────────────►
```

A famous classic intuition from Word2Vec:
```text
vector("king") - vector("man") + vector("woman")  ≈  vector("queen")
```

---

## 2. How Token IDs Become Embeddings

Inside an LLM, there is a trainable lookup table called the **embedding matrix** of shape `(vocab_size × embedding_dim)`.

```mermaid
flowchart LR
    A["Token ID<br/>e.g. 42"] --> B["Embedding Matrix<br/>(vocab_size × d_model)"]
    B --> C["Token Embedding<br/>vector of length d_model"]
    C --> D["+ Positional Embedding<br/>(where the token sits)"]
    D --> E["Input to Transformer"]
```

Because Transformers read all tokens in parallel (not one by one like RNNs), they add a **Positional Embedding** so the model knows `"dog bit man"` is different from `"man bit dog"`.

---

## 3. Types of Embeddings & Representation Methods

Representing text as numbers evolved through several stages:

### A. Sparse Representations (Early Methods)
1. **One-Hot Encoding:** Every word gets a vector the size of the entire vocabulary with a single `1` and all other entries `0`.
   ```text
   Vocabulary: ["cat", "dog", "apple"]
   "cat"   → [1, 0, 0]
   "dog"   → [0, 1, 0]
   "apple" → [0, 0, 1]
   ```
   - *Problem:* Huge wasted space and **zero similarity info** (every pair of words is equally distant).

2. **Bag of Words (BoW) / TF-IDF:** Counts how often words appear in a document (TF-IDF reduces the weight of very common words like `"the"`).
   - *Problem:* Ignores word order and deep meaning.

### B. Static Word Embeddings (Dense, One Vector per Word)
Every word gets a compact, learned vector — **fixed** regardless of context.

- **Word2Vec (Mikolov et al., 2013):** Learns vectors with a shallow neural network using two training methods:
  - **CBOW (Continuous Bag of Words):** Predict the *target word* from surrounding context words.
  - **Skip-gram:** Predict the *surrounding context words* from a single target word.
- **GloVe (Pennington et al., 2014):** Learns vectors from global word-to-word **co-occurrence statistics** across the whole corpus.
- **FastText:** Extends Word2Vec by building word vectors from **character n-grams** (handles typos and rare words better).

*Main limitation of static embeddings:* `"bank"` gets the **exact same vector** in *"river bank"* and *"bank account"*.

### C. Contextual Embeddings (Transformers)
- **Used by:** BERT, RoBERTa, GPT, Llama
- **Core Idea:** A word's vector changes **dynamically based on its surrounding sentence**.
  ```text
  "I sat by the river bank."       → vector for "bank" leans toward nature / water
  "I deposited money at the bank." → vector for "bank" leans toward finance / money
  ```

### D. Sentence & Document Embeddings
- **Used by:** Sentence-BERT (`all-MiniLM-L6-v2`), BGE, E5, OpenAI embedding models
- **Core Idea:** Encodes an **entire sentence or paragraph** into one fixed-size vector.
- Widely used for **semantic search**, **clustering**, **recommendation**, and **RAG (Retrieval-Augmented Generation)**.

### Comparison Summary

| Type | Examples | Vector Size | Handles Context? | Main Use Case |
|------|----------|-------------|------------------|---------------|
| **Sparse** | One-Hot, BoW, TF-IDF | Very large (vocab size) | No | Simple keyword baselines |
| **Static Dense** | Word2Vec, GloVe, FastText | Small (50–300) | No | Classic NLP & similarity |
| **Contextual** | BERT, GPT hidden states | Medium–Large (768–4096+) | **Yes** | Core LLM representation |
| **Sentence / Text** | Sentence-BERT, E5 | Medium (384–3072) | **Yes** | Semantic search & RAG |

---

## 4. Measuring Similarity: Cosine Similarity

To check how similar two embeddings are, we usually measure the **angle** between them using **cosine similarity**:

```text
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

```text
   Same direction (θ = 0°)   →   score =  1.0   (very similar meaning)
   Perpendicular  (θ = 90°)  →   score =  0.0   (unrelated)
   Opposite       (θ = 180°) →   score = -1.0   (opposite)
```

---

## 5. Hands-On Terminal Experiment

All Python code has been moved to [`experiments/`](experiments/):

- [`experiments/embedding_examples.py`](experiments/embedding_examples.py) — Demonstrates cosine similarity in pure Python, plus optional flags for PyTorch `nn.Embedding` (`--torch`) and Sentence-BERT semantic search (`--sentence`).

Run it in the terminal:

```bash
# Pure Python cosine similarity demo (no extra packages needed)
python3 notes/foundation/experiments/embedding_examples.py

# Optional PyTorch embedding lookup (requires: pip install torch)
python3 notes/foundation/experiments/embedding_examples.py --torch

# Optional Sentence-BERT semantic search (requires: pip install sentence-transformers)
python3 notes/foundation/experiments/embedding_examples.py --sentence
```

Sample pure-Python output:

```text
=== Cosine Similarity (Toy 3D Embeddings) ===
cat vs dog   : 0.999
cat vs banana: 0.088
```

---

## 6. Key Takeaways

- Integer token IDs carry no meaning; **embeddings** map them into dense vectors where **similar meaning = closer distance**.
- Representations evolved from **sparse** (One-Hot, TF-IDF) → **static dense** (Word2Vec, GloVe) → **contextual** (BERT, GPT) → **sentence embeddings** (Sentence-BERT).
- Transformers add **positional embeddings** so token order is preserved.
- **Cosine similarity** is the standard way to measure how closely two embeddings match.
