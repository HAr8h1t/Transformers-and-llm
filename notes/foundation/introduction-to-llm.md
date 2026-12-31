# Introduction to LLMs and Transformers

> **Previous:** [README](../../README.md) · **Next:** [Tokenization](tokenization.md) · **Experiments:** [intro_next_token.py](experiments/intro_next_token.py) · **Sources:** [References](../../references/resources.md)

---

## 1. What is a Large Language Model (LLM)?

A **Large Language Model (LLM)** is a deep neural network trained on massive amounts of text to understand, generate, summarize, translate, and reason with human language.

At its core, most modern LLMs do one surprisingly simple task repeatedly: **predict the next token** given all the tokens before it.

```text
Input:  "The capital of France is"
Model:  assigns probabilities to every token in its vocabulary
Output: "Paris" (highest probability)
```

When you ask a question or write a prompt, the LLM generates one token at a time, appends it to the input, and repeats until it produces a stop token.

### Why is it called "Large"?

- **Large Training Data:** Trained on hundreds of billions to trillions of tokens (books, websites, code, articles).
- **Large Parameter Count:** Millions to hundreds of billions of learned numerical weights.
- **Large Compute:** Trained across many GPUs/TPUs in parallel for weeks or months.

---

## 2. Evolution Toward LLMs

Before Transformers arrived in 2017, processing language sequentially was slow and made it hard to remember long-range context.

```mermaid
flowchart LR
    A[Rule-Based Systems<br/>Hand-written rules] --> B[Statistical / N-grams<br/>Word count probabilities]
    B --> C[RNNs & LSTMs<br/>Step-by-step memory]
    C --> D[Transformers 2017<br/>Parallel self-attention]
    D --> E[Modern LLMs<br/>GPT, BERT, Llama, T5]
```

| Era | Approach | Main Limitation |
|-----|----------|-----------------|
| Rules | Hand-coded grammar rules | Brittle, cannot scale to real language |
| Statistical | N-gram probabilities | Only looks at a few nearby words |
| RNN / LSTM | Reads one word at a time | Slow to train; forgets distant context |
| **Transformer (2017)** | **Attention** across all tokens in parallel | Needs heavy compute & memory for very long sequences |

The breakthrough paper [**Attention Is All You Need** (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) removed recurrence completely and relied on **self-attention**, allowing every token in a sentence to look at every other token simultaneously.

---

## 3. High-Level Transformer Pipeline

Before going deep into attention math in later notes, here is the simple end-to-end picture:

```text
"Cats chase mice"
       │
       ▼
┌─────────────────────┐
│   1. Tokenization   │  Split text into pieces & map to integer IDs
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│    2. Embeddings    │  Convert IDs to dense vectors + add position info
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ 3. Transformer      │  Self-attention finds relationships between words
│    Blocks (× N)     │  Feed-forward network processes each token vector
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  4. Output Head     │  Produces probabilities for the next token
└─────────────────────┘
```

---

## 4. Types of Transformer Architectures

Almost every popular language model fits into one of **three** Transformer families:

```mermaid
flowchart TB
    subgraph E["Encoder-Only (Understanding)"]
        E1[Sees left + right context]
        E2[Examples: BERT, RoBERTa]
    end
    subgraph D["Decoder-Only (Generating)"]
        D1[Sees only past/left context]
        D2[Examples: GPT, Llama, Claude]
    end
    subgraph ED["Encoder-Decoder (Seq-to-Seq)"]
        ED1[Encodes input, decodes output]
        ED2[Examples: T5, BART, Whisper]
    end
```

| Type | Attention Direction | Best Used For | Famous Examples |
|------|---------------------|---------------|-----------------|
| **Encoder-Only** | Bidirectional (reads full sentence at once) | Classification, sentiment analysis, search, NER | BERT, RoBERTa, DistilBERT |
| **Decoder-Only** | Causal / Unidirectional (reads left to right) | Chatbots, text generation, code generation | GPT-2/3/4, Llama, Mistral |
| **Encoder-Decoder** | Encoder is bidirectional; decoder is causal | Translation, summarization, Q&A rewriting | T5, BART, Original Transformer |

> **Seminar Tip:** Most conversational LLMs today use the **Decoder-Only** architecture because it scales cleanly and excels at next-token prediction.

---

## 5. How an LLM Is Trained (3 Main Stages)

Modern chat models are not built in a single training run. They usually go through three stages:

```mermaid
flowchart LR
    S1["1. Pre-training<br/>Predict next token on<br/>massive raw text"] --> S2["2. Supervised Fine-Tuning (SFT)<br/>Train on curated Q&A and<br/>instruction-response pairs"]
    S2 --> S3["3. Alignment (RLHF / DPO)<br/>Prefer helpful, safe, and<br/>honest answers"]
```

1. **Pre-training (Self-supervised):** Learns grammar, facts, and world patterns from unlabeled text. Result: a *base model* that completes text.
2. **Supervised Fine-Tuning (SFT):** Teaches the model to follow instructions and answer questions like an assistant.
3. **Preference Alignment (e.g., RLHF, DPO):** Tunes outputs using human or automated preference ratings so responses are safer, clearer, and more useful.

---

## 6. Hands-On Terminal Experiment

All Python code has been moved to [`experiments/`](experiments/):

- [`experiments/intro_next_token.py`](experiments/intro_next_token.py) — A pure-Python conceptual bigram next-token predictor, plus an optional `--hf` flag to run GPT-2 using Hugging Face `transformers`.

Run it in the terminal:

```bash
# Pure Python demo (no extra packages needed)
python3 notes/foundation/experiments/intro_next_token.py

# Optional GPT-2 generation (requires: pip install transformers torch)
python3 notes/foundation/experiments/intro_next_token.py --hf
```

---

## 7. Real-World Applications & Limitations

**Where LLMs shine:**
- Drafting, summarizing, and translating text
- Writing and explaining code
- Question answering over documents (with RAG)
- Information extraction and classification

**Common limitations to mention in a seminar:**
- **Hallucinations:** Can sound confident while stating incorrect facts.
- **Knowledge Cutoff:** Fixed to what was in its training data (unless connected to tools/search).
- **Context Window Limit:** Can only process a finite number of tokens at once.
- **Compute Cost:** Large models require significant GPU memory and energy.

---

## 8. Key Takeaways

- LLMs are neural networks trained to **predict the next token**.
- **Transformers** replaced sequential RNNs using parallel **self-attention**.
- The three main families are **Encoder-Only (BERT)**, **Decoder-Only (GPT)**, and **Encoder-Decoder (T5)**.
- Modern assistants are built in stages: **Pre-training → SFT → Alignment**.
- Next, let's see how raw text is turned into numbers via **[Tokenization](tokenization.md)**.
