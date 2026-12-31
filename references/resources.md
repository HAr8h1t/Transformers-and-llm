# References & Learning Resources

This folder lists the papers, courses, visual guides, and official documentation referenced while writing the notes in this repository.

> **Back to:** [README](../README.md)

---

## 1. Core LLM & Transformer Papers

| Resource | Author(s) / Year | Used In | Link |
|----------|------------------|---------|------|
| *Attention Is All You Need* | Vaswani et al. (2017) | [introduction-to-llm.md](../notes/foundation/introduction-to-llm.md) | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |
| *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* | Devlin et al. (2018) | [introduction-to-llm.md](../notes/foundation/introduction-to-llm.md), [tokenization.md](../notes/foundation/tokenization.md) | [arXiv:1810.04805](https://arxiv.org/abs/1810.04805) |
| *Language Models are Few-Shot Learners (GPT-3)* | Brown et al. (2020) | [introduction-to-llm.md](../notes/foundation/introduction-to-llm.md) | [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) |

---

## 2. Tokenization Papers & Libraries

| Resource | Author(s) / Year | What It Covers | Link |
|----------|------------------|----------------|------|
| *Neural Machine Translation of Rare Words with Subword Units* (BPE) | Sennrich, Haddow, Birch (2015) | Adapting Byte-Pair Encoding to subword tokenization | [arXiv:1508.07909](https://arxiv.org/abs/1508.07909) |
| *SentencePiece: A simple and language-independent subword tokenizer and detokenizer* | Kudo & Richardson (2018) | Raw-stream tokenization (BPE & Unigram) | [arXiv:1808.06226](https://arxiv.org/abs/1808.06226) |
| `openai/tiktoken` | OpenAI | Fast BPE tokenizer used with GPT models | [GitHub](https://github.com/openai/tiktoken) |
| Hugging Face LLM Course — Chapter 2 (Tokenizers) | Hugging Face | Practical guide to subword tokenization & `AutoTokenizer` | [Hugging Face Learn](https://huggingface.co/learn/llm-course/en/chapter2/1) |

---

## 3. Embeddings Papers

| Resource | Author(s) / Year | What It Covers | Link |
|----------|------------------|----------------|------|
| *Efficient Estimation of Word Representations in Vector Space* (Word2Vec) | Mikolov et al. (2013) | Static dense word vectors (CBOW & Skip-gram) | [arXiv:1301.3781](https://arxiv.org/abs/1301.3781) |
| *GloVe: Global Vectors for Word Representation* | Pennington, Socher, Manning (2014) | Global co-occurrence matrix embeddings | [Stanford NLP GitHub](https://github.com/stanfordnlp/glove) |
| *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* | Reimers & Gurevych (2019) | Sentence-level embeddings for semantic search | [arXiv:1908.10084](https://arxiv.org/abs/1908.10084) |

---

## 4. Visual Guides & Courses (Great for Seminar Prep)

- **The Illustrated Transformer** by Jay Alammar — visual, intuition-first walkthrough of the Transformer architecture: [jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/)
- **Hugging Face LLM Course** — structured, hands-on introduction to Transformers, tokenization, and fine-tuning: [huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course)

---

## 5. Suggested Reading Order for Seminar Preparation

1. Start with *The Illustrated Transformer* for visual intuition.
2. Read the Hugging Face LLM Course Chapter 2 to practice tokenization with Python.
3. Skim the abstracts and architecture figures of *Attention Is All You Need*, *BERT*, and *GPT-3*.
4. Review *Word2Vec* and *Sentence-BERT* to understand the jump from static word vectors to modern semantic search embeddings.
