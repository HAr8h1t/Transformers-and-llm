# Tokenization

> **Previous:** [Introduction to LLMs](introduction-to-llm.md) · **Next:** [Embeddings](embedding.md) · **Experiments:** [tokenizer.py](experiments/tokenizer.py) · **Sources:** [References](../../references/resources.md)

---

## 1. What is Tokenization?

Neural networks cannot read letters or words directly — they only understand **numbers**.

**Tokenization** splits raw text into smaller units called **tokens** and maps each token to an integer **token ID** from a fixed dictionary (the **vocabulary**).

```text
Raw Text:   "player"
Tokens:     ["play", "er"]
Token IDs:  [19, 20]
```

*Note: Exact IDs depend on the specific model's vocabulary.*

### Why Does Tokenization Matter?

- **Vocabulary Control:** Keeps the dictionary manageable instead of storing every word and typo ever written.
- **Handles Unknown Words:** Rare or brand-new words can be broken into known pieces instead of failing as `<UNK>`.
- **Context & Cost:** LLMs measure context length and API billing in **tokens**, not words (roughly 1 token ≈ 0.75 English words).
- **Multilingual & Code Support:** Determines how efficiently different languages, numbers, emojis, and code are represented.

---

## 2. The Tokenization Pipeline

Most modern tokenizers follow these stages:

```mermaid
flowchart LR
    A[Raw Text] --> B[Normalization<br/>lowercase / Unicode cleanup]
    B --> C[Pre-tokenization<br/>split on spaces & punctuation]
    C --> D[Subword Algorithm<br/>BPE / WordPiece / Unigram]
    D --> E[Token IDs<br/>lookup in vocabulary]
    E --> F[Detokenization<br/>IDs back to text]
```

---

## 3. Types of Tokenization (How Each Works)

There are **three main types** of tokenization:

```text
Input: "player is playing"

1. Word-level:       ["player", "is", "playing"]
2. Character-level:  ["p","l","a","y","e","r"," ","i","s"," ","p","l","a","y","i","n","g"]
3. Subword-level:    ["play", "er", "is", "play", "ing"]
```

### A. Word-Level Tokenization
- **How it works:** Splits text on spaces and punctuation. Each unique word gets one ID.
- **Strength:** Easy to read; sequences stay short.
- **Weakness:** Huge vocabulary required. Any unseen word (like `"unplayable"` or a typo) turns into `<UNK>` (unknown), losing its meaning.

### B. Character-Level Tokenization
- **How it works:** Splits text into individual characters (`a`, `b`, `c`, ...). Every character gets an ID.
- **Strength:** Tiny vocabulary; practically zero `<UNK>` tokens.
- **Weakness:** Very long sequences (slower and harder for the model to track meaning across whole sentences).

### C. Subword-Level Tokenization *(Used by Modern LLMs)*
- **How it works:** Keeps common words intact (`"play"`, `"fast"`) and splits less common or derived words into reusable pieces (`"player"` → `["play", "er"]`, `"playing"` → `["play", "ing"]`).
- **Strength:** Best balance between vocabulary size and sequence length; naturally handles prefixes, suffixes, and new words.

| Type | Unit | Vocab Size | Sequence Length | Handles New Words? |
|------|------|------------|-----------------|--------------------|
| **Word-level** | Whole word | Very large | Short | Poor (`<UNK>`) |
| **Character-level** | Single character | Very small | Very long | Very well |
| **Subword-level** | Word parts / stems / suffixes | Balanced | Medium | Well |

---

## 4. Subword Tokenization Methods (How They Work)

### A. Byte-Pair Encoding (BPE)
- **Used by:** GPT-2/3/4 (`tiktoken`), Llama 3, RoBERTa
- **Direction:** Bottom-up (start small, **merge** upward)
- **How it works step by step:**
  1. Start with every individual character (or byte) as its own token.
  2. Count how often every adjacent pair of symbols appears in the training text.
  3. **Merge the most frequent pair** into a single new token and add it to the vocabulary.
  4. Repeat steps 2–3 until you hit your target number of merges / vocabulary size.

```text
Training words: "play", "player", "playing", "work", "worker"

Start:     ['p','l','a','y']   ['p','l','a','y','e','r']   ['w','o','r','k','e','r']
Merge 1:   ('p','l') -> 'pl'
Merge 2:   ('pl','a') -> 'pla'
Merge 3:   ('pla','y') -> 'play'
Merge 4:   ('e','r') -> 'er'
...
Result:    "player"  ->  ["play", "er"]
           "worker"  ->  ["work", "er"]
```

> **Note on Byte-Level BPE:** Modern GPT models start from raw **UTF-8 bytes** (256 base symbols) instead of characters, so they can encode any language, symbol, or emoji without `<UNK>`.

### B. WordPiece
- **Used by:** BERT, DistilBERT, Electra
- **Direction:** Bottom-up (start small, **merge** upward)
- **How it works differently from BPE:** Instead of blindly picking the most *frequent* pair, WordPiece picks the pair with the highest **likelihood score**:
  ```text
  score(A, B) = count(AB) / (count(A) × count(B))
  ```
  So a pair that *strongly belongs together* beats two common letters that only bump into each other by coincidence.
- Uses `##` to mark tokens that continue inside a word:
  ```text
  "playing" → ["play", "##ing"]
  "player"  → ["play", "##er"]
  ```

### C. Unigram Language Model
- **Used by:** T5, ALBERT, XLNet, mT5
- **Direction:** Top-down (start large, **prune** downward)
- **How it works:**
  1. Start with a very large candidate vocabulary containing many possible substrings.
  2. Measure how much the overall probability (likelihood) of the training corpus drops if each token is removed.
  3. Remove the least useful tokens (e.g., bottom 10–20%).
  4. Repeat until the vocabulary shrinks to the target size.

### D. SentencePiece
- **Used by:** Llama 1/2, T5, Gemma
- **What it is:** A **language-independent tokenizer library** (not a separate algorithm — it supports both **BPE** and **Unigram**).
- **How it works:** Instead of assuming words are separated by spaces, it treats the whole sentence as one continuous stream and replaces spaces with `▁`. That makes it ideal for languages like Japanese or Chinese that do not use spaces between words.
  ```text
  "play fast" → ["▁play", "▁fast"]
  ```

### Side-by-Side Comparison

| Method | Direction | Core Rule | Space / Subword Marker | Examples |
|--------|-----------|-----------|------------------------|----------|
| **BPE** | Bottom-up (merge) | Most frequent adjacent pair | Byte/word boundary | GPT, RoBERTa, Llama 3 |
| **WordPiece** | Bottom-up (merge) | Highest likelihood pair score | `##` for continuation | BERT, DistilBERT |
| **Unigram** | Top-down (prune) | Smallest drop when removing token | Used with SentencePiece | T5, ALBERT |
| **SentencePiece** | Framework (BPE/Unigram) | Treats raw text + spaces as one stream | `▁` marks leading space | Llama 1/2, Gemma, T5 |

---

## 5. Special Tokens

Tokenizers reserve a few special IDs so models understand structure, boundaries, and batching:

| Token | Purpose |
|-------|---------|
| `<|endoftext|>` / `</s>` | Marks the end of a document or reply |
| `[CLS]` | Start-of-sequence token used for classification (BERT) |
| `[SEP]` | Separates two sentences or segments |
| `[PAD]` | Fills shorter sentences so a batch has equal length |
| `[UNK]` | Placeholder for unknown tokens (common in word-level tokenizers) |
| `[MASK]` | Hidden word placeholder during masked language modeling (BERT) |

---

## 6. Hands-On Terminal Experiment (`tokenizer.py`)

All Python code has been moved to the [`experiments/`](experiments/) folder so the notes stay clean and easy to read.

| Script | Description | Dependencies |
|--------|-------------|--------------|
| [`experiments/tokenizer.py`](experiments/tokenizer.py) | Terminal-only tokenizer written from scratch. Trains **BPE**, shows learned merge rules, takes any word/sentence you type, and compares **Word-level**, **Character-level**, and **BPE** tokens & IDs. | Pure Python (none) |
| [`experiments/tokenization_libraries.py`](experiments/tokenization_libraries.py) | Real-world examples using OpenAI `tiktoken` (BPE) and Hugging Face `AutoTokenizer` (WordPiece / BERT). | Optional: `tiktoken`, `transformers` |

### How `experiments/tokenizer.py` Works

1. **Builds a word-frequency table** from a small corpus containing related root + suffix words (`play`, `player`, `playing`, `played`, `work`, `worker`, `working`, `walk`, `walker`, `walking`, `fast`, `faster`, `fastest`, `low`, `lower`, `lowest`).
2. **Seeds the vocabulary** with `<UNK>` (`ID 0`) and every unique single character.
3. **Runs 19 BPE merges** step by step, printing each merge rule and its count. Stopping at 19 merges is intentional: it learns reusable stems (`play`, `work`, `walk`, `low`, `fast`) and suffixes (`er`, `ing`, `ed`, `est`) without merging whole words like `player` into a single token.
4. **Encodes your input** by applying the learned merge rules in order, mapping each subword to its integer token ID, and displaying **Word-level**, **Character-level**, and **BPE** results side by side.
5. **Interactive commands** inside the terminal:
   - Type any word or sentence to tokenize it.
   - `:merges` — list all learned BPE merge rules.
   - `:vocab` — inspect the full token-to-ID dictionary.
   - `:train <text>` — retrain BPE on your own custom text.
   - `:quit` — exit the program.

### Running It in the Terminal

```bash
# Interactive mode (type words and inspect tokens/IDs)
python3 notes/foundation/experiments/tokenizer.py

# Quick demo mode (prints merges + sample words)
python3 notes/foundation/experiments/tokenizer.py --demo
```

### Sample Output (`--demo`)

```text
  Merge  1: ('p', 'l') -> 'pl'  (count=40)
  Merge  2: ('pl', 'a') -> 'pla'  (count=40)
  Merge  3: ('pla', 'y') -> 'play'  (count=40)
  Merge  4: ('e', 'r') -> 'er'  (count=38)
  ...
  Merge 19: ('e', 'st') -> 'est'  (count=11)

=== BPE Tokenization Demo ===
  play                   -> tokens=['play']  ids=[19]
  player                 -> tokens=['play', 'er']  ids=[19, 20]
  playing                -> tokens=['play', 'ing']  ids=[19, 29]
  played                 -> tokens=['play', 'ed']  ids=[19, 30]
  worker                 -> tokens=['work', 'er']  ids=[23, 20]
  walking                -> tokens=['walk', 'ing']  ids=[27, 29]
  faster                 -> tokens=['fast', 'er']  ids=[34, 20]
  lowest                 -> tokens=['low', 'est']  ids=[32, 35]
  fast worker playing    -> tokens=['fast', 'work', 'er', 'play', 'ing']  ids=[34, 23, 20, 19, 29]
```

> **Seminar Insight:** If you increase `num_merges` past 19 (for example, to 24), frequent full words like `"player"` eventually merge into a single token `['player']`. That trade-off — **more merges = bigger vocab & shorter sequences, fewer merges = smaller vocab & more reusable subwords** — is exactly what LLM designers tune when building a tokenizer.

---

## 7. Key Takeaways

- **Tokenization** turns raw text into integer **token IDs** before the model ever sees it.
- **Word-level** struggles with unknown words; **character-level** produces very long sequences; **subword-level** gives the best balance.
- **BPE** merges the most frequent pairs; **WordPiece** merges by likelihood score; **Unigram** prunes down from a big vocabulary; **SentencePiece** runs BPE/Unigram on raw text streams including spaces.
- Try it yourself in the terminal using [`experiments/tokenizer.py`](experiments/tokenizer.py), then continue to **[Embeddings](embedding.md)**.
