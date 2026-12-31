"""
Interactive Terminal Tokenizer (Word, Character, and From-Scratch BPE)

Pure Python, zero external libraries, terminal-only (no GUI).

Usage:
    python3 tokenizer.py          # Interactive terminal prompt
    python3 tokenizer.py --demo   # Print learned merges and demo outputs
"""

from collections import Counter
import sys


DEFAULT_CORPUS = (
    # Repeated root + suffix words so BPE learns stems like "play", "work", "walk", "low"
    # and common suffixes like "er", "ing", "ed", "est"
    "play " * 12
    + "player " * 10
    + "playing " * 10
    + "played " * 8
    + "work " * 10
    + "worker " * 9
    + "working " * 8
    + "worked " * 6
    + "walk " * 8
    + "walker " * 7
    + "walking " * 7
    + "walked " * 5
    + "fast " * 6
    + "faster " * 6
    + "fastest " * 5
    + "low " * 7
    + "lower " * 6
    + "lowest " * 6
)


def split_words(text: str) -> list[str]:
    """Lowercase and split text into simple whitespace-separated words."""
    return [word.strip(".,!?;:\"'()[]{}") for word in text.lower().split() if word.strip(".,!?;:\"'()[]{}")]


def build_word_frequencies(text: str) -> dict[tuple[str, ...], int]:
    """Convert raw text into a mapping of character-tuple words -> count."""
    counts = Counter(split_words(text))
    return {tuple(word): freq for word, freq in counts.items()}


def get_pair_counts(vocab_words: dict[tuple[str, ...], int]) -> Counter[tuple[str, str]]:
    """Count frequency of every adjacent symbol pair across the corpus."""
    pairs: Counter[tuple[str, str]] = Counter()
    for symbols, freq in vocab_words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge_symbol_pair(
    symbols: tuple[str, ...], pair: tuple[str, str]
) -> tuple[str, ...]:
    """Merge every non-overlapping occurrence of pair (a, b) into 'ab'."""
    a, b = pair
    merged: list[str] = []
    i = 0
    while i < len(symbols):
        if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
            merged.append(a + b)
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return tuple(merged)


class SimpleBPETokenizer:
    """Minimal Byte-Pair Encoding (BPE) tokenizer trained on plain words."""

    def __init__(self) -> None:
        self.merges: list[tuple[str, str]] = []
        self.token_to_id: dict[str, int] = {"<UNK>": 0}
        self.id_to_token: dict[int, str] = {0: "<UNK>"}

    def train(self, corpus: str, num_merges: int = 24, verbose: bool = True) -> None:
        """Learn BPE merge rules from a text corpus."""
        vocab_words = build_word_frequencies(corpus)
        self.merges = []

        # Seed vocabulary with all unique individual characters
        chars = sorted({ch for word in vocab_words for ch in word})
        self.token_to_id = {"<UNK>": 0}
        for ch in chars:
            self.token_to_id[ch] = len(self.token_to_id)

        if verbose:
            print(f"Starting BPE training with {len(chars)} base characters...")
            print(f"Learning up to {num_merges} merge rules:\n")

        for step in range(1, num_merges + 1):
            pair_counts = get_pair_counts(vocab_words)
            if not pair_counts:
                break

            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break

            new_token = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            if new_token not in self.token_to_id:
                self.token_to_id[new_token] = len(self.token_to_id)

            vocab_words = {
                merge_symbol_pair(symbols, best_pair): freq
                for symbols, freq in vocab_words.items()
            }

            if verbose:
                print(
                    f"  Merge {step:2d}: ('{best_pair[0]}', '{best_pair[1]}') "
                    f"-> '{new_token}'  (count={best_freq})"
                )

        self.id_to_token = {idx: tok for tok, idx in self.token_to_id.items()}
        if verbose:
            print(f"\nTraining complete! Total vocabulary size: {len(self.token_to_id)} tokens.\n")

    def tokenize_word(self, word: str) -> list[str]:
        """Apply learned BPE merge rules in order to a single word."""
        clean = word.lower().strip()
        if not clean:
            return []
        symbols: tuple[str, ...] = tuple(clean)
        for pair in self.merges:
            if len(symbols) < 2:
                break
            symbols = merge_symbol_pair(symbols, pair)
        return list(symbols)

    def tokenize(self, text: str) -> list[str]:
        """Tokenize a full word or sentence into BPE subword tokens."""
        tokens: list[str] = []
        for word in split_words(text):
            tokens.extend(self.tokenize_word(word))
        return tokens

    def encode(self, text: str) -> tuple[list[str], list[int]]:
        """Return both subword tokens and their integer token IDs."""
        tokens = self.tokenize(text)
        ids = [self.token_to_id.get(tok, self.token_to_id["<UNK>"]) for tok in tokens]
        return tokens, ids

    def decode(self, ids: list[int]) -> str:
        """Convert token IDs back into text."""
        return "".join(self.id_to_token.get(i, "<UNK>") for i in ids)


def tokenize_word_level(text: str) -> tuple[list[str], list[int]]:
    """Simple word-level tokenizer (one token per word)."""
    words = split_words(text)
    vocab: dict[str, int] = {}
    ids: list[int] = []
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
        ids.append(vocab[w])
    return words, ids


def tokenize_char_level(text: str) -> tuple[list[str], list[int]]:
    """Simple character-level tokenizer (one token per character)."""
    chars = list(text.lower())
    vocab: dict[str, int] = {}
    ids: list[int] = []
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)
        ids.append(vocab[ch])
    return chars, ids


def print_comparison(tokenizer: SimpleBPETokenizer, text: str) -> None:
    """Display Word-level, Character-level, and BPE tokenization side by side."""
    word_tokens, word_ids = tokenize_word_level(text)
    char_tokens, char_ids = tokenize_char_level(text)
    bpe_tokens, bpe_ids = tokenizer.encode(text)

    print(f"\nInput: \"{text}\"")
    print("-" * 56)
    print(f"1. Word-level tokens : {word_tokens}")
    print(f"   Word-level IDs    : {word_ids}  (count={len(word_tokens)})")
    print(f"2. Char-level tokens : {char_tokens}")
    print(f"   Char-level IDs    : {char_ids}  (count={len(char_tokens)})")
    print(f"3. BPE tokens        : {bpe_tokens}")
    print(f"   BPE token IDs     : {bpe_ids}  (count={len(bpe_tokens)})")
    print(f"   Decoded per word  : {' '.join(''.join(tokenizer.tokenize_word(w)) for w in split_words(text))}")
    print("-" * 56)


def run_demo() -> None:
    """Train BPE on the default corpus and demonstrate subword splitting."""
    bpe = SimpleBPETokenizer()
    bpe.train(DEFAULT_CORPUS, num_merges=19, verbose=True)

    sample_inputs = [
        "play",
        "player",
        "playing",
        "played",
        "worker",
        "walking",
        "faster",
        "lowest",
        "fast worker playing",
    ]
    print("=== BPE Tokenization Demo ===")
    for item in sample_inputs:
        tokens, ids = bpe.encode(item)
        print(f"  {item:<22} -> tokens={tokens}  ids={ids}")


def run_interactive() -> None:
    """Start a terminal loop where the user enters words to tokenize."""
    bpe = SimpleBPETokenizer()
    bpe.train(DEFAULT_CORPUS, num_merges=19, verbose=True)

    print("Commands:")
    print("  Type any word or sentence to tokenize it.")
    print("  :merges          Show all learned BPE merge rules")
    print("  :vocab           Show the current BPE vocabulary")
    print("  :train <text>    Retrain BPE on your own text")
    print("  :quit            Exit\n")

    while True:
        try:
            user_input = input("Enter text > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in {":quit", ":q", "exit", "quit"}:
            print("Goodbye!")
            break
        if user_input.lower() == ":merges":
            print("\nLearned BPE Merges:")
            for idx, (a, b) in enumerate(bpe.merges, start=1):
                print(f"  {idx:2d}. ('{a}', '{b}') -> '{a + b}'")
            print()
            continue
        if user_input.lower() == ":vocab":
            print(f"\nVocabulary ({len(bpe.token_to_id)} tokens):")
            for tok, idx in bpe.token_to_id.items():
                print(f"  {idx:2d}: '{tok}'")
            print()
            continue
        if user_input.lower().startswith(":train "):
            custom_text = user_input[len(":train "):].strip()
            if not custom_text:
                print("Provide some text after :train\n")
                continue
            print("\nRetraining BPE on custom text...\n")
            bpe.train(custom_text, num_merges=24, verbose=True)
            continue

        print_comparison(bpe, user_input)
        print()


if __name__ == "__main__":
    if "--demo" in sys.argv:
        run_demo()
    else:
        run_interactive()
