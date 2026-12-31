"""
Real-World Tokenizer Library Examples (tiktoken & Hugging Face AutoTokenizer)

Optional dependencies (install only when running these examples):
    pip install tiktoken transformers
"""


def run_tiktoken_example() -> None:
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    text = "Tokenization splits player into subwords like play and er!"

    token_ids = enc.encode(text)
    tokens = [enc.decode([tid]) for tid in token_ids]

    print("=== OpenAI tiktoken (BPE) ===")
    print("Tokens   :", tokens)
    print("Token IDs:", token_ids)
    print("Decoded  :", enc.decode(token_ids))
    print()


def run_huggingface_example() -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    text = "Transformers are transforming NLP!"

    encoded = tokenizer(text)
    print("=== Hugging Face BERT (WordPiece) ===")
    print("Tokens   :", tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
    print("Token IDs:", encoded["input_ids"])
    print("Decoded  :", tokenizer.decode(encoded["input_ids"]))
    print()


if __name__ == "__main__":
    try:
        run_tiktoken_example()
    except ImportError:
        print("tiktoken not installed. Run: pip install tiktoken\n")

    try:
        run_huggingface_example()
    except ImportError:
        print("transformers not installed. Run: pip install transformers\n")
