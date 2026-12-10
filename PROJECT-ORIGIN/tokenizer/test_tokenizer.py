
from pathlib import Path
from tokenizers import Tokenizer

MODEL_PATH = Path(__file__).parent / "kestrel_n1_tokenizer.json"

def main():
    print("=" * 45)
    print("KESTREL — TOKENIZER VERIFICATION")
    print("=" * 45)

    assert MODEL_PATH.exists(), "Tokenizer file missing!"

    tokenizer = Tokenizer.from_file(str(MODEL_PATH))

    vocab_size = tokenizer.get_vocab_size()

    print("Vocabulary size:", vocab_size)

    required_tokens = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]

    for token in required_tokens:
        token_id = tokenizer.token_to_id(token)

        assert token_id is not None, f"Missing token: {token}"
        assert 0 <= token_id < vocab_size

        print(f"{token}: ID {token_id}")

    examples = [
        "KESTREL AI is learning.",
        "The neural network processes language.",
        "English text with numbers 123 and symbols!",
        "Testing Unicode: café and naïve.",
    ]

    for text in examples:
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded.ids)

        assert decoded == text, f"Reconstruction failed: {text}"

        assert all(
            0 <= token_id < vocab_size
            for token_id in encoded.ids
        )

        print("\nInput:", text)
        print("Token count:", len(encoded.ids))
        print("Reconstruction: PASS")

    print("\nALL VERIFICATION TESTS PASSED")


if __name__ == "__main__":
    main()
