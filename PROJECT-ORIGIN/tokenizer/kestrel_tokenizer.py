
"""
KESTREL AI
Tokenizer Engine — BPE v1

This development version trains on synthetic text only.
It does not use the unapproved FineWeb collection.
"""

from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_PATH = (
    PROJECT_ROOT / "tokenizer" / "kestrel_n1_tokenizer.json"
)

VOCAB_SIZE = 512

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
]


# Temporary development corpus.
# Replace this with approved training text later.
DEVELOPMENT_CORPUS = [
    "Kestrel AI is learning language.",
    "Artificial intelligence processes information.",
    "Language models learn patterns from text.",
    "Reasoning requires structured information.",
    "KESTREL AI is an experimental language model.",
    "Computers process text using numerical tokens.",
    "A tokenizer converts text into token IDs.",
    "The model learns relationships between tokens.",
    "Knowledge requires reliable and diverse data.",
    "We are building KESTREL from scratch.",
    "Machine learning uses mathematical operations.",
    "Neural networks process numerical representations.",
    "A language model predicts the next token.",
    "KESTREL AI will use its own vocabulary.",
    "Good data engineering supports reliable models.",
]


def train_tokenizer(texts):
    tokenizer = Tokenizer(
        BPE(unk_token="[UNK]")
    )

    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train_from_iterator(
        texts,
        trainer=trainer
    )

    return tokenizer


def test_tokenizer(tokenizer):
    examples = [
        "KESTREL AI is learning.",
        "Language models process text.",
        "Neural networks learn patterns.",
        "English text with punctuation!",
    ]

    print("\nTOKENIZER TESTS")
    print("-" * 45)

    for text in examples:
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded.ids)

        print("\nInput:", text)
        print("Tokens:", encoded.tokens)
        print("Token IDs:", encoded.ids)
        print("Decoded:", decoded)

        if decoded != text:
            raise AssertionError(
                f"Text reconstruction failed: {text!r}"
            )

    print("\nAll reconstruction tests passed.")


def main():
    print("=" * 50)
    print("KESTREL AI — BPE TOKENIZER")
    print("=" * 50)

    print("\nTraining vocabulary from synthetic text...")

    tokenizer = train_tokenizer(DEVELOPMENT_CORPUS)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    tokenizer.save(str(OUTPUT_PATH))

    print("\nTokenizer saved:", OUTPUT_PATH)
    print("Vocabulary size:", tokenizer.get_vocab_size())
    print("Special tokens:", SPECIAL_TOKENS)

    test_tokenizer(tokenizer)

    print("\nTOKENIZER DEVELOPMENT COMPLETE")


if __name__ == "__main__":
    main()
