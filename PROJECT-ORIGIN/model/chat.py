
import torch
from pathlib import Path
from tokenizers import Tokenizer

from kestrel_n1 import KestrelN1, KestrelConfig

ROOT = Path(__file__).resolve().parent.parent

TOKENIZER_PATH = ROOT / "tokenizer" / "kestrel_n1_tokenizer.json"


def main():
    print("=" * 50)
    print("KESTREL AI")
    print("KESTREL N1 — EXPERIMENTAL MODEL")
    print("=" * 50)

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    config = KestrelConfig(tokenizer.get_vocab_size())

    model = KestrelN1(config)
    model.eval()

    print("\nStatus: Architecture initialized")
    print("Training: Not started")
    print("Mode: Random-weight demonstration")
    print("\nType 'exit' to stop.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ("exit", "quit"):
            print("KESTREL: Test session ended.")
            break

        if not question:
            continue

        encoded = tokenizer.encode(question)

        input_ids = torch.tensor([encoded.ids], dtype=torch.long)

        with torch.no_grad():
            logits = model(input_ids)

        next_token_id = logits[0, -1].argmax().item()
        next_token = tokenizer.id_to_token(next_token_id)

        print("KESTREL predicted next token:", repr(next_token))
        print("Input token count:", len(encoded.ids))
        print()


if __name__ == "__main__":
    main()
