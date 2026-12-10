
import torch
from pathlib import Path
from tokenizers import Tokenizer

from kestrel_n1 import KestrelConfig, KestrelN1


# ==========================================
# KESTREL N1 — TRAINED INFERENCE ENGINE
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TOKENIZER_PATH = (
    BASE_DIR / "tokenizer" / "kestrel_n1_tokenizer.json"
)

CHECKPOINT_PATH = (
    BASE_DIR / "checkpoints" / "kestrel_n1_synthetic.pt"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_NEW_TOKENS = 60


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

def load_kestrel():

    print("=" * 50)
    print("KESTREL N1 — LOADING MODEL")
    print("=" * 50)

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    # Reconstruct the architecture using its defaults.
    # The checkpoint contains the learned model weights.
    config = KestrelConfig(
        vocab_size=checkpoint["vocab_size"]
    )

    model = KestrelN1(config).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Model loaded successfully.")
    print(f"Device: {DEVICE}")
    print(f"Vocabulary: {checkpoint['vocab_size']}")
    print(f"Training epochs: {checkpoint['epochs']}")
    print(
        f"Parameters: {sum(p.numel() for p in model.parameters()):,}"
    )

    return model, tokenizer, config


# ==========================================
# TEXT GENERATION
# ==========================================

@torch.no_grad()
def generate(model, tokenizer, config, prompt):

    encoded = tokenizer.encode(prompt)

    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    pad_id = tokenizer.token_to_id("[PAD]")
    unk_id = tokenizer.token_to_id("[UNK]")

    if bos_id is None or eos_id is None:
        raise ValueError(
            "Tokenizer is missing required special tokens."
        )

    token_ids = [bos_id] + encoded.ids
    prompt_length = len(token_ids)

    for _ in range(MAX_NEW_TOKENS):

        context = token_ids[-config.context_length:]

        input_tensor = torch.tensor(
            [context],
            dtype=torch.long,
            device=DEVICE
        )

        logits = model(input_tensor)

        next_logits = logits[0, -1, :].clone()

        # Prevent generation of special control tokens.
        for special_id in (bos_id, pad_id, unk_id):
            if special_id is not None:
                next_logits[special_id] = float("-inf")

        next_token = int(
            torch.argmax(next_logits).item()
        )

        if next_token == eos_id:
            break

        token_ids.append(next_token)

    generated_ids = token_ids[prompt_length:]

    return tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )


# ==========================================
# INTERACTIVE SESSION
# ==========================================

def main():

    model, tokenizer, config = load_kestrel()

    print("\n" + "=" * 50)
    print("KESTREL N1 — TRAINED TEXT GENERATION")
    print("=" * 50)
    print("Type 'exit' to stop.")

    while True:

        prompt = input("\nYou: ").strip()

        if prompt.lower() == "exit":
            print("KESTREL session ended.")
            break

        if not prompt:
            continue

        response = generate(
            model,
            tokenizer,
            config,
            prompt
        )

        print(f"\nKESTREL: {response}")


if __name__ == "__main__":
    main()
