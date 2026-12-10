
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from kestrel_n1 import KestrelConfig, KestrelN1


# ==========================================
# KESTREL N1 — CONVERSATIONAL TRAINING V2
# ==========================================

SEED = 42
EPOCHS = 25
BATCH_SIZE = 4
LEARNING_RATE = 0.0002

ROOT = Path(__file__).resolve().parent.parent

TOKENIZER_PATH = ROOT / "tokenizer" / "kestrel_n1_tokenizer.json"
CHECKPOINT_DIR = ROOT / "checkpoints"

# Keep the previous checkpoint untouched.
CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "kestrel_n1_conversational_v2.pt"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(4, torch.get_num_threads()))


# ==========================================
# CONVERSATIONAL DEVELOPMENT DATA
# ==========================================

CONVERSATIONS = [
    ("hi", "Hello! How can I help you today?"),
    ("hello", "Hello! It is nice to talk with you."),
    ("hey", "Hey! What would you like to discuss?"),
    ("good morning", "Good morning! How can I help?"),
    ("how are you?", "I am an AI model, ready to help you."),
    ("what is your name?", "I am KESTREL, an experimental AI model."),
    ("who created you?", "I am being developed as part of the KESTREL AI project."),
    ("what can you do?", "I can process text and generate responses based on patterns learned during training."),
    ("what is artificial intelligence?", "Artificial intelligence is a field of computer science focused on building systems that perform tasks associated with intelligence."),
    ("what is machine learning?", "Machine learning is a method of developing systems that learn patterns from data."),
    ("what is a computer?", "A computer is an electronic device that processes information according to instructions."),
    ("what is a program?", "A program is a set of instructions that tells a computer what to do."),
    ("what is python?", "Python is a programming language used to build applications, automate tasks, and work with data."),
    ("what is an algorithm?", "An algorithm is a sequence of steps designed to solve a problem."),
    ("what is data?", "Data is information that can be stored, processed, and analyzed."),
    ("what is a neural network?", "A neural network is a computational model made of connected units arranged in layers."),
    ("what is a language model?", "A language model learns statistical patterns in sequences of language tokens."),
    ("what is memory in AI?", "Memory in an AI system can store information that may be retrieved later."),
    ("why do computers need electricity?", "Computers use electrical energy to power their electronic components."),
    ("what is the sun?", "The Sun is a star at the center of our solar system."),
    ("what is the moon?", "The Moon is Earth's natural satellite."),
    ("why is water important?", "Water is essential for living organisms and many natural processes."),
    ("what is science?", "Science is the systematic study of the natural world through observation and testing."),
    ("what is an experiment?", "An experiment is a test designed to investigate a question or hypothesis."),
    ("what is reasoning?", "Reasoning is the process of using information and logical steps to reach a conclusion."),
    ("what is evidence?", "Evidence is information or observations that support or challenge a claim."),
    ("what is a database?", "A database is an organized collection of information that can be stored and retrieved."),
    ("what is software?", "Software is a collection of programs and instructions that run on a computer."),
    ("what is the internet?", "The internet is a global network connecting computers and other devices."),
    ("what is a token?", "A token is a unit of text that a language model processes."),
    ("what is training?", "Training is the process of adjusting a model's parameters using examples."),
    ("what is a checkpoint?", "A model checkpoint is a saved copy of model parameters and related training information."),
    ("what is a question?", "A question is a request for information or clarification."),
    ("what makes a good answer?", "A good answer should be relevant, understandable, and supported by reliable information."),
    ("what should you do when you do not know?", "I should communicate uncertainty rather than invent an answer."),
    ("can you make mistakes?", "Yes. AI models can make mistakes, so important information should be checked."),
    ("why should we test software?", "Testing helps identify errors and checks whether software behaves as expected."),
    ("what is a hypothesis?", "A hypothesis is a proposed explanation that can be investigated."),
    ("what is problem solving?", "Problem solving involves understanding a challenge and finding a suitable solution."),
    ("goodbye", "Goodbye! Thank you for talking with KESTREL."),
]


# ==========================================
# PREPARE TRAINING EXAMPLES
# ==========================================

def prepare_examples(tokenizer, context_length):

    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    if bos_id is None or eos_id is None:
        raise ValueError("Tokenizer is missing BOS or EOS.")

    examples = []

    for question, answer in CONVERSATIONS:

        prompt = f"User: {question}\nAssistant:"
        prompt_ids = tokenizer.encode(prompt).ids
        answer_ids = tokenizer.encode(" " + answer).ids

        # BOS + prompt + answer + EOS
        sequence = (
            [bos_id]
            + prompt_ids
            + answer_ids
            + [eos_id]
        )

        if len(sequence) - 1 > context_length:
            print(f"Skipping long example: {question}")
            continue

        prefix_length = 1 + len(prompt_ids)

        inputs = sequence[:-1]
        targets = sequence[1:]

        # Ignore prompt tokens in the loss.
        # Learn to predict the assistant response only.
        targets[:prefix_length - 1] = (
            [-100] * (prefix_length - 1)
        )

        examples.append((
            torch.tensor(inputs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long)
        ))

    return examples


# ==========================================
# BATCH PREPARATION
# ==========================================

def make_batch(examples, pad_id):

    max_length = max(len(item[0]) for item in examples)

    inputs = torch.full(
        (len(examples), max_length),
        pad_id,
        dtype=torch.long
    )

    targets = torch.full(
        (len(examples), max_length),
        -100,
        dtype=torch.long
    )

    for index, (input_ids, target_ids) in enumerate(examples):

        length = len(input_ids)

        inputs[index, :length] = input_ids
        targets[index, :length] = target_ids

    return inputs.to(DEVICE), targets.to(DEVICE)


# ==========================================
# EVALUATION
# ==========================================

def evaluate(model, examples, pad_id, vocab_size):

    model.eval()

    total_loss = 0.0
    batches = 0

    with torch.no_grad():

        for start in range(0, len(examples), BATCH_SIZE):

            batch_examples = examples[
                start:start + BATCH_SIZE
            ]

            inputs, targets = make_batch(
                batch_examples,
                pad_id
            )

            logits = model(inputs)

            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1),
                ignore_index=-100
            )

            total_loss += loss.item()
            batches += 1

    return total_loss / max(1, batches)


# ==========================================
# TRAINING
# ==========================================

def main():

    print("=" * 55)
    print("KESTREL N1 — CONVERSATIONAL TRAINING V2")
    print("=" * 55)

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(TOKENIZER_PATH)

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    vocab_size = tokenizer.get_vocab_size()
    pad_id = tokenizer.token_to_id("[PAD]")

    config = KestrelConfig(vocab_size)

    examples = prepare_examples(
        tokenizer,
        config.context_length
    )

    random.shuffle(examples)

    validation_count = max(
        1,
        int(len(examples) * 0.2)
    )

    validation_examples = examples[:validation_count]
    training_examples = examples[validation_count:]

    print(f"Device: {DEVICE}")
    print(f"Vocabulary: {vocab_size}")
    print(f"Conversations: {len(examples)}")
    print(f"Training examples: {len(training_examples)}")
    print(f"Validation examples: {len(validation_examples)}")

    model = KestrelN1(config).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Parameters: {parameter_count:,}")
    print("\nStarting conversational training...\n")

    for epoch in range(EPOCHS):

        model.train()
        random.shuffle(training_examples)

        total_loss = 0.0
        batches = 0

        for start in range(
            0,
            len(training_examples),
            BATCH_SIZE
        ):

            batch_examples = training_examples[
                start:start + BATCH_SIZE
            ]

            inputs, targets = make_batch(
                batch_examples,
                pad_id
            )

            optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)

            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1),
                ignore_index=-100
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total_loss += loss.item()
            batches += 1

        training_loss = total_loss / max(1, batches)

        validation_loss = evaluate(
            model,
            validation_examples,
            pad_id,
            vocab_size
        )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Training loss: {training_loss:.4f} | "
            f"Validation loss: {validation_loss:.4f}"
        )

    # ======================================
    # SAVE A NEW CHECKPOINT
    # ======================================

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": vocab_size,
            "context_length": config.context_length,
            "embedding_dim": config.embedding_dim,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
            "dropout": config.dropout,
            "epochs": EPOCHS,
            "training_examples": len(training_examples),
            "validation_examples": len(validation_examples),
            "training_data": "controlled_conversational_v2",
            "seed": SEED,
        },
        CHECKPOINT_PATH
    )

    print("\n" + "=" * 55)
    print("CONVERSATIONAL TRAINING COMPLETE")
    print("=" * 55)
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print("Previous checkpoint was preserved.")


if __name__ == "__main__":
    main()
