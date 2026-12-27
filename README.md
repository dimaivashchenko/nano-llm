# nano-llm

A language modeling project focused on training efficiency. It includes a byte-level BPE (byte pair encoding) trainer and tokenizer built from scratch in Python.

**BPE training on the full TinyStories training split took 5 min 9 s on CPU.** Earlier attempts exhausted memory under WSL2. The trainer now splits the corpus into smaller tasks and counts regex matches as each worker reads them.

## BPE training results

| Corpus | Input split | Training time |
| --- | --- | ---: |
| TinyStories | Train | **308.95 s** |
| TinyStories | Validation | ≈22 s |
| OpenWebText | Validation | **976.33 s** |

Each time comes from one run learning a vocabulary on the indicated split.

[View the run logs and measurement details](benchmarks/bpe.md)

## How the trainer works

| Optimization | What changes |
| --- | --- |
| [Parallel pre-tokenization](docs/optimizations/parallel_pre_tokenization.md) | Workers count pre-tokens in independent, document-aligned chunks. `NUM_CHUNKS` controls task size while `NUM_PROCESSES` controls concurrency. |
| [Streaming regex matches](docs/optimizations/tokenizer_memory.md) | Workers count each match immediately, eliminating a chunk-wide list of repeated strings. |
| [Incremental BPE merges](docs/optimizations/incremental_bpe.md) | A reverse index maps each pair of symbols to the words containing it. Only those words need updates after a merge. |

## Encoding and decoding

Load the vocabulary and ordered merges from trusted pickle files produced by the trainer. Replace the example paths with your training outputs.

```python
from nano_llm.tokenization.tokenizer import Tokenizer

tokenizer = Tokenizer.from_files(
    "vocab.pkl", "merges.pkl", special_tokens=["<|endoftext|>"]
)
text = "Hello, 世界 🚀<|endoftext|>"
ids = tokenizer.encode(text)
assert tokenizer.decode(ids) == text
```

The encoder compiles the special-token pattern once. When two special tokens match at the same position, the longer one wins. Each special token maps directly to one ID. Missing special tokens receive new IDs after the highest existing ID in a private copy of the vocabulary.

For ordinary text, the encoder looks up each pre-token string in a per-tokenizer LRU cache before converting it to bytes. The cache holds up to 1,024 entries. On a miss, the encoder selects the lowest-ranked adjacent pair and merges its non-overlapping occurrences from left to right. Each pass builds a new list until no learned pair remains.

For large corpora, `tokenizer.encode_iterable(documents)` yields IDs lazily. Each string is encoded independently. Use complete documents when possible. Splitting a word, whitespace run or special token across strings can change the resulting IDs.

## Run locally

From the repository root, install the project dependencies and run the BPE training and tokenizer tests with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest tests/test_train_bpe.py -v
uv run pytest tests/test_tokenizer.py -v
```

The two training scripts use local corpus files. Check the [input paths and splits](benchmarks/bpe.md#training-scripts) before launching a job.

```bash
# TinyStories
uv run python nano_llm/train_small_scale.py

# OpenWebText
uv run python nano_llm/train_large_scale.py
```

## Project background

This project builds on [Stanford CS336, Language Modeling from Scratch](https://cs336.stanford.edu/spring2025/). The [Assignment 1 starter repository](https://github.com/stanford-cs336/assignment1-basics) provides the training interface, tests and chunk-boundary helper. The engineering notes describe the implementation choices and measurements in nano-llm.
