# nano-llm

Pure PyTorch implementation of a Llama-style language model (BPE tokenizer + Transformer with RoPE / RMSNorm / SwiGLU + AdamW), with a focus on performance optimizations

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

## Run locally

From the repository root, install the project dependencies and run the BPE training tests with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest tests/test_train_bpe.py -v
```

The two training scripts use local corpus files. Check the [input paths and splits](benchmarks/bpe.md#training-scripts) before launching a job.

```bash
# TinyStories
uv run python nano_llm/train_small_scale.py

# OpenWebText
uv run python nano_llm/train_large_scale.py
```

## Project background

This project builds on [Language Modeling from Scratch](https://cs336.stanford.edu/). The [starter repository](https://github.com/stanford-cs336/assignment1-basics) provides the training interface, tests and chunk-boundary helper. The engineering notes describe the implementation choices and measurements in nano-llm.
