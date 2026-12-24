# Parallel pre-tokenization at document boundaries

[Back to nano-llm](../../README.md) · [Memory investigation](tokenizer_memory.md) · [BPE merges](incremental_bpe.md)

Pre-token counts add across independent documents. That property lets multiple CPU processes scan the corpus in parallel and return compact frequency tables. The trainer combines the tables before choosing the first BPE merge.

## Why the split point matters

A fixed byte offset can land inside a UTF-8 character or in the middle of a word. Even a cut between valid characters can change the regex matches. Splitting `banana` into `ban` and `ana`, for example, loses the adjacent `(n, a)` across the cut.

The corpus uses `<|endoftext|>` as a document separator. The chunk-boundary helper moves approximate cuts to the start of a separator. Each worker can decode its range independently, and no valid pre-token needs characters from two workers.

## Two controls for two different costs

| Setting | Controls | Effect at a fixed corpus size |
| --- | --- | --- |
| `NUM_CHUNKS` | Target number of file ranges | More chunks generally mean smaller reads, more tasks and more partial frequency tables. |
| `NUM_PROCESSES` | Number of workers in the pool | More workers allow more chunks to be decoded and counted simultaneously. |

For example, **64 chunks and 4 workers** let the pool work on up to four chunks at once. A worker that finishes a chunk can take another. The nominal read size is one sixty-fourth of the file, subject to document boundaries. Several cuts can resolve to the same position, so the actual number of ranges can be smaller.

This simplified scheduling example assumes the input file is already open in binary mode.

```python
from itertools import pairwise
from multiprocessing import Pool

boundaries = find_chunk_boundaries(file, NUM_CHUNKS, b"<|endoftext|>")
tasks = [
    (input_path, start, end, special_tokens)
    for start, end in pairwise(boundaries)
]

with Pool(processes=NUM_PROCESSES) as pool:
    partial_counts = pool.starmap(process_chunk, tasks)
```

Each task describes a half-open range `[start, end)`. The worker seeks to `start`, reads `end - start` bytes and decodes that range as UTF-8. Passing offsets avoids sending the entire decoded corpus through the process pool.

## What comes back from a worker

Each worker separates documents and [counts regex matches as it scans](tokenizer_memory.md#counting-matches-as-they-arrive). The parent sums counts for identical pre-tokens. In this two-chunk example, five occurrences of `the` become one entry in the global table.

```mermaid
flowchart TD
    A["Document-aligned byte ranges"] --> B["Count chunk A"]
    A --> C["Count chunk B"]
    B --> D["the × 3, cat × 2"]
    C --> E["the × 2, dog × 1"]
    D --> F["the × 5, cat × 2, dog × 1"]
    E --> F
    F --> G["Build pair counts and reverse index"]
```

The result is independent of worker completion order. The global frequency of each pre-token becomes its weight during [incremental BPE training](incremental_bpe.md).

The merge loop has a different dependency. Each winning pair changes the counts used to choose the next one. Training a separate merge list per chunk would produce different vocabularies, so the trainer learns one ordered list from the combined counts.
