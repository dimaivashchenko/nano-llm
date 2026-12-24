# Getting the full TinyStories run to finish

[Back to nano-llm](../../README.md) · [Training runs](../../benchmarks/bpe.md) · [Worker scheduling](parallel_pre_tokenization.md)

A validation run finished in about 22 seconds. On the full training file, the Python job was still present after more than 30 minutes, but CPU usage had fallen close to zero. The parent process was still waiting for worker results.

## Diagnosing the stall

The Linux kernel log showed that the out-of-memory killer had terminated Python workers. The WSL2 environment reported **7.7 GiB of RAM and 2.0 GiB of swap**.

```bash
free -h
sudo dmesg -T | grep -Ei 'oom|out of memory|killed process'
```

| Attempt | Observation |
| --- | --- |
| Initial full-file attempts | Kernel records showed killed Python processes with about 6.49 GiB and 6.09 GiB of anonymous resident memory. |
| Retry after changing how matches were counted | Workers were still killed. Two records showed about 1.33 GiB and 2.12 GiB of anonymous resident memory. |
| After splitting the work into smaller chunks | Full TinyStories training completed in **308.95 s**. |

Each memory figure describes one process at the moment it was killed. The records come from different events. Adding them would give a misleading estimate of peak memory, and the stalled attempt has no completion time to use as a speedup baseline.

## Counting matches as they arrive

The original worker called `findall` on each document and appended every match to a chunk-wide list called `input_sliced`. Only then did it start counting. A common string such as `" the"` occupied a list entry for every occurrence even though its final representation needed just one key and a count.

The revised approach separates two regex operations.

1. **Split at literal special tokens.** Escape each marker before joining them with regex alternation. This matters because `<|endoftext|>` itself contains regex metacharacters. A plain string split on a joined pattern would look for one long literal separator when several markers are supplied.
2. **Iterate over ordinary pre-tokens.** Use the compiled pattern's `finditer` method to consume matches one at a time and update the local frequency table immediately.

The counting loop below illustrates the two operations. It uses UTF-8 bytes as keys to show what is counted.

```python
from collections import Counter

import regex


def count_matches(text, special_tokens, pattern):
    counts = Counter()
    separator = "|".join(regex.escape(token) for token in special_tokens)
    documents = regex.split(separator, text) if separator else [text]

    for document in documents:
        for match in pattern.finditer(document):
            counts[match.group(0).encode("utf-8")] += 1
    return counts
```

The separator stays outside ordinary BPE counts. For example, `cat<|endoftext|>dog` contributes separate matches for `cat` and `dog`, so the trainer cannot learn a pair spanning the two documents.

## Why smaller chunks still mattered

Iterating over matches removed one large list. Each worker still held a decoded chunk, the document strings produced by splitting it, and a table of distinct pre-tokens. With one large chunk per worker, several such allocations could coexist.

Decoupling [chunk count from worker count](parallel_pre_tokenization.md#two-controls-for-two-different-costs) made it possible to shrink each read without adding processes. This addressed a different source of memory pressure from the regex change.

Smaller chunks also have a cost. Each task produces a partial table, and a pool call such as `starmap` retains the results until it returns. The parent still needs the global vocabulary and the [pair-to-word index](incremental_bpe.md). Chunking limits how much raw text a worker processes at once, while the number of distinct pre-tokens still determines how large the global tables can grow.
