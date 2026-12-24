# Incremental BPE with a reverse index

[Back to nano-llm](../../README.md) · [Training runs](../../benchmarks/bpe.md)

A BPE merge changes only the words that contain the winning pair. The trainer keeps a reverse index so it can find those words directly. As training progresses and pairs become more specific, a merge can touch a small fraction of the pre-token vocabulary.

Here, a **word** means a distinct regex pre-token. It can be a word with a leading space, a string of digits or a run of punctuation.

## One merge, worked through

Consider three distinct pre-tokens. Each starts as a sequence of single-byte symbols. The ID stays fixed as symbols merge.

| Word ID | Pre-token | Frequency | Occurrences of `(a, n)` per word | Contribution to the pair count |
| ---: | --- | ---: | ---: | ---: |
| 0 | `banana` | 3 | 2 | 6 |
| 1 | `band` | 2 | 1 | 2 |
| 2 | `cab` | 4 | 0 | 0 |

The most frequent pair is `(a, n)`. It appears **eight times across just two distinct words**. The trainer needs both pieces of information.

```python
pair_frequencies[(b"a", b"n")] = 8
pair_to_word_ids[(b"a", b"n")] = {0, 1}
```

The frequency decides which pair wins. The set tells the trainer exactly which words to revisit. Storing ID 0 once is enough even though `banana` contains the pair twice.

| Word | Before | After merging `(a, n)` |
| --- | --- | --- |
| `banana` | `[b, a, n, a, n, a]` | `[b, an, an, a]` |
| `band` | `[b, a, n, d]` | `[b, an, d]` |
| `cab` | `[c, a, b]` | Skipped |

The count for `(b, a)` falls from five to zero, and `(b, an)` appears five times. The newly adjacent pair `(an, an)` appears three times. The trainer leaves the counts contributed by `cab` untouched.

## Keeping the two tables consistent

The trainer counts each distinct word once, weighting each adjacent pair by the word's corpus frequency. It chooses the next merge with a deterministic tie-break.

```python
best_pair = max(pair_frequencies, key=lambda pair: (pair_frequencies[pair], pair))
```

When counts tie, the lexicographically greatest pair of byte strings wins. The trainer then updates the affected words.

1. Take a snapshot of the winning pair's word IDs. Updating the index can change this set during the loop.
2. Subtract each affected word's old weighted pair counts and remove its old index memberships.
3. Scan the word left to right, replacing non-overlapping matches with the concatenated symbol.
4. Add the new weighted counts and restore memberships for the pairs now present. Drop entries with zero count.

Counting and merging have different overlap rules. In `aaaaa`, four adjacent positions contribute to the count for `(a, a)`. A single merge pass consumes each symbol at most once, producing `[aa, aa, a]`. Recounting the affected word handles both cases.

## Cost per merge

Let `P` be the number of active pair types, `S` the total number of symbols across distinct words, and `A` the number of symbols in words containing the winning pair.

| Operation | Full rescan | With the reverse index |
| --- | ---: | ---: |
| Choose the highest-frequency pair with `max` | O(P) | O(P) |
| Visit words and update pair counts | O(S) | O(A) |

These are expected costs with constant-time hash table operations and symbol comparisons. A common pair can still touch nearly every word. For a rare pair, the scan over `P` candidates can cost more than the updates.

The memory cost is one index membership per distinct pair–word combination. Repeated occurrences within a word increase the count without adding more IDs to the set.
