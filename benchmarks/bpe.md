# BPE training runs

[Back to nano-llm](../README.md) · [Memory investigation](../docs/optimizations/tokenizer_memory.md)

The full TinyStories training job completed in **308.95 seconds** after earlier attempts lost Python workers to the Linux out-of-memory killer. The completed runs below measure the time to learn a byte-level BPE vocabulary and merge order.

## Recorded results

| Input | Training time | Longest token reported by the script |
| --- | ---: | --- |
| TinyStories, training split | 308.95 s | `b' accomplishment'` |
| OpenWebText, validation split | 976.33 s | `b'--------------------------------'` |

An earlier TinyStories validation run took **about 22 seconds**. This was a quick check on a smaller file before the full training run.

Each time comes from a single run. The inputs differ, and the 22-second run predates the memory changes. These results establish which workloads completed and how long each took. They do not isolate the speedup of any individual optimization.

### TinyStories training log

```text
INFO:root:Training time: 308.95s
INFO:root:Longest token:b' accomplishment'
```

The leading space is part of the token. The pre-tokenization pattern allows a word to absorb one preceding space, so the byte sequence can survive as a single vocabulary entry.

### OpenWebText validation log

```text
INFO:root:Training time: 976.33s
INFO:root:Longest token:b'--------------------------------'
```

The token contains 32 hyphens. The regex groups consecutive punctuation, so BPE can repeatedly merge adjacent hyphens within a single pre-token. A repeated separator can become a long vocabulary entry without crossing a document boundary.

## Training scripts

Use the [CS336 dataset download instructions](https://github.com/stanford-cs336/assignment1-basics#download-data) to obtain the input files. OpenWebText comes compressed. The trainer reads the decompressed text.

| Script | Input for the recorded run |
| --- | --- |
| `nano_llm/train_small_scale.py` | `TinyStoriesV2-GPT4-train.txt` |
| `nano_llm/train_large_scale.py` | `owt_valid.txt` |

For the smaller TinyStories check, use `TinyStoriesV2-GPT4-valid.txt`. The OpenWebText result covers only the validation file. The full OpenWebText training split is a separate workload.

Run the [commands in the README](../README.md#run-locally) after checking the input path in each script. The CS336 reference settings use vocabulary targets of 10,000 entries for TinyStories and 32,000 for OpenWebText. The saved logs record elapsed time and the longest token only.

## Measurement context

The development environment used WSL2. During troubleshooting, `nproc` reported 12 logical CPUs and `free -h` showed 7.7 GiB of RAM and 2.0 GiB of swap. These figures describe the environment. The successful runs did not log peak memory, per-stage timings or the final process and chunk counts.

The [memory investigation](../docs/optimizations/tokenizer_memory.md) explains why elapsed time on the stalled attempt cannot serve as a baseline.
