from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

from nano_llm.tokenization.pretokenization_helper import ENCODING, parallel_process_pre_token_frequencies

Pair = tuple[bytes, bytes]

@dataclass
class Word:
    tokens: tuple[bytes, ...]
    frequency: int

END_OF_TEXT_DELIMITER: bytes = b"<|endoftext|>"
NUM_PROCESSES: int = 4
NUM_CHUNKS: int = 64


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    pre_token_frequencies = parallel_process_pre_token_frequencies(input_path, special_tokens, NUM_PROCESSES, NUM_CHUNKS, END_OF_TEXT_DELIMITER)

    words = [
        Word(tokens, frequency) for tokens, frequency in pre_token_frequencies.items()
    ]

    # initialize vocabulary: 256 bytes and special tokens
    vocab = {}
    MAX_BYTES = 256
    for i in range(MAX_BYTES):
        vocab[i] = bytes([i])

    for special_token in special_tokens:
        vocab[len(vocab)] = special_token.encode(ENCODING)
    
    # initialize frequency map and merges list
    pair_frequencies: dict[Pair, int] = defaultdict(int)
    pair_to_word_id: dict[Pair, set[int]] = defaultdict(set)
    merges: list[tuple[bytes, ...]] = []

    for word_id in range(len(words)):
        update_pair_frequencies(word_id, 1, words, pair_frequencies, pair_to_word_id)

    # while vocabulary size is lower than a target:
    while len(vocab) < vocab_size and pair_frequencies:
        # calculate most frequent pairings, pick lexicographically highest
        best_pair = max(pair_frequencies, key = lambda pair: (pair_frequencies[pair], pair))

        # update affected merge counts (do it efficiently, using reverse index)
        for word_id in pair_to_word_id[best_pair].copy():
            update_pair_frequencies(word_id, -1, words, pair_frequencies, pair_to_word_id)
            words[word_id].tokens = merge(words[word_id].tokens, best_pair)
            update_pair_frequencies(word_id, 1, words, pair_frequencies, pair_to_word_id)

        # update vocabulary 
        vocab[len(vocab)] = best_pair[0] + best_pair[1]
        # update merges list
        merges.append(best_pair)

    # return result 
    return (vocab, merges)

def update_pair_frequencies(word_id: int, delta: int, words: list[Word], pair_frequencies: dict[Pair, int], pair_to_word_id: dict[Pair, set[int]]) -> None:
    word = words[word_id]

    for pair in pairwise(word.tokens):
        pair_frequencies[pair] += delta * word.frequency

        if delta > 0:
            pair_to_word_id[pair].add(word_id)
        else:
            pair_to_word_id[pair].discard(word_id)


        if pair_frequencies[pair] == 0:
            del pair_frequencies[pair]
            del  pair_to_word_id[pair]


def merge(tokens: tuple[bytes, ...], pair: Pair) -> tuple[bytes, ...]:
    result: list[bytes] = []
    merged_token = pair[0] + pair[1]

    i = 0
    while i < len(tokens):
        if tokens[i:i + 2] == pair:
            result.append(merged_token)
            i += 2
        else:
            result.append(tokens[i])
            i += 1

    return tuple(result)