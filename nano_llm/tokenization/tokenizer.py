from collections.abc import Iterable, Iterator
from itertools import pairwise
import pickle
import re
import logging

from nano_llm.tokenization.pretokenization_helper import ENCODING, PRETOKEN_PATTERN


class Tokenizer:

    NUM_PROCESSES: int = 4

    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        """
        Construct a tokenizer from a given
        vocabulary, list of merges, and (optionally) a list of special tokens. This function should accept
        the following parameters:
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]
        special_tokens: list[str] | None = None

        Tests uv run pytest tests/test_tokenizer.py
        """
        self.vocab = vocab
        self.merges = merges
        self._bytes_to_id: dict[bytes, int] = {pair: token_id for token_id, pair in vocab.items()}
        self.special_tokens = special_tokens or []

        self._special_tokens_set = set(self.special_tokens)
        existing_bytes = set(vocab.values())
        next_id = max(self.vocab.keys(), default=-1) + 1
        for st in self.special_tokens:
            st_bytes = st.encode(ENCODING)
            if st_bytes not in existing_bytes:
                self.vocab[next_id] = st_bytes
                self._bytes_to_id[st_bytes] = next_id

                existing_bytes.add(st_bytes)
                next_id += 1

        self._merge_ranks: dict[tuple[bytes, bytes], int] = {merge: rank for rank, merge in enumerate(merges)}
        self._bpe_cache: dict[tuple[bytes, ...], list[int]] = {}  # Cache for BPE-encoded pre-tokens


    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None) -> "Tokenizer":
        """
        Class method that constructs and returns a Tokenizer from a serialized vocabulary and list of merges (in the
        same format that your BPE training code output) and (optionally) a list of special tokens.
        This method should accept the following additional parameters:
        vocab_filepath: str
        merges_filepath: str
        special_tokens: list[str] | None = None
        special_tokens: list[str] | None = None  
        """

        with open(vocab_filepath, 'rb') as vocab_file:
            vocab = pickle.load(vocab_file)
        with open(merges_filepath, 'rb') as merges_file:
            merges = pickle.load(merges_file)

        return cls(vocab, merges, special_tokens)


    def encode(self, text: str) -> list[int]:
        """Encode an input text into a sequence of token IDs.
        """

        # Split text using pretokenization logic
        if self.special_tokens:
            sorted_tokens = sorted(self.special_tokens, key=len, reverse=True)
            pattern = "(" + "|".join(map(re.escape, sorted_tokens)) + ")"
            chunks = re.split(pattern, text)
        else:
            chunks = [text]

        logging.debug(f"Chunks after pretokenization: {chunks}")

        # split by special separators and encode each pre-token
        result = []
        for chunk in chunks:
            if not chunk:
                continue
            if chunk in self._special_tokens_set:
                result.append(self._bytes_to_id[chunk.encode(ENCODING)])
            else: 
                for match in PRETOKEN_PATTERN.finditer(chunk):
                    pre_token = tuple(bytes([b]) for b in match.group(0).encode(ENCODING))
                    encoded_pretoken = (
                        self._bpe_cache[pre_token]
                        if pre_token in self._bpe_cache
                        else self.encode_pretoken(pre_token)
                    )
                    result.extend(encoded_pretoken)

        return result

    def encode_pretoken(self, pre_token_bytes_seq: tuple[bytes, ...]) -> list[int]:
        """Encode a single pre-token into a sequence of token IDs."""

        original_pretoken = pre_token_bytes_seq
        while len(pre_token_bytes_seq) > 1:
            best_pair = min(
                (pair for pair in pairwise(pre_token_bytes_seq) if pair in self._merge_ranks),
                key = self._merge_ranks.__getitem__,
                default = None,
            )

            if best_pair is None:
                break

            merged: list[bytes] = []
            merged_token = best_pair[0] + best_pair[1]
            i = 0
            while i < len(pre_token_bytes_seq):
                if i < len(pre_token_bytes_seq) - 1 and (pre_token_bytes_seq[i], pre_token_bytes_seq[i + 1]) == best_pair:
                    merged.append(merged_token)
                    i += 2
                else:
                    merged.append(pre_token_bytes_seq[i])
                    i += 1
            
            pre_token_bytes_seq = tuple(merged)

        token_ids = [self._bytes_to_id[b] for b in pre_token_bytes_seq]
        self._bpe_cache[original_pretoken] = token_ids

        return token_ids


    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Given an iterable of
        strings (e.g., a Python file handle), return a generator that lazily yields token IDs. This is
        required for memory-efficient tokenization of large files that we cannot directly load into
        memory.
        """
        for text in iterable:
            yield from self.encode(text)


    def decode(self, token_ids: list[int]) -> str:
        """Decode a sequence of token IDs into text."""
        raw_bytes = b''.join(self.vocab[token_id] for token_id in token_ids)
        return raw_bytes.decode(ENCODING, errors='replace')


if __name__ == "__main__":
    # quick test
    encoded = "🚀".encode(ENCODING)
    print(encoded)
    print(type(encoded))
    for b in encoded:
        print(b, type(b))

    base_vocab = {i: bytes([i]) for i in range(256)}
    tokenizer = Tokenizer(base_vocab, [], [" ", ",", ".", "!", "?", "<|endoftext|>"])
    token_ids = tokenizer.encode("Hello, world!")