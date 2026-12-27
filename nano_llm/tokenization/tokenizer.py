import pickle
import re
from collections.abc import Iterable, Iterator
from functools import lru_cache
from itertools import pairwise

from nano_llm.tokenization.pretokenization_helper import ENCODING, PRETOKEN_PATTERN


class Tokenizer:
    """Byte-level BPE with a bounded, per-instance pre-token cache."""

    CACHE_SIZE = 1024

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab.copy()
        self.merges = merges
        self.special_tokens = list(special_tokens or [])
        self._bytes_to_id = {token: idx for idx, token in self.vocab.items()}
        self._merge_ranks = {pair: rank for rank, pair in enumerate(merges)}

        self._special_ids: dict[str, int] = {}
        next_id = max(self.vocab, default=-1) + 1
        for token in self.special_tokens:
            if not token:
                raise ValueError("Special tokens cannot be empty")
            raw = token.encode(ENCODING)
            if raw not in self._bytes_to_id:
                self.vocab[next_id] = raw
                self._bytes_to_id[raw] = next_id
                next_id += 1
            self._special_ids[token] = self._bytes_to_id[raw]

        self._special_pattern = None
        if self._special_ids:
            ordered = sorted(self._special_ids, key=len, reverse=True)
            self._special_pattern = re.compile("|".join(map(re.escape, ordered)))

        self._encode_cached = lru_cache(maxsize=self.CACHE_SIZE)(self._encode_text_piece)

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None) -> "Tokenizer":
        """Load trusted pickle files written by the BPE trainer."""
        with open(vocab_filepath, "rb") as vocab_file:
            vocab = pickle.load(vocab_file)
        with open(merges_filepath, "rb") as merges_file:
            merges = pickle.load(merges_file)
        return cls(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        """Encode text, preserving each special token as a single ID."""
        return list(self._iter_ids(text))

    def _iter_ids(self, text: str) -> Iterator[int]:
        start = 0
        if self._special_pattern is not None:
            for match in self._special_pattern.finditer(text):
                yield from self._ordinary_ids(text[start:match.start()])
                yield self._special_ids[match.group()]
                start = match.end()
        yield from self._ordinary_ids(text[start:])

    def _ordinary_ids(self, text: str) -> Iterator[int]:
        for match in PRETOKEN_PATTERN.finditer(text):
            yield from self._encode_cached(match.group())

    def _encode_text_piece(self, text: str) -> tuple[int, ...]:
        # Only cache misses need UTF-8 conversion and BPE.
        tokens = [bytes([b]) for b in text.encode(ENCODING)]
        return tuple(self._merge_ids(tokens))

    def encode_pretoken(self, pre_token_bytes_seq: tuple[bytes, ...]) -> list[int]:
        """Encode a single pre-token supplied as byte symbols."""
        return self._merge_ids(list(pre_token_bytes_seq))

    def _merge_ids(self, tokens: list[bytes]) -> list[int]:
        while len(tokens) > 1:
            best_pair = min(
                (pair for pair in pairwise(tokens) if pair in self._merge_ranks),
                key=self._merge_ranks.__getitem__,
                default=None,
            )
            if best_pair is None:
                break

            merged_token = best_pair[0] + best_pair[1]
            merged: list[bytes] = []
            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == best_pair:
                    merged.append(merged_token)
                    i += 2
                else:
                    merged.append(tokens[i])
                    i += 1
            tokens = merged

        return [self._bytes_to_id[token] for token in tokens]

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Yield IDs lazily, treating each input string as an independent unit."""
        for text in iterable:
            yield from self._iter_ids(text)

    def decode(self, token_ids: list[int]) -> str:
        """Decode after joining bytes so Unicode characters can span tokens."""
        raw_bytes = b"".join(self.vocab[token_id] for token_id in token_ids)
        return raw_bytes.decode(ENCODING, errors="replace")
