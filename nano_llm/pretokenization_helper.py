from collections import defaultdict
from itertools import pairwise
from multiprocessing import Pool
import os
import regex as re
from typing import BinaryIO


PRETOKEN_PATTERN: re.Pattern = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)
ENCODING:str = "utf-8"

def process_chunk(
        input_path: str,
        start: int,
        end: int,
        special_tokens: list[str]
) -> dict[tuple[bytes, ...], int]:

    with open(input_path, 'rb') as file:
        file.seek(start)
        chunk = file.read(end - start).decode("utf-8")

    return count_pre_token_frequencies(chunk, special_tokens)

def count_pre_token_frequencies(input_str: str, special_tokens: list[str]) -> dict[tuple[bytes, ...], int]:
    
    if special_tokens:
        sorted_tokens = sorted(special_tokens, key=len, reverse=True)
        pattern = "|".join(map(re.escape, sorted_tokens))
        chunks = re.split(pattern, input_str)
    else:
        chunks = [input_str]
    
    # count pre-token frequencies
    pre_token_frequencies: dict[tuple[bytes, ...], int] = defaultdict(int)
    for chunk in chunks:
        for match in PRETOKEN_PATTERN.findall(chunk):
            bytes_tuple = tuple(bytes([b]) for b in match.encode(ENCODING))
            pre_token_frequencies[bytes_tuple] += 1

    return pre_token_frequencies

def parallel_process_pre_token_frequencies(input_path: str | os.PathLike, special_tokens: list[str], num_processes: int | None = 1, num_chunks: int | None = 1, end_of_text_delimiter: bytes | None = b"<|endoftext|>") -> dict[tuple[bytes, ...], int]:
    
    with open(input_path, 'rb') as file:
        boundaries = find_chunk_boundaries(file, num_chunks, end_of_text_delimiter)

        tasks = []
        for start, end in pairwise(boundaries):
            tasks.append((input_path, start, end, special_tokens))

        with Pool(processes=num_processes) as pool:
            results = pool.starmap(process_chunk, tasks)

        pre_token_frequencies: dict[tuple[bytes, ...], int] = defaultdict(int)

        for result in results:
            for pre_token, frequency in result.items():
                pre_token_frequencies[pre_token] += frequency

        return pre_token_frequencies

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))