from nano_llm.tokenization.train_tokenization import train_bpe
from time import perf_counter
import logging

logging.basicConfig(level=logging.INFO)
start = perf_counter()

vocab, merges = train_bpe("nano_llm/TinyStoriesV2-GPT4-train.txt", 10_000, ["<|endoftext|>"])
logging.debug(f"Vocabulary: {vocab}")

logging.info(f"Training time: {perf_counter() - start:.2f}s")

# find longest token
logging.info(f"Longest token:{max(vocab.values(), key = len)}")

 