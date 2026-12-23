import importlib.metadata

try:
    __version__ = importlib.metadata.version("nano_llm")
except importlib.metadata.PackageNotFoundError:
    pass
