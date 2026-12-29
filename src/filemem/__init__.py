"""FileMem: local-first evidence and memory."""

__version__ = "0.1.0"
__all__ = ["FileMem", "FileMemError"]


def __getattr__(name):
    # Loaded on first use: the command line does not need the library.
    if name == "FileMem":
        from filemem.interfaces.library import FileMem
        return FileMem
    if name == "FileMemError":
        from filemem.errors import FileMemError
        return FileMemError
    raise AttributeError(f"module 'filemem' has no attribute {name!r}")
