"""Terminal-safe, non-markup text shared by CLI and full-screen UI."""

import re


def safe_text(text: str) -> str:
    text = re.sub(r"\x1b\][^\x07]*(?:\x07|\x1b\\)", "", text)
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    return "".join(
        c for c in text if c in "\n\t" or (ord(c) >= 32 and not 127 <= ord(c) <= 159)
    )
