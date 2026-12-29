"""Small helpers shared by several application use cases."""

import hashlib


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()

def reduce_numbers(values, operation):
    if operation == "sum":
        return sum(values)
    if not values:
        return None
    if operation == "mean":
        return sum(values) / len(values)
    if operation == "min":
        return min(values)
    return max(values)

class SearchView:
    """Only the scoped read port reaches the retrieval policy."""

    def __init__(self, app, source_id=None, path=None):
        self._app = app
        self._source_id = source_id
        self._path = path

    def lexical(self, query, limit):
        return self._app._lexical(query, limit, self._source_id, self._path)

    def native_units(self, source_id, path=".", limit=4000):
        return self._app.native_units(source_id, path, limit)

def portable_failure_reason(error):
    """Map portable sandbox failures to safe, non-content diagnostics."""
    message = str(error)
    if "runtime is unavailable" in message:
        return "parser_portable_runtime"
    if "sandbox" in message:
        return "parser_portable_sandbox"
    if "invalid JSON" in message or "invalid object" in message:
        return "parser_portable_output"
    return "parser_portable"
