"""API keys for model servers, each tied to the one address it was given for."""

import json
import os
import stat
import tempfile

from filemem.errors import FileMemError

# The name also matches a default exclusion, so it is never indexed as a source.
_FILE = "credentials.json"
_MAX_FILE_BYTES = 16384
_MAX_KEY_LENGTH = 4096


def validate_key(value):
    """Return a key that is safe to place in an HTTP header."""
    key = value.strip() if isinstance(value, str) else ""
    if not key or len(key) > _MAX_KEY_LENGTH or not all("!" <= character <= "~" for character in key):
        raise FileMemError("An API key is one line of letters, digits and symbols, without spaces.")
    return key


class Credentials:
    """Keys of one state: given in memory, named in the environment, or saved in a file.

    The file is readable only by its owner and is not encrypted. It is read for
    every request, so a new key needs no restart.
    """

    def __init__(self, root=None):
        self._path = root / _FILE if root is not None else None
        self._given = None

    def give(self, base_url, key):
        """Use a key for this address without writing it to disk."""
        self._given = (base_url, validate_key(key))

    def save(self, base_url, key):
        """Replace the saved key."""
        content = json.dumps({"base_url": base_url, "key": validate_key(key)})
        # mkstemp creates the file readable and writable by the owner only.
        descriptor, temporary = tempfile.mkstemp(prefix=_FILE + ".", dir=self._path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self._path)
        except BaseException:
            os.unlink(temporary)
            raise

    def remove(self):
        """Forget the saved key; tell whether there was one."""
        try:
            self._path.unlink()
        except FileNotFoundError:
            return False
        return True

    def saved(self, base_url):
        """Return the key saved for exactly this address, or None."""
        if self._path is None:
            return None
        try:
            descriptor = os.open(self._path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise FileMemError("The saved API key cannot be read. Run filemem key.") from exc
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise FileMemError(
                    "The saved API key can be read by others, so it is not used. Run filemem key.",
                    "permission_denied", 4)
            content = stream.read(_MAX_FILE_BYTES)
        try:
            record = json.loads(content)
            return validate_key(record["key"]) if record["base_url"] == base_url else None
        except (ValueError, KeyError, TypeError) as exc:
            raise FileMemError("The saved API key is damaged. Run filemem key.") from exc

    def headers(self, base_url, variable="", code="invalid_input", exit_code=2):
        """Return the authorization header for a server; empty when it has no key."""
        if self._given and self._given[0] == base_url:
            key = self._given[1]
        elif variable:
            key = os.environ.get(variable)
            if not key:
                raise FileMemError(
                    f"The API key variable {variable} is not set where FileMem runs. "
                    "Set it and run filemem restart, or save the key with filemem key.",
                    code, exit_code)
        else:
            key = self.saved(base_url)
        return {"Authorization": "Bearer " + key} if key else {}
