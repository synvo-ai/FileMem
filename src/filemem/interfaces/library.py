"""FileMem as a Python library: ``from filemem import FileMem``.

The state is opened inside the calling process, so nothing is left running. When
the background service already owns the state, its operations are used instead.
"""

import json
import os
import re
import sqlite3
import uuid
import weakref
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from filemem.core.security import absolute, within
from filemem.errors import FileMemError
from filemem.interfaces import daemon
from filemem.providers.credentials import Credentials
from filemem.providers.runtime import is_local

_MODEL = "models.answering.model"
_BASE_URL = "models.answering.base_url"
# These belong to one state and are not copied from the user's own setup.
_NOT_COPIED = {"server.port", "identity.owner", "ingestion.parser_metadata_files"}
_MEMORY_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
_INDEX_TIMEOUT_SECONDS = 3600
_MAX_RESULTS = 20


@dataclass(frozen=True)
class Passage:
    """A piece of a file or of a saved memory."""

    text: str
    path: str
    start_line: int
    end_line: int
    memory_id: str | None = None


@dataclass(frozen=True)
class Document:
    """Extracted text of one file; ``next_line`` continues it, or is None at the end."""

    path: str
    text: str
    next_line: int | None


@dataclass(frozen=True)
class Answer:
    """An answer with the passages it cites, in the order of their [n] labels."""

    text: str
    citations: tuple[Passage, ...]

    def __str__(self):
        return self.text


@dataclass(frozen=True)
class Memory:
    """A text saved with ``add``."""

    id: str
    text: str
    created: str


@dataclass(frozen=True)
class Directory:
    """An added directory or file, and what could not be read in it."""

    path: str
    files: int
    problems: tuple[str, ...] = ()


def _tool(name, description, properties, required):
    return {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required,
        "additionalProperties": False}}


_TEXT = {"type": "string"}
_TOOLS = (
    _tool("search_files", "Search the user's files and saved memories by words. Returns passages "
          "with path and lines. Try other words when nothing fits.",
          {"query": _TEXT, "limit": {"type": "integer", "minimum": 1, "maximum": _MAX_RESULTS}}, ["query"]),
    _tool("find_files", "Find files by part of their name or path.", {"name": _TEXT}, ["name"]),
    _tool("read_file", "Read the text of one file. Pass next_line as start_line to continue.",
          {"path": _TEXT, "start_line": {"type": "integer", "minimum": 1}}, ["path"]),
    _tool("save_memory", "Save one lasting fact about the user or the task, in a full sentence.",
          {"text": _TEXT}, ["text"]),
)


def _user_settings():
    """Settings chosen with ``filemem setup``, read without opening that state."""
    database = daemon.state_root() / "state.sqlite3"
    if not database.is_file():
        return {}
    try:
        connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=1)
        try:
            rows = connection.execute("SELECT key, value FROM settings").fetchall()
        finally:
            connection.close()
        return {key: json.loads(value) for key, value in rows
                if key not in _NOT_COPIED and not key.startswith("approval.")}
    except (sqlite3.Error, ValueError):
        return {}


class _Embedded:
    """The application inside this process."""

    def __init__(self, root):
        from filemem.app.application import Application

        self._ownership = daemon.ownership(root)
        self._ownership.__enter__()
        try:
            self._application = Application(root)
        except BaseException:
            self._ownership.__exit__(None, None, None)
            raise

    def __call__(self, operation, **args):
        return getattr(self._application, operation)(**args)

    def give_key(self, url, key):
        self._application.credentials.give(url, key)

    def close(self):
        try:
            self._application.close()
        finally:
            self._ownership.__exit__(None, None, None)


class _Service:
    """The application inside the running background service."""

    def __init__(self, root):
        self._root = root

    def __call__(self, operation, **args):
        timeout = _INDEX_TIMEOUT_SECONDS if operation in {"add", "index"} else None
        return daemon.rpc(self._root, operation, args, timeout=timeout)

    def give_key(self, url, key):
        raise FileMemError(
            "The FileMem service is running on this state, so api_key cannot be passed to it. "
            "Save the key with filemem key, or stop the service.", "unsupported", 6)

    def close(self):
        pass


def _open(root):
    daemon.prepare(root)
    return _Service(root) if daemon.running(root) else _Embedded(root)


def _field(item, name):
    """Read a field of evidence, which the service returns as JSON."""
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


class FileMem:
    """Search, read and remember for an agent.

        mem = FileMem("./agent-state")
        mem.add_directory("~/Documents/contracts")
        mem.search("renewal notice")

    ``state`` is the private directory that holds the index. Use one per user or
    agent: nothing is shared between them. Without it, the state of the
    ``filemem`` command is used, with the folders already added there.

    A new state starts with the settings chosen in ``filemem setup``; ``settings``
    changes any of them. Text and images go to a model on another machine only
    with ``allow_remote=True``. ``api_key`` is kept in memory only. One object may be used from several threads.
    """

    def __init__(self, state=None, *, model=None, base_url=None, api_key=None,
                 settings=None, allow_remote=False):
        self.state = absolute(os.fspath(state)) if state is not None else daemon.state_root()
        self._memories = self.state.with_name(self.state.name + "-memories")
        self._allow_remote = allow_remote
        self._call = _open(self.state)
        self._finalizer = weakref.finalize(self, self._call.close)
        try:
            self._configure(model, base_url, settings or {})
            self._use_key(api_key)
            self.refresh()
            self._approve_remote()
        except BaseException:
            self.close()
            raise

    def _configure(self, model, base_url, settings):
        current = self._call("config")
        wanted = {}
        if not current[_MODEL] and self.state != daemon.state_root():
            wanted.update(_user_settings())
        wanted.update(settings)
        if model is not None:
            wanted[_MODEL] = model
        if base_url is not None:
            wanted[_BASE_URL] = base_url
        changed = {key: value for key, value in wanted.items()
                   if key not in current or current[key] != value}
        if changed:
            # A new model or server resets its related settings, so name those too.
            related = {key: value for key, value in wanted.items()
                       if key.startswith("models.answering.") and value not in ("", None)}
            self._call("configure", values={**related, **changed})

    def _use_key(self, api_key):
        """Use the caller's key, or the user's own key for the same address."""
        settings = self._call("config")
        url = settings[_BASE_URL]
        if api_key is None:
            if (self.state == daemon.state_root() or isinstance(self._call, _Service)
                    or settings["models.answering.api_key_env"] or Credentials(self.state).saved(url)):
                return
            api_key = Credentials(daemon.state_root()).saved(url)
        if api_key is not None:
            self._call.give_key(url, api_key)

    def _approve_remote(self):
        """Pass on the caller's consent to send data to the configured model."""
        settings = self._call("config")
        url = settings[_BASE_URL]
        if not self._allow_remote or not settings[_MODEL] or is_local(url):
            return
        sources = [row["id"] for row in self._sources()]
        for subject in ("queries", "memories", *sources):
            self._call("privacy", approve=subject, expected_destination=url)
        if settings["models.vision.backend"] == "main" and settings["models.answering.vision"]:
            for source_id in sources:
                self._call("vision_privacy", source_id=source_id, approve=True,
                           expected_destination=url, expected_model=settings[_MODEL])

    def _sources(self):
        return [row for row in self._call("sources") if row["active"]]

    def _add_source(self, path, exclude=()):
        report = self._call("add", path=str(path), excludes=list(exclude), wait=True)
        if "index" not in report:
            report["index"] = self._call("index", source_id=report["source_id"])
        self._approve_remote()
        return report

    def _locate(self, path):
        """Return the source and relative path of a file."""
        target = Path(os.path.expanduser(os.fspath(path)))
        inside = []
        for row in self._sources():
            root = Path(row["root"])
            if target.is_absolute():
                if within(target, root):
                    inside.append((row["id"], "." if target == root else str(target.relative_to(root))))
            elif (root / target).is_file():
                inside.append((row["id"], str(target)))
        if len(inside) == 1:
            return inside[0]
        raise FileMemError(
            "Several added directories hold this path; pass the absolute path." if inside
            else "This file is not in an added directory.", "invalid_input", 2)

    # Directories

    def add_directory(self, path, *, exclude=()):
        """Index a directory, or a single file, and keep it searchable.

        ``exclude`` takes patterns such as ``"private/*"``. The call returns when
        indexing is done. Files are never changed.
        """
        report = self._add_source(absolute(os.fspath(path)), exclude)
        index = report["index"]["sources"][0]
        return Directory(report["root"], index["cataloged_files"], tuple(
            f"{issue['path']}: {issue['reason']}" for issue in index["issues"]
            if issue["reason"] != "extraction_warnings"))

    def directories(self):
        """List the paths of the added directories."""
        return [row["root"] for row in self._sources() if row["root"] != str(self._memories)]

    def remove_directory(self, path):
        """Stop using a directory. Its files stay where they are."""
        wanted = str(absolute(os.fspath(path)))
        for row in self._sources():
            if row["root"] == wanted:
                self._call("remove", source_id=row["id"])
                return
        raise FileMemError("This directory was not added.", "invalid_input", 2)

    def refresh(self):
        """Pick up files that were added, changed or deleted. Runs when a state is opened."""
        if self._sources():
            self._call("index")

    # Files

    def search(self, query, limit=5):
        """Return the passages that best match the words of ``query``."""
        return [self._passage(hit) for hit in self._call("search", query=query, limit=limit)["hits"]]

    def find(self, name, limit=20):
        """Return the paths of files whose name, path or metadata contains ``name``."""
        roots = {row["id"]: Path(row["root"]) for row in self._sources()}
        found = self._call("search_catalog", query=name, limit=limit)["items"]
        return [str(roots[item["source_id"]] / item["path"]) for item in found]

    def read(self, path, start_line=1, sections=5):
        """Read extracted text of a file, ``sections`` (1-10) pieces at a time."""
        source_id, relative = self._locate(path)
        result = self._call("read_document", source_id=source_id, path=relative,
                            start_line=start_line, limit=sections)
        return Document(str(path), "\n".join(_field(item, "text") for item in result["evidence"]),
                        result.get("next_start_line"))

    def ask(self, question):
        """Let FileMem research a question with its own model. This can take minutes."""
        result = self._call("ask", question=question)
        return Answer(result["answer"], tuple(self._passage(item) for item in result["citations"]))

    # Memories

    def add(self, text):
        """Save a text, searchable at once like any file. Returns its id."""
        if not isinstance(text, str) or not text.strip():
            raise FileMemError("A memory needs some text.", "invalid_input", 2)
        self._memories.mkdir(mode=0o700, parents=True, exist_ok=True)
        memory_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
        path = self._memories / f"{memory_id}.md"
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with open(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        self._index_memory(path)
        return memory_id

    def _index_memory(self, path):
        for row in self._sources():
            if row["root"] == str(self._memories):
                self._call("index", source_id=row["id"], paths=[path.name])
                return
        self._add_source(self._memories)

    def memories(self):
        """List saved memories, oldest first."""
        return [
            Memory(path.stem, path.read_text(encoding="utf-8"),
                   datetime.strptime(path.stem[:15], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc).isoformat())
            for path in sorted(self._memories.glob("*.md")) if _MEMORY_ID.fullmatch(path.stem)]

    def delete(self, memory_id):
        """Delete one memory by its id."""
        path = self._memories / f"{memory_id}.md"
        if not _MEMORY_ID.fullmatch(str(memory_id)) or not path.is_file():
            raise FileMemError("Unknown memory id.", "invalid_input", 2)
        path.unlink()
        self._index_memory(path)

    def _passage(self, item):
        path = Path(_field(item, "path"))
        return Passage(
            _field(item, "text") or "", str(path), _field(item, "start_line"), _field(item, "end_line"),
            path.stem if path.parent == self._memories else None)

    # Tools for a model

    def tools(self, style="openai"):
        """Describe FileMem's tools for a model, in ``openai`` or ``anthropic`` form."""
        if style == "openai":
            return [{"type": "function", "function": tool} for tool in _TOOLS]
        if style == "anthropic":
            return [{"name": tool["name"], "description": tool["description"],
                     "input_schema": tool["parameters"]} for tool in _TOOLS]
        raise FileMemError("Tool style must be openai or anthropic.", "invalid_input", 2)

    def call_tool(self, name, arguments):
        """Run a tool call of a model and return JSON text for it.

        ``arguments`` is a dict or JSON text. A wrong call returns an ``error``
        that the model can read and correct.
        """
        actions = {
            "search_files": lambda query, limit=5: [asdict(hit) for hit in self.search(query, limit)],
            "find_files": lambda name: self.find(name),
            "read_file": lambda path, start_line=1: asdict(self.read(path, start_line)),
            "save_memory": lambda text: {"memory_id": self.add(text)},
        }
        try:
            if name not in actions:
                raise FileMemError(f"Unknown tool: {name}")
            values = json.loads(arguments) if isinstance(arguments, str) else arguments
            result = actions[name](**(values or {}))
        except TypeError:
            result = {"error": f"Wrong arguments for {name}; follow its parameter schema."}
        except (FileMemError, ValueError) as error:
            result = {"error": str(error)}
        return json.dumps(result, ensure_ascii=False)

    def close(self):
        """Release the state so that another process can open it."""
        self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
