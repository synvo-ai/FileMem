"""First-time setup: choose where the model runs, then a folder to read."""

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import typer
from rich.prompt import Confirm, Prompt

from filemem.core.security import absolute
from filemem.errors import FileMemError
from filemem.interfaces import daemon
from filemem.interfaces.cli.common import app, call, config_call, guard, root
from filemem.interfaces.cli.output import console
from filemem.interfaces.text import safe_text
from filemem.providers.credentials import Credentials, validate_key
from filemem.providers.runtime import is_local, validate_endpoint

_DONE = "setup-done"
_MAX_LISTED_MODELS = 20
_QWEN_CONTROLS = {
    "models.answering.reasoning_mode": "chat_template",
    "models.answering.review_reasoning_effort": "off",
}
_NO_CONTROLS = {
    "models.answering.reasoning_mode": "default",
    "models.answering.review_reasoning_effort": "inherit",
}
# label, address to suggest, reasoning settings
_SERVERS = {
    "1": ("Ollama on this computer", "http://127.0.0.1:11434/v1", _NO_CONTROLS),
    "2": ("vLLM on this computer", "http://127.0.0.1:8000/v1", _QWEN_CONTROLS),
    "3": ("Another server on this computer (LM Studio, llama.cpp, ...)",
          "http://127.0.0.1:1234/v1", _NO_CONTROLS),
    "4": ("An online service with a Chat Completions API", "", _NO_CONTROLS),
    "5": ("No model for now: search and read only", None, {}),
}


def _say(text, **style):
    console.print(safe_text(text), markup=False, **style)


def needed(ctx):
    """Whether this state has neither a model nor a finished or skipped setup."""
    return (not (root(ctx) / _DONE).exists()
            and not config_call(ctx, "config")["models.answering.model"])


def _local_models(url, headers):
    """Ask a server on this computer for its models.

    Returns the names, empty if it cannot say, and whether it wants another key.
    """
    try:
        reply = httpx.get(url + "/models", headers=headers, timeout=3, trust_env=False)
        if reply.status_code in {401, 403}:
            return [], True
        reply.raise_for_status()
        names = [row["id"] for row in reply.json()["data"]]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return [], False
    return [name for name in names if isinstance(name, str)][:_MAX_LISTED_MODELS], False


def _ask_address(suggested):
    while True:
        answer = Prompt.ask("Address of the server", default=suggested or None)
        try:
            return validate_endpoint((answer or "").strip())
        except FileMemError as exc:
            _say(str(exc), style="yellow")


def _ask_model(url, names, current):
    if not names:
        if is_local(url):
            _say("The server did not answer with a list of models. You can still type a name "
                 "and start the server later.", style="yellow")
        name = ""
        while not name:
            name = (Prompt.ask("Model name", default=current or None) or "").strip()
        return name
    for number, name in enumerate(names, start=1):
        _say(f"  {number}. {name}")
    answer = Prompt.ask("Model (number or name)", default="1").strip()
    if answer.isdecimal() and 1 <= int(answer) <= len(names):
        return names[int(answer) - 1]
    return answer


@dataclass(frozen=True)
class _Key:
    """How the server gets its key: from a variable, or a typed or saved ``value``."""

    variable: str = ""
    value: str | None = None

    def headers(self):
        value = os.environ.get(self.variable) if self.variable else self.value
        return {"Authorization": f"Bearer {value}"} if value else {}


def _known_key(ctx, url, current):
    """Return the key already configured for this address."""
    if url == current["models.answering.base_url"] and current["models.answering.api_key_env"]:
        return _Key(variable=current["models.answering.api_key_env"])
    try:
        return _Key(value=Credentials(root(ctx)).saved(url))
    except FileMemError as exc:
        _say(str(exc), style="yellow")
        return _Key()


def _usual_variable(url):
    """Name the usual variable of a service: api.openai.com gives OPENAI_API_KEY."""
    labels = urlsplit(url).hostname.split(".")
    return labels[-2].replace("-", "_").upper() + "_API_KEY" if len(labels) > 1 else ""


def ask_key_value():
    """Ask for a key without showing it; None when left empty."""
    while True:
        answer = Prompt.ask("API key (hidden while you type; empty for none)",
                            password=True, default="", show_default=False)
        if not answer.strip():
            return None
        try:
            return validate_key(answer)
        except FileMemError as exc:
            _say(str(exc), style="yellow")


def _ask_key(url, known):
    if known.headers() and Confirm.ask("Keep using the API key set up for this address?", default=True):
        return known
    variable = _usual_variable(url)
    if variable != known.variable and os.environ.get(variable) and Confirm.ask(
            f"Use the key in your {variable} environment variable?", default=True):
        return _Key(variable=variable)
    value = ask_key_value()
    if value is None:
        _say("No key saved. Add one later with: filemem key", style="yellow")
    return _Key(value=value)


def _connect_local(url, key):
    """List the models of a local server, asking for a key only if it wants one."""
    names, refused = _local_models(url, key.headers())
    while refused:
        _say("The server refused the API key." if key.headers() else "The server asks for an API key.",
             style="yellow")
        value = ask_key_value()
        if value is None:
            break
        key = _Key(value=value)
        names, refused = _local_models(url, key.headers())
    return names, key


def _model_settings(ctx, choice, current):
    """Ask about the model; return the settings and the key to save."""
    _, suggested, controls = _SERVERS[choice]
    url = suggested if choice == "1" else _ask_address(suggested)
    names, key = [], _known_key(ctx, url, current)
    if is_local(url):
        names, key = _connect_local(url, key)
    else:
        key = _ask_key(url, key)
    model = _ask_model(url, names, current["models.answering.model"])
    vision = Confirm.ask("Can this model see images?", default=True)
    _say("How should answers be checked?")
    _say("  1. Thorough: every claim is checked against your files; slower")
    _say("  2. Fast: answers cite their sources, without a check of each claim")
    style = Prompt.ask("Choose", choices=["1", "2"], default="1")
    return {
        "models.answering.base_url": url,
        "models.answering.model": model,
        "models.answering.api_key_env": key.variable,
        **controls,
        "models.answering.vision": vision,
        "models.vision.backend": "main" if vision else "off",
        "harness.claim_admissibility": "strict" if style == "1" else "citation_only",
    }, key.value


def _installed_settings():
    """Turn off what was not installed, so that it cannot fail later."""
    values = {}
    if importlib.util.find_spec("fitz") is None:
        values["ingestion.parser_backend"] = "legacy"
        _say("The portable extra is not installed, so basic document parsers are used. After "
             "installing it: filemem config set ingestion.parser_backend portable", style="yellow")
    if importlib.util.find_spec("onnxruntime") is None:
        values["models.asr.backend"] = "off"
        _say("The audio extra is not installed, so recordings are not transcribed. After "
             "installing it: filemem config set models.asr.backend builtin", style="yellow")
    return values


def _add_folder(ctx, settings):
    answer = Prompt.ask("Folder to read (empty to do it later)", default="", show_default=False).strip()
    if not answer:
        _say("Add one later with: filemem add FOLDER")
        return
    try:
        added = call(ctx, "add", path=str(absolute(Path(answer).expanduser())), excludes=[], wait=False)
    except FileMemError as exc:
        _say(f"{exc} Add it later with: filemem add FOLDER", style="yellow")
        return
    _say("Added. Indexing continues in the background; your files are never changed.")
    url = settings["models.answering.base_url"]
    if settings["models.answering.model"] and not is_local(url):
        _offer_disclosure(ctx, added["source_id"], url)


def _offer_disclosure(ctx, source_id, url):
    """Ask once for what a remote model needs; nothing is sent without it."""
    host = urlsplit(url).hostname
    if not Confirm.ask(
            f"Allow FileMem to send your questions, your notes, and text and images from this "
            f"folder (also files added later) to {host}?", default=False):
        _say("Nothing will be sent. Allow it later with filemem privacy approve.")
        return
    for subject in ("queries", "memories", source_id):
        call(ctx, "privacy", approve=subject, expected_destination=url)
    vision = call(ctx, "vision_privacy")
    if vision["backend"] == "main" and config_call(ctx, "config")["models.answering.vision"]:
        call(ctx, "vision_privacy", source_id=source_id, approve=True,
             expected_destination=vision["endpoint"], expected_model=vision["model"])


def _store_key(ctx, url, value):
    """Save the key for this address, or remove one that is no longer used."""
    daemon.prepare(root(ctx))
    if value is None:
        Credentials(root(ctx)).remove()
    else:
        Credentials(root(ctx)).save(url, value)


def run_setup(ctx):
    """Ask the few questions FileMem needs and save the answers."""
    if not sys.stdin.isatty():
        raise FileMemError(
            "Interactive setup needs a terminal. Use filemem config set for automation.")
    current = config_call(ctx, "config")
    _say("FileMem setup", style="bold")
    _say("Press Enter to accept a suggestion. Run filemem setup to change this later.\n", style="dim")
    _say("Where does your model run?")
    for number, (label, *_) in _SERVERS.items():
        _say(f"  {number}. {label}")
    choice = Prompt.ask("Choose", choices=list(_SERVERS), default="1")
    values = _installed_settings()
    key = None
    if choice != "5":
        answers, key = _model_settings(ctx, choice, current)
        values.update(answers)
    elif current["models.answering.model"]:
        values["models.answering.model"] = ""
    if values:
        config_call(ctx, "configure", values=values)
    if choice != "5":
        _store_key(ctx, values["models.answering.base_url"], key)
    if values.get("models.answering.api_key_env") and daemon.running(root(ctx)):
        # The service reads keys from the environment it was started in.
        daemon.stop(root(ctx))
    _add_folder(ctx, {**current, **values})
    daemon.prepare(root(ctx))
    (root(ctx) / _DONE).touch(mode=0o600)
    _say("\nReady. Try: filemem search \"some words\"" + (
        ", or just filemem to chat." if choice != "5" else "."), style="green")


@app.command()
@guard
def setup(ctx: typer.Context):
    """Choose a model and a folder; run it again at any time."""
    run_setup(ctx)


@app.command()
@guard
def key(ctx: typer.Context):
    """Save the API key of the answering model, or remove it by leaving it empty."""
    if not sys.stdin.isatty():
        raise FileMemError(
            "Typing a key needs a terminal. For automation, name an environment variable in "
            "models.answering.api_key_env.")
    settings = config_call(ctx, "config")
    url = settings["models.answering.base_url"]
    _say(f"For {url}. Kept in a file only you can read, not encrypted.", style="dim")
    value = ask_key_value()
    _store_key(ctx, url, value)
    if settings["models.answering.api_key_env"]:
        config_call(ctx, "configure", values={"models.answering.api_key_env": ""})
    _say("Saved. It is used from the next question on." if value else "No key is saved now.")
