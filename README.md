<p align="center">
  <a href="https://github.com/synvo-ai/FileMem">
    <img src="assets/banner.png" width="800px" alt="filemem: Multi-fidelity Memory For Personal Files">
  </a>
</p>

<p align="center">
  <a href="https://mossbee.github.io/">Hoang-Nhat Nguyen</a><sup>1</sup> &nbsp;·&nbsp;
  Nguyen Bao Anh<sup>2</sup> &nbsp;·&nbsp;
  <a href="https://www.mmlab-ntu.com/person/ccloy/">Chen Change Loy</a><sup>1,3</sup>
</p>
<p align="center">
  <sup>1</sup><a href="https://www.ntu.edu.sg/s-lab">S-Lab, Nanyang Technological University</a> &nbsp;·&nbsp;
  <sup>2</sup><a href="https://hus.vnu.edu.vn/">Hanoi University of Science</a> &nbsp;·&nbsp;
  <sup>3</sup><a href="https://synvo.ai/">Synvo AI</a>
</p>
<p align="center"><b>Local-first file memory for people and agents.</b><br>
Point it at your folders. Search them, read them, and get answers that cite the file and the lines.</p>

<p align="center">
  <a href="https://mossbee.github.io/projects/FileMem"><img src="https://img.shields.io/badge/%F0%9F%8C%90-Project_Page-267CB9" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2612.42665"><img src="https://img.shields.io/badge/arXiv-2612.42665-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv paper"></a>
  <img alt="version 0.1.0" src="https://img.shields.io/badge/version-0.1.0-5557B0">
  <a href="LICENSE"><img alt="S-Lab License 1.0" src="https://img.shields.io/badge/license-S--Lab%201.0-00663D"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-46477F?logo=python&logoColor=white">
  <img alt="Linux and WSL" src="https://img.shields.io/badge/platform-Linux%20%7C%20WSL-20213F">
  <img alt="MCP server" src="https://img.shields.io/badge/MCP-server-7474C5">
  <img alt="local-first" src="https://img.shields.io/badge/data-local--first-00734A">
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/configuration.md">Configuration</a> ·
  <a href="#use-it-from-an-agent-mcp">MCP</a> ·
  <a href="#use-it-from-pi">Pi</a> ·
  <a href="#privacy">Privacy</a> ·
  <a href="#evaluate-on-hippocamp">Evaluation</a> ·
  <a href="#citation">Citation</a>
</p>

FileMem keeps an index of the folders you choose in a private local database. It
serves them to a terminal chat, a web page, scripts, and other agents. Your files
are never modified, and nothing outside the folders you add is read.

- **Reads real folders.** PDF, Word, PowerPoint, Excel, CSV, email, calendars,
  notebooks, code and text, plus images, audio and video when you enable them.
- **Looks only as closely as it needs to.** Names and metadata first, then extracted
  text, then page images, speech or video frames when a question calls for them.
- **Cites its answers.** Answers point to the file and the page or lines used.
- **Says what it did not cover.** Partial reads are reported as partial.
- **Works without a model.** Indexing, search and reading need none. Answers need
  a Chat Completions-compatible server with tool calling, local or remote.
- **Lets you take it back.** Remove a source and it stops being searchable at once,
  along with the chats that used it.

## Install

FileMem needs Linux or WSL and Python 3.10 or newer. It is not on PyPI yet, so
install it from a checkout of this repository:

```bash
uv tool install ".[portable]"
filemem --version
```

With pip, inside a virtual environment: `python -m pip install ".[portable]"`.

| Extra | Adds |
| --- | --- |
| `portable` | The default parser for PDF, Office, notebooks and more. Recommended. |
| `vision` | Client for an optional MinerU page-layout server |
| `audio` | Speech detection and local transcription (`audio-gpu` for CUDA) |
| `video` | Frames and sound from video files |

Combine them as needed: `".[portable,vision,audio,video]"`. Without `portable`, setup
chooses the basic parsers.

Install [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) if you can:
documents are then parsed in a sandbox that cannot see the rest of your files.

## Quick start

```bash
filemem        # or fm
```

The first run asks where your model runs, which model to use, how answers should be
checked, and which folder to read. Then it opens the chat. Ollama, vLLM and similar servers
are ready to pick; you can also start without a model and only search. `filemem setup`
brings the questions back at any time.

The same from the command line:

```bash
filemem add ~/Documents/contracts --wait   # choose a folder and index it
filemem search "renewal notice"            # search; no model needed
filemem ask "Which contracts renew before March?"
```

With a model that can see images, FileMem also looks at photos, scanned PDFs, charts and
video frames. Otherwise it reads the text stored in documents and says which PDF pages it
could not look at. With the `audio` extra, recordings are transcribed on this machine.

Every setting, its choices and its default are in [Configuration](docs/configuration.md).

In the terminal chat, `/add` completes folder paths with Tab, the mouse wheel scrolls (`/mouse off`
gives text selection back to the terminal), and `/help` lists every command.

`filemem web` opens the same features in a browser, on this machine only. It prints a link
that signs you in, and opens it when this computer has a desktop. Folders are added by
browsing the computer where FileMem runs; the browser sees folder names only, never the
files in them, and FileMem's own state folder is left out. Settings can be changed
there too, with the descriptions from [Configuration](docs/configuration.md). Run
`filemem --help` for everything else. Add `--json` before a command for
machine-readable output.

## Use it from Python

```python
from filemem import FileMem

mem = FileMem("./state/alice")            # one state per user or agent
mem.add_directory("~/Documents/contracts")

mem.search("renewal notice")              # passages with path and lines
mem.add("Alice prefers short answers.")   # a memory, searchable at once
mem.ask("Which contracts renew before March?")   # needs a model
```

`mem.tools()` and `mem.call_tool(...)` hand FileMem to your own agent loop. All methods and a
complete loop are in [Use FileMem from Python](docs/python.md).

## Use it from an agent (MCP)

`filemem mcp` is an [MCP](https://modelcontextprotocol.io) server over stdio. It
starts the background service if needed. Add it to any MCP client:

```json
{
  "mcpServers": {
    "filemem": { "command": "filemem", "args": ["mcp"] }
  }
}
```

| Tool | What it does |
| --- | --- |
| `list_sources` | Lists the folders and files the agent may use |
| `search_files` | Searches contents; returns passages with path and lines |
| `find_files` | Finds files by name, path or metadata |
| `read_file` | Reads a file's extracted text, section by section |
| `ask_files` | Lets FileMem research a question with its own model and cite the answer |
| `list_notes` | Lists notes saved in FileMem |
| `save_note`, `delete_note` | Change notes; only with `--allow-write` |

The server is read-only unless you say otherwise. Two options narrow or widen it:

- `--source ID` offers only that source; repeat it for more. `ask_files` and the
  notes are then left out, because they draw on everything. `filemem sources list`
  shows the ids.
- `--allow-write` lets the agent save and delete notes. It never allows changing
  your files.

> **The agent sees what it reads.** Passages returned to an MCP client go to that
> client and to whatever model it uses, even a remote one. Use `--source` to share
> only what you mean to share.

## Use it from Pi

The [Pi](https://pi.dev) extension gives Pi the full set of FileMem research tools.
Pi plans and writes; FileMem runs each tool and checks the citations in the final
answer.

```bash
filemem start
pi install ./integrations/pi-filemem
pi "Which renewal notice period applies?"
```

To try it once without installing, and with no other tools available to Pi:

```bash
pi --no-extensions -e ./integrations/pi-filemem --no-builtin-tools --print "Which renewal notice period applies?"
```

Set `FILEMEM_SOURCE_ID` to bind a run to one source, and `FILEMEM_HOME` if you keep
FileMem's state somewhere else.

## Privacy

- FileMem reads only what you add with `filemem add`. Skip parts of a folder with
  `--exclude "private/*"`, or later with `filemem sources exclude`.
- Models on this machine can be used right away. Sending anything to a remote model
  needs your approval, separately for questions, notes and each source:
  `filemem privacy approve`. `filemem privacy local-only` withdraws all of it.
- The database, including extracted text, is stored in `~/.local/state/filemem`, or
  in `FILEMEM_HOME`. It is readable only by your user but is **not encrypted**.
- An API key you type is saved in `credentials.json` next to that database, readable only by
  your user and **not encrypted**. It goes only to the server it was entered for. An
  environment variable works too: see [API keys](docs/configuration.md#api-keys).
- There is no telemetry. The only download FileMem starts itself is the pinned speech
  decoder, the first time you use local transcription.

FileMem has had no independent security audit.

## Evaluate on HippoCamp

FileMem includes a runner for HippoCamp, a benchmark of questions over personal file
collections. The dataset is not included; get it from its authors. Then copy
[`examples/eval-hippocamp.yaml`](examples/eval-hippocamp.yaml), set the paths and
models, and run:

```bash
filemem eval run --config my-eval.yaml --check   # validate, call nothing
filemem eval run --config my-eval.yaml
```

Each run uses its own state and writes `report.md` and `summary.json` with file-level
F1 and, if you enable a judge model, answer scores. The judge rubric is FileMem's own,
so its scores are not comparable to published HippoCamp results. Expected answers are
never shown to the answering side.

## Code layout

```bash
uv sync --locked --extra portable --extra audio --extra vision --extra video
```

| Package | Holds |
| --- | --- |
| `src/filemem/interfaces/` | `cli/`, `tui/`, `library.py`, `mcp.py`, the HTTP server and the daemon |
| `src/filemem/app/` | `Application` and its use cases: `admin/`, `indexing/`, `derived/`, `retrieval/`, `perception/` |
| `src/filemem/agent/` | one answering run: tools, evidence, planning, answers |
| `src/filemem/harness/` | the replaceable tool-calling loop, tool schemas and feedback |
| `src/filemem/knowledge/` | replaceable memory, retrieval and context policies |
| `src/filemem/claims/` | citation grammar and the claim gate |
| `src/filemem/ingestion/` | catalog and extraction; sandboxed parser workers, speech and media |
| `src/filemem/prompts/` | packaged prompts, grouped in `agent/`, `turn/`, `claims/`, `perception/`, `eval/` |
| `src/filemem/evaluation/` | the HippoCamp runner and scoring |
| `src/portable_file_parser/` | the bundled document parser: `formats/`, `details/`, `views/`, `tools/` |

`web/` holds the source of the bundled web page and `integrations/` the Pi extension.

## Citation

If you use FileMem in your research, please cite:

```bibtex
@article{nguyen2026filemem,
  title   = {FileMem: Remembering Personal Files at the Right Level of Detail},
  author  = {Nguyen, Hoang-Nhat and Anh, Nguyen Bao and Loy, Chen Change},
  journal = {arXiv preprint arXiv:2612.42665},
  year    = {2026}
}
```

## License

FileMem is released under the [S-Lab License 1.0](LICENSE) for non-commercial use.
For commercial use or redistribution, contact the contributors.

Some parts keep their own terms. The bundled Silero voice detector is under
[its own licence](src/filemem/ingestion/assets/SILERO-LICENSE.txt). The optional
`portable` extra installs PyMuPDF, which is offered under the AGPL or a commercial
licence; check that this fits before you redistribute a product that includes it.
