# Use FileMem from Python

```python
from filemem import FileMem

mem = FileMem("./state/alice")            # one state per user or agent
mem.add_directory("~/Documents/contracts")

for hit in mem.search("renewal notice"):
    print(hit.path, hit.start_line, hit.text)

mem.add("Alice prefers short answers.")
```

FileMem runs inside your program; there is no service to start. Searching, reading and
saving need no model.

## Opening a state

`FileMem(state=None, *, model=None, base_url=None, api_key=None, settings=None, allow_remote=False)`

| Argument | Meaning |
| --- | --- |
| `state` | Private directory for the index, created when missing. Without it, the state of the `filemem` command is used, with the folders already added there |
| `model`, `base_url` | The model for `ask`, and for reading images and scans |
| `api_key` | Key for that server. Kept in memory, never written to disk. Without it, the key saved by `filemem setup` is used when the address is the same |
| `settings` | Any other setting from [Configuration](configuration.md), for example `{"harness.claim_admissibility": "citation_only"}` |
| `allow_remote` | `True` lets FileMem send your questions, memories, and text and images from every added directory to a model on another machine |

A state without a model starts with the choices made in `filemem setup`, if any. Changes are
saved in the state.

## Methods

| Method | Returns |
| --- | --- |
| `add_directory(path, exclude=[...])` | `Directory`: `path`, `files`, `problems`. Accepts a single file too; waits for indexing |
| `directories()` | Paths of the added directories |
| `remove_directory(path)` | Nothing. Your files stay |
| `refresh()` | Nothing. Picks up changed files; also done when a state is opened |
| `search(query, limit=5)` | List of `Passage`: `text`, `path`, `start_line`, `end_line`, `memory_id`. At most 20 |
| `find(name, limit=20)` | Paths of files whose name, path or metadata matches |
| `read(path, start_line=1)` | `Document`: `path`, `text`, `next_line`. Pass `next_line` as `start_line` to continue |
| `ask(question)` | `Answer`: `text`, `citations`. Needs a model and can take minutes |
| `add(text)` | The id of the saved memory |
| `memories()` | List of `Memory`: `id`, `text`, `created` |
| `delete(memory_id)` | Nothing |
| `tools(style)`, `call_tool(name, arguments)` | See below |
| `close()` | Nothing. `with FileMem(...) as mem:` closes by itself |

`search` matches words, not meaning. Problems raise `FileMemError`, also importable from
`filemem`.

## Give the tools to your own agent

`tools()` describes four tools, `search_files`, `find_files`, `read_file` and `save_memory`,
and `call_tool` runs them. With the `openai` package:

```python
messages = [{"role": "user", "content": "When does the lease end?"}]
while True:
    reply = client.chat.completions.create(
        model="your-model", messages=messages, tools=mem.tools(),
    ).choices[0].message
    messages.append(reply)
    if not reply.tool_calls:
        break
    for call in reply.tool_calls:
        messages.append({
            "role": "tool", "tool_call_id": call.id,
            "content": mem.call_tool(call.function.name, call.function.arguments),
        })
print(reply.content)
```

For the Anthropic API use `mem.tools("anthropic")` and `mem.call_tool(block.name, block.input)`.
Mistakes in a call come back as an `error` text, so the model can correct itself.

What `call_tool` returns goes to your model, wherever it runs. `allow_remote` only covers what
FileMem sends by itself.

## Good to know

- Memories are plain text files in a directory next to the state (`alice-memories` above).
  FileMem saves the text as it is; it does not pick facts out of a conversation.
- One program at a time can open a state. Several threads may share one object. If the
  `filemem` service is running on that state, the library uses it.
- Close a state before using it with the command line: `filemem --home ./state/alice`.
- Linux and WSL only.
