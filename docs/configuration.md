# Configuration

Run `filemem setup` for the few settings most people need. This page lists all of them.

```bash
filemem config show                                  # every current value
filemem config get harness.max_steps
filemem config set harness.max_steps 60              # saved at once, used by the next question
```

Settings are kept in FileMem's private database, one set per state directory
(`FILEMEM_HOME`). A wrong value is refused and nothing changes. A change of
`server.port`, or of the environment variable that holds a key, takes effect after
`filemem restart`.

**Contents:** [Common setups](#common-setups) · [Answering model](#answering-model) · [API keys](#api-keys) ·
[Reasoning](#reasoning) · [How answers are checked](#how-answers-are-checked) ·
[Limits for one question](#limits-for-one-question) · [Images and page layout](#images-and-page-layout) ·
[Speech](#speech) · [Indexing](#indexing) · [Search, notes and chats](#search-notes-and-chats) ·
[Advanced and experimental](#advanced-and-experimental)

## Common setups

| You want | Set |
| --- | --- |
| Faster answers | `harness.claim_admissibility` = `citation_only` |
| A model that cannot see images | `models.answering.vision` = `false`, `models.vision.backend` = `off` |
| A server that rejects `chat_template_kwargs` | `models.answering.reasoning_mode` = `default` |
| A server that takes one image per request | `models.vision.max_images_per_request` = `1` |
| No speech recognition | `models.asr.backend` = `off` |
| Every recording transcribed while indexing | `ingestion.audio.mode` = `transcribe`, `ingestion.index.mode` = `eager` |
| Chats kept after a restart | `sessions.mode` = `retained` |
| Searches about yourself | `identity.owner` = your name as it appears in your files |

Three settings change others with them:

- A new `models.answering.model` or `models.answering.base_url` resets the
  [reasoning](#reasoning) settings and the two token limits to their defaults. Set the
  model first, then those.
- A new `models.answering.reasoning_mode` resets the two efforts that go with it, to
  `default` and `inherit`.
- A new `models.asr.backend` sets `ingestion.audio.mode` to `off`. Set the backend first.

## Answering model

FileMem needs a Chat Completions-compatible server with tool calling.

| Setting | Default | Values | What it does |
| --- | --- | --- | --- |
| `models.answering.base_url` | `http://127.0.0.1:11434/v1` | URL | Server address. `http` only on this machine; `https` elsewhere |
| `models.answering.model` | empty | text | Model name. Empty means search and reading only |
| `models.answering.api_key_env` | empty | variable name | Environment variable that holds the key, instead of a [saved key](#api-keys) |
| `models.answering.vision` | `true` | `true`, `false` | Whether this model can see images |
| `models.answering.stream` | `true` | `true`, `false` | Receive answers piece by piece |
| `models.answering.stream_usage` | `false` | `true`, `false` | Ask a streaming server for token counts |
| `models.answering.temperature` | `provider_default` | `provider_default`, `0`–`2` | Randomness of answers. The default sends none |
| `models.answering.context_window_tokens` | `0` | `0`, `4096`–`2097152` | Context size. When set, a request that would not fit is not sent. `0` turns this off |
| `models.answering.max_output_tokens` | `0` | `0`, `128`–`32768` | Longest reply. Set it before the context size, which must be larger |
| `models.answering.parallel_tool_calls` | `false` | `true`, `false` | Let the model ask for several tools in one turn. They still run one by one |
| `models.answering.strict_tool_schema` | `false` | `true`, `false` | Ask the server to hold tool calls to their schema. Needs server support |

### API keys

`filemem setup` asks for a key when the server needs one. To change or remove it later, run:

```bash
filemem key
```

The key is saved in `credentials.json` in the state directory. Only your user can read the
file, but it is not encrypted. It is sent only to the exact address it was saved for: after
changing `models.answering.base_url`, enter a key again. `filemem config show` never shows it.

To keep the key out of FileMem, put it in an environment variable and name that variable:

```bash
filemem config set models.answering.api_key_env OPENAI_API_KEY
filemem restart      # the service reads variables when it starts
```

The variable is used even when a key is saved.

## Reasoning

| Setting | Default | Values | What it does |
| --- | --- | --- | --- |
| `models.answering.reasoning_mode` | `chat_template` | `default`, `effort`, `chat_template` | How thinking is controlled. `default`: send nothing. `effort`: send `reasoning_effort`. `chat_template`: send `chat_template_kwargs.enable_thinking`, as Qwen on vLLM expects |
| `models.answering.reasoning_effort` | `default` | `default`; with `effort`, a level; with `chat_template`, `off` or `on` | Thinking while answering. `default` leaves it to the server |
| `models.answering.reasoning_levels` | `low,medium,high` | any of `none`, `minimal`, `low`, `medium`, `high`, `xhigh` | Levels your server accepts in `effort` mode |
| `models.answering.reasoning_schedule` | `fixed` | `fixed`, `adaptive` | `adaptive` skips thinking on turns that can only look for files. Needs `chat_template` |
| `models.answering.review_reasoning_effort` | `off` | `inherit`, or a value allowed for `reasoning_effort` | Thinking while claims are checked |
| `models.vision.reasoning_effort` | `inherit` | `inherit`, or a value allowed for `reasoning_effort` | Thinking while the answering model looks at images |

## How answers are checked

| Setting | Default | Values | What it does |
| --- | --- | --- | --- |
| `harness.claim_admissibility` | `strict` | `strict`, `citation_only`, `evidence_review` | `strict`: each claim must be supported by the text it cites, or it is left out. `citation_only`: answers cite sources that were really read; claims are not checked one by one. `evidence_review`: the model reviews support and coverage together |
| `harness.strict_verifier` | `semantic_adaptive` | `deterministic`, `model`, `semantic_once`, `semantic_adaptive` | How `strict` checks. `deterministic`: by rules, no model call. `model`: rules, then a review by the model. `semantic_once`: the model reviews meaning, claims grouped in few requests. `semantic_adaptive`: the same, and claims already reviewed are not sent again |
| `harness.semantic_review_max_seconds` | `300` | `1`–`1800` | Most time for all reviews of one question |
| `harness.semantic_review_timeout_seconds` | `120` | `1`–`1800` | Most time for one review request |
| `harness.escalation_policy` | `cert_prior` | `certified`, `cert_prior`, `never` | How a closer look is chosen when a claim lacks support. `certified`: by what each method can prove. `cert_prior`: also by which methods supported such claims before. `never`: no closer look at all |
| `harness.strict_partial_synthesis` | `off` | `off`, `labelled` | `labelled` also shows the model's wording of unverified claims, marked as such |
| `harness.ledger_correction_format` | `json_schema` | `json_schema`, `prompt` | How a malformed list of claims is requested again. Use `prompt` if the server has no JSON schema support |
| `harness.publication_gates` | `advisory` | `advisory`, `enforce` | For `citation_only`: point out a gap once and then publish, or hold the answer back |
| `harness.entity_guard` | `true` | `true`, `false` | Honour searches limited to the owner's own events and contacts |
| `models.answering.review_sampling_mode` | `greedy` | `greedy`, `provider_default` | Sampling for reviews. `greedy` gives steadier verdicts |

## Limits for one question

FileMem answers with what it has when a limit is reached, and says what is missing.

| Setting | Default | Values | What it does |
| --- | --- | --- | --- |
| `harness.max_steps` | `100` | `1`–`100` | Model turns |
| `harness.max_tool_calls` | `50` | `1`–`100` | Searches, reads and other tool calls |
| `harness.max_seconds` | `1800` | `5`–`3600` | Total time |
| `harness.finalization_reserve_seconds` | `120` | `0`–`300` | Time kept for writing the answer; at most half of the total |
| `harness.media_max_seconds` | `600` | `0`–`3600` | Time for images, speech, video and page layout |
| `harness.media_reserve_seconds` | `30` | `0`–`300` | Time that media work must leave for the rest |

## Images and page layout

| Setting | Default | Values | What it does |
| --- | --- | --- | --- |
| `models.vision.backend` | `main` | `off`, `main`, `api`, `mineru` | Who looks at images. `main`: the answering model. `api`: another chat model at `models.vision.base_url`. `mineru`: a MinerU server, which reads page layout |
| `models.vision.base_url` | empty | URL | Address of the `api` or `mineru` server. With `main`, an address here is used as a MinerU server for PDF pages |
| `models.vision.model` | empty | text | Model name at that address |
| `models.vision.api_key_env` | empty | variable name | Environment variable that holds its key. A [saved key](#api-keys) is used only when the address is the same |
| `ingestion.vision.mode` | `on_demand` | `on_demand`, `eager` | `eager` describes every image while indexing, which can be slow and costly |
| `models.vision.max_images_per_request` | `8` | `1`–`8` | Images in one request. Lower it to what your server accepts |
| `models.vision.max_inspections_per_run` | `32` | `1`–`128` | Images and pages looked at for one question |
| `models.vision.timeout_sec` | `300` | `10`–`1800` | Most time for one image request |
| `models.vision.max_output_tokens` | `4096` | `128`–`8192` | Longest description |
| `models.vision.detail_mode` | `off` | `off`, `tables`, `pdf_tables` | Zoom in on tables for questions about numbers: in images and PDFs, or in PDFs only |
| `models.vision.sampling_mode` | `provider_default` | `provider_default`, `greedy` | Sampling for descriptions. `greedy` is not available with `mineru` |
| `ingestion.video.ffmpeg_path` | empty | absolute path | A particular `ffmpeg`. Empty finds one |
| `ingestion.video.decode_workers` | `2` | `1`–`4` | Parallel video decoding |

## Speech

| Setting | Default | Values | What it does |
| --- | --- | --- | --- |
| `models.asr.backend` | `builtin` | `off`, `builtin`, `api` | `builtin`: Whisper tiny on this machine; needs the `audio` extra and downloads about 33 MB at first use. `api`: a transcription server |
| `ingestion.audio.mode` | `transcribe` | `off`, `vad`, `transcribe` | What indexing may do with recordings. `vad` only finds where someone speaks |
| `models.asr.language` | `auto` | `auto`, or a code such as `en`, `vi` | Spoken language |
| `models.asr.base_url` | `http://127.0.0.1:8000/v1` | URL | Address for `api` |
| `models.asr.model` | empty | text | Model name for `api` |
| `models.asr.api_key_env` | empty | variable name | Environment variable that holds the key for `api`. A [saved key](#api-keys) is used only when the address is the same |
| `models.asr.local_model_path` | empty | absolute path | Your own model files for `builtin`. Nothing is downloaded then |
| `models.asr.local_workers` | `2` | `1`–`4` | Parallel transcriptions |
| `models.asr.local_threads` | `2` | `1`–`8` | CPU threads for each |
| `models.asr.local_beam_size` | `1` | `1`–`4` | Higher is slower and can be more accurate |
| `models.asr.warmup` | `true` | `true`, `false` | Load the model when the service starts, if it is already downloaded |
| `models.asr.cache_chunks` | `true` | `true`, `false` | Reuse transcripts of identical clips while the service runs |
| `ingestion.audio.vad_model_path` | empty | absolute path | Your own speech detector. Empty uses the bundled one |

## Indexing

| Setting | Default | Values | What it does |
| --- | --- | --- | --- |
| `ingestion.index.mode` | `lazy` | `lazy`, `eager` | `lazy`: indexing a whole source leaves speech and image descriptions until they are needed. `eager`: does them at once. Text in documents is always read |
| `ingestion.watch` | `true` | `true`, `false` | Notice changed files and index them again |
| `ingestion.watch.poll_seconds` | `30` | `1`–`86400` | How often to look for changes |
| `ingestion.parser_backend` | `portable` | `portable`, `legacy` | `portable` needs its extra. `legacy` has basic parsers for fewer formats |
| `ingestion.workers` | `0` | `0`–`64` | Files read in parallel. `0` picks up to 4, from the number of CPUs |
| `ingestion.memory_budget_bytes` | `0` | `0`, or bytes | Fewer files are read in parallel to stay within it. `0` uses the free memory |
| `ingestion.parser_metadata_files` | empty | paths, one per line | Spreadsheets with original dates and places of files, for collections that lost them |
| `ingestion.catalog.gazetteer_path` | empty | path | A GeoNames file, to turn photo coordinates into place names offline |

## Search, notes and chats

| Setting | Default | Values | What it does |
| --- | --- | --- | --- |
| `identity.owner` | empty | text | Your name as it appears in your files, for questions about "me" |
| `sessions.mode` | `session_only` | `session_only`, `retained` | `retained` saves new chats on disk |
| `sessions.retention_days` | `7` | `1`–`365` | How long saved chats are kept |
| `knowledge.retrieval_policy` | `baseline.lexical_diverse` | `baseline.lexical`, `baseline.lexical_diverse` | `lexical_diverse` spreads results over different files |
| `knowledge.memory_policy` | `baseline.assertion` | `baseline.assertion` | Only notes you save are remembered |
| `knowledge.context_policy` | `baseline.evidence_budget` | `baseline.evidence_budget` | How passages are chosen for the model |
| `knowledge.candidate_limit` | `40` | `20`–`100` | Passages considered in one search |
| `knowledge.evidence_chars` | `18000` | `1000`–`18000` | Characters of passages given to the model at once |
| `knowledge.step_context_chars` | `200000` | `40000`–`400000` | Size of a conversation before older results are shortened. Lower it for a small context window |
| `server.port` | `8420` | `1024`–`65535` | Local port of the background service |

## Advanced and experimental

Leave these alone unless you are comparing strategies.

| Setting | Default | Values | What it does |
| --- | --- | --- | --- |
| `harness.strategy` | `tool_calling` | `tool_calling`, `single_pass` | `single_pass` searches once and answers. It cannot be combined with `strict` or `evidence_review` |
| `harness.tool_surface` | `facade` | `facade`, `legacy` | Which set of tools the model sees |
| `harness.prompt_profile` | `core` | `core`, `legacy`, `batch` | Wording of the instructions. `batch` favours reading several files together |
| `harness.skills` | empty | up to 8 names, separated by commas | Your own instruction files from the `skills` folder of the state directory |
| `harness.semantic_verifier` | `false` | `true`, `false` | One extra model check of the final answer. With `strict`, only for the `model` verifier |
| `knowledge.certification_registry_path` | empty | absolute path | Measured reliability of each reading method, instead of the built-in table |
| `knowledge.cell_registry_path` | empty | absolute path | The same, in finer detail |
| `knowledge.certification_dataset_id` | empty | text | Dataset that the reliability file must match |
| `knowledge.certification_reference_observer` | empty | text | Reference reader it must match |
| `knowledge.certification_reference_version` | empty | text | Version of that reader |
| `knowledge.certification_judge_id` | empty | text | Judge it must match |
| `knowledge.certification_judge_version` | empty | text | Version of that judge |
