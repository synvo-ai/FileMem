"""Strict evaluation configuration and evaluator-only HippoCamp labels."""

import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath

from filemem.errors import FileMemError
from filemem.providers.runtime import validate_endpoint
from filemem.core.security import no_links


def fail(message):
    raise FileMemError(message, "eval_config", 2)


def mapping(value, allowed, required=()):
    if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
        fail("Invalid evaluation fields; consult the evaluation YAML example.")
    return value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def bounded_text(value, maximum=4000):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum or "\x00" in value:
        fail("Evaluation contains an empty, oversized or invalid text field.")
    return value


def read_json(path, limit=32 * 1024 * 1024):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON field")
            result[key] = value
        return result

    try:
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            fail("Evaluation JSON exceeds its size limit.")
        return json.loads(raw, object_pairs_hook=unique)
    except (ValueError, RecursionError) as exc:
        raise FileMemError("Invalid evaluation JSON.", "eval_config", 2) from exc


def location(base, raw, *, exists=True):
    path = Path(os.path.abspath(base / bounded_text(raw)))
    if not no_links(path):
        fail("Evaluation paths must not contain symlinks.")
    if exists and not path.exists():
        fail(f"Evaluation path does not exist: {path}")
    return path


def relative_file(raw):
    value = bounded_text(raw).replace("\\", "/")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or ":" in value or str(path) == ".":
        fail("GT file paths must be profile-relative, without parent traversal.")
    return path.as_posix()


def model_config(raw, *, judge=False):
    allowed = {"base_url", "model", "api_key_env"}
    if judge:
        allowed |= {"enabled", "timeout_seconds", "rubric"}
    mapping(raw, allowed, () if judge else ("base_url", "model"))
    if judge and type(raw.get("enabled", True)) is not bool:
        fail("judge.enabled must be boolean.")
    if judge and not raw.get("enabled", True):
        return {"enabled": False}
    result = {
        "base_url": validate_endpoint(bounded_text(raw.get("base_url"))),
        "model": bounded_text(raw.get("model"), 200),
        "api_key_env": raw.get("api_key_env", ""),
    }
    key = result["api_key_env"]
    if not isinstance(key, str) or (key and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", key)):
        fail("Use an API-key environment-variable name, not a literal secret.")
    if key and not os.environ.get(key):
        fail(f"Missing evaluation credential environment variable: {key}")
    if judge:
        timeout = raw.get("timeout_seconds", 120)
        if type(timeout) is not int or not 1 <= timeout <= 3600:
            fail("Judge timeout must be 1–3600 seconds.")
        if raw.get("rubric", "filemem_semantic_v1") != "filemem_semantic_v1":
            fail("Supported judge rubric: filemem_semantic_v1.")
        result.update(enabled=True, timeout_seconds=timeout, rubric="filemem_semantic_v1")
    return result


def load_config(path):
    try:
        import yaml
    except ImportError as exc:
        raise FileMemError("Install the locked FileMem dependencies (PyYAML required).", "eval_config", 2) from exc

    class StrictLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
            if any(not isinstance(key, str) for key in keys) or len(set(keys)) != len(keys):
                fail("YAML keys must be unique strings.")
            return super().construct_mapping(node, deep)

    path = location(Path.cwd(), str(path))
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        fail("Evaluation YAML exceeds 1 MiB.")
    try:
        depth = 0
        for token in yaml.scan(raw):
            if isinstance(token, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken, yaml.tokens.TagToken)):
                fail("YAML aliases, anchors and explicit tags are not supported.")
            if isinstance(token, (yaml.tokens.BlockMappingStartToken, yaml.tokens.BlockSequenceStartToken,
                                  yaml.tokens.FlowMappingStartToken, yaml.tokens.FlowSequenceStartToken)):
                depth += 1
                if depth > 16:
                    fail("Evaluation YAML nesting exceeds 16 levels.")
            elif isinstance(token, (yaml.tokens.BlockEndToken, yaml.tokens.FlowMappingEndToken,
                                    yaml.tokens.FlowSequenceEndToken)):
                depth -= 1
        config = yaml.load(raw, Loader=StrictLoader)
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        raise FileMemError("Invalid evaluation YAML.", "eval_config", 2) from exc
    mapping(config, {"version", "dataset", "output_dir", "answering", "judge", "filemem", "execution", "disclosure"},
            {"version", "dataset", "output_dir", "answering", "disclosure"})
    if type(config["version"]) is not int or config["version"] != 1:
        fail("Supported evaluation config version: 1.")
    dataset = mapping(config["dataset"], {"adapter", "root", "profiles"}, {"adapter", "root", "profiles"})
    if dataset["adapter"] != "hippocamp":
        fail("Supported dataset adapter: hippocamp.")
    base = location(path.parent, dataset["root"])
    output = location(path.parent, config["output_dir"], exists=False)
    answer = model_config(config["answering"])
    judge = model_config(config.get("judge", {"enabled": False}), judge=True)
    consent = mapping(config["disclosure"], {"answering", "judge"})
    if consent.get("answering") is not True or (judge.get("enabled") and consent.get("judge") is not True):
        fail("Explicit disclosure.answering and (when enabled) disclosure.judge consent is required.")
    execution = mapping(config.get("execution", {}), {"concurrency", "session_mode", "resume"})
    if type(execution.get("concurrency", 1)) is not int or execution.get("concurrency", 1) != 1:
        fail("This runner supports concurrency: 1.")
    if execution.get("session_mode", "independent") != "independent":
        fail("This runner supports session_mode: independent.")
    if type(execution.get("resume", False)) is not bool:
        fail("execution.resume must be boolean.")
    overrides = config.get("filemem", {})
    if not isinstance(overrides, dict) or any(not isinstance(k, str) or not k.startswith(
        ("harness.", "knowledge.", "ingestion.", "models.answering.", "identity.")) for k in overrides):
        fail("Only harness, knowledge, ingestion, answering and identity overrides are supported.")
    if any(k in overrides for k in ("models.answering.base_url", "models.answering.model", "models.answering.api_key_env")):
        fail("Set answering endpoint/model/credential only in the answering section.")
    if overrides.get("ingestion.audio.mode", "off") != "off":
        fail("Model-assisted ingestion is not enabled by this evaluator; audio mode must be off.")
    if overrides.get("ingestion.watch", False) is not False:
        fail("Evaluation disables background watching.")
    profiles = dataset["profiles"]
    if not isinstance(profiles, list) or not 1 <= len(profiles) <= 20:
        fail("Use 1–20 evaluation profiles.")
    prepared, names, sources, protected = [], set(), [], [path, output]
    for profile in profiles:
        mapping(profile, {"name", "corpus_root", "sources", "ground_truth"}, {"name", "corpus_root", "sources", "ground_truth"})
        name = bounded_text(profile["name"], 80)
        if name in names or not re.fullmatch(r"[\w.-]+", name):
            fail("Profile names must be unique simple identifiers.")
        names.add(name)
        corpus = location(base, profile["corpus_root"])
        gt = location(base, profile["ground_truth"])
        protected.append(gt)
        if not corpus.is_dir():
            fail("corpus_root must be a directory.")
        raw_sources = profile["sources"]
        if not isinstance(raw_sources, list) or not 1 <= len(raw_sources) <= 50:
            fail("Use 1–50 explicit sources per profile.")
        roots = [location(corpus, entry) for entry in raw_sources]
        if any(not r.is_relative_to(corpus) for r in roots):
            fail("Sources must stay beneath their profile corpus_root.")
        sources.extend(roots)
        rows = read_json(gt)
        if not isinstance(rows, list) or not 1 <= len(rows) <= 5000:
            fail("GT must be an array containing 1–5000 questions.")
        questions, ids = [], set()
        for row in rows:
            if not isinstance(row, dict):
                fail("Each GT question must be an object.")
            if type(row.get("id")) not in (str, int):
                fail("GT IDs must be strings or integers.")
            qid = bounded_text(str(row["id"]), 100)
            if qid in ids:
                fail("Duplicate GT question ID within a profile.")
            ids.add(qid)
            qa = row.get("QA_type")
            if qa not in ("factual_retention", "profiling"):
                fail("GT QA_type must be factual_retention or profiling.")
            paths = row.get("file_path")
            if not isinstance(paths, list) or len(paths) > 2000:
                fail("GT file_path must be a bounded list.")
            expected = sorted({relative_file(p) for p in paths})
            for rel in expected:
                target = location(corpus, rel)
                # Profiling questions may cite an evidence folder, not only a
                # leaf file. Keep the locator valid while requiring a real
                # path inside an explicit source root.
                if (not (target.is_file() or target.is_dir())
                        or not any(target == r or (r.is_dir() and target.is_relative_to(r)) for r in roots)):
                    fail("A GT file is missing or outside the configured sources; do not score an incomplete corpus.")
            questions.append({"id": qid, "question": bounded_text(row.get("question")),
                              "answer": bounded_text(row.get("answer"), 100000), "qa_type": qa,
                              "expected_files": expected})
        prepared.append({"name": name, "corpus_root": corpus, "sources": roots, "ground_truth": gt,
                         "gt_hash": digest(rows), "questions": questions})
    for i, source in enumerate(sources):
        if any(p == source or p.is_relative_to(source) for p in protected):
            fail("GT, config and output must be outside every source (gold/output leakage).")
        if any(source == other or source.is_relative_to(other) or other.is_relative_to(source) for other in sources[:i]):
            fail("Evaluation sources must not overlap, including between profiles.")
    return {"path": path, "output": output, "answering": answer, "judge": judge,
            "overrides": overrides, "profiles": prepared, "resume": execution.get("resume", False),
            "disclosure": {"answering": True, "judge": judge.get("enabled", False)}}


def corpus_snapshot(profiles):
    """Bounded stat manifest, not a cryptographic claim about corpus contents."""
    records = []
    gold_inodes = {(p["ground_truth"].stat().st_dev, p["ground_truth"].stat().st_ino) for p in profiles}
    def walk_error(error):
        raise FileMemError("Cannot enumerate the evaluation corpus.", "eval_config", 2) from error

    for profile in profiles:
        for source in profile["sources"]:
            candidates = [source] if source.is_file() else None
            walks = [(source.parent, [], [source.name])] if candidates else os.walk(source, followlinks=False, onerror=walk_error)
            for parent, directories, files in walks:
                directories[:] = sorted(d for d in directories if not (Path(parent) / d).is_symlink())
                records.append([profile["name"], str(parent), sorted(directories), sorted(files)])
                if len(records) > 40000:
                    fail("Evaluation corpus exceeds 40,000 file/directory records.")
                for name in sorted(files):
                    path = Path(parent) / name
                    if path.is_symlink() or not path.is_file():
                        continue
                    stat = path.stat()
                    if (stat.st_dev, stat.st_ino) in gold_inodes:
                        fail("GT must not be hardlinked inside a source.")
                    records.append([profile["name"], path.relative_to(profile["corpus_root"]).as_posix(),
                                    stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino])
                    if len(records) > 40000:
                        fail("Evaluation corpus exceeds 40,000 file/directory records.")
    return digest(records)
