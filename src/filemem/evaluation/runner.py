"""Sequential, isolated HippoCamp runner. Labels never enter Application."""

import fcntl
import hashlib
import json
import os
import platform
import tempfile
import time
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from filemem.app.application import Application
from filemem.errors import FileMemError
from filemem.evaluation.config import corpus_snapshot, digest, fail, load_config, read_json
from filemem.evaluation.scoring import file_scores, judge_answer, report, summarize
from filemem.providers.runtime import is_local
from filemem.core.security import no_links


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Artifacts:
    def __init__(self, root):
        self.root = root

    def write(self, name, value):
        target = self.root / name
        if target.exists() and (not no_links(target) or target.stat().st_nlink != 1):
            fail("Unsafe evaluation artifact path.")
        fd, temp = tempfile.mkstemp(prefix=".write-", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, target)
            sync_dir(self.root)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)

    def append(self, name, row):
        fd = os.open(self.root / name, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as stream:
            if os.fstat(stream.fileno()).st_nlink != 1:
                fail("Unsafe evaluation artifact hardlink.")
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        sync_dir(self.root)

    def replace_row(self, name, row):
        """Replace one existing JSONL row without creating duplicate keys."""
        rows = self.rows(name)
        rows[row["key"]] = row
        payload = "".join(json.dumps(item, ensure_ascii=False) + "\n"
                           for item in rows.values())
        self.write(name, payload)

    def rows(self, name):
        path = self.root / name
        if not path.exists():
            return {}
        if not no_links(path) or path.stat().st_nlink != 1 or path.stat().st_size > 256 * 1024 * 1024:
            fail("Unsafe or oversized evaluation artifact.")
        result = {}
        try:
            with path.open(encoding="utf-8") as stream:
                while line := stream.readline(2 * 1024 * 1024):
                    if not line.endswith("\n"):
                        fail("Incomplete evaluation JSONL tail; preserve artifacts and inspect before resuming.")
                    row = json.loads(line)
                    if row["key"] in result:
                        fail("Duplicate evaluation artifact record.")
                    result[row["key"]] = row
        except (ValueError, KeyError, TypeError) as exc:
            raise FileMemError("Invalid evaluation artifact; cannot resume.", "eval_config", 2) from exc
        return result

    def clear_pending(self):
        path = self.root / "pending.json"
        if path.exists():
            path.unlink()
            sync_dir(self.root)


class DebugRecorder:
    """Durable, human-readable evaluator trace; SQLite remains runtime state."""

    TABLES = ("documents", "chunks", "evidence_units", "observations",
              "image_observations", "video_observations", "video_memory_nodes",
              "memories", "memory_proposals", "memory_lineage", "evidence_sets")

    def __init__(self, root: Path):
        self.root = root
        self.memory = root / "memory"
        self.memory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.trace = root / "trace.jsonl"

    def event(self, kind, **payload):
        row = {"kind": kind, "time": time.time(), **payload}
        with self.trace.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def export_memory(self, db_path, profile):
        import sqlite3
        if not Path(db_path).is_file():
            self.event("memory_export_skipped", profile=profile, reason="runtime_state_unavailable")
            return
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        for table in self.TABLES:
            target = self.memory / f"{profile}.{table}.jsonl"
            with target.open("w", encoding="utf-8") as stream:
                for row in con.execute(f"SELECT * FROM {table}"):
                    stream.write(json.dumps(dict(row), ensure_ascii=False, default=str) + "\n")
        con.close()


@contextmanager
def output_lock(config):
    root = config["output"]
    if not no_links(root):
        fail("Evaluation output must not contain symlinks.")
    if config["resume"]:
        if not root.is_dir():
            fail("Resume requires an existing evaluation directory.")
    else:
        try:
            root.mkdir(mode=0o700)
        except FileExistsError as exc:
            raise FileMemError("Evaluation output already exists; choose a new directory or enable resume.", "eval_config", 2) from exc
    fd = os.open(root / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        if os.fstat(fd).st_nlink != 1:
            fail("Unsafe evaluation lock file.")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FileMemError("Another evaluation owns this output directory.", "eval_busy", 2) from exc
        yield Artifacts(root)
    finally:
        os.close(fd)


def settings_for(config):
    return {**config["overrides"], **{
        "models.answering." + key: value for key, value in config["answering"].items()
    }, "ingestion.audio.mode": "off", "models.asr.backend": "off",
        "models.vision.backend": "off", "ingestion.watch": False}


def prepare(path):
    config = load_config(path)
    # Validate every application setting before ingestion or provider calls.
    with tempfile.TemporaryDirectory(prefix="filemem-eval-check-") as temp:
        app = Application(Path(temp))
        try:
            try:
                app.configure(settings_for(config))
            except (TypeError, ValueError, OverflowError) as exc:
                raise FileMemError("Invalid evaluation setting value.", "eval_config", 2) from exc
            settings = app.store.settings()
        finally:
            app.close()
    package = Path(__file__).resolve().parents[1]
    hashes = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(package.rglob("*")) if p.suffix in (".py", ".yaml")}
    specification = {k: v for k, v in config.items() if k not in ("resume", "path", "profiles", "output")}
    profiles = [{k: [str(x) for x in v] if k == "sources" else str(v) if isinstance(v, Path) else v
                 for k, v in p.items() if k != "questions"} for p in config["profiles"]]
    dependencies = {}
    for name in ("filemem-local", "pyyaml", "pypdf", "icalendar", "httpx", "pydantic"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    manifest = {"version": 1, "configuration": specification, "settings": settings,
                "profiles": profiles, "code_sha256": hashes, "python": platform.python_version(),
                "dependencies": dependencies,
                "corpus_stat_sha256": corpus_snapshot(config["profiles"]),
                "question_order": [[p["name"], q["id"]] for p in config["profiles"] for q in p["questions"]],
                "protocol": "independent chats, shared profile index, cheap ingestion only",
                "rubric": "filemem_semantic_v1", "tokens": None, "cost": None}
    manifest["fingerprint"] = digest(manifest)
    return config, manifest


def check_config(path):
    config, manifest = prepare(path)
    return {"valid": True, "questions": len(manifest["question_order"]),
            "profiles": [p["name"] for p in config["profiles"]], "output": str(config["output"]),
            "fingerprint": manifest["fingerprint"], "provider_calls": 0}


def relative_paths(items, profile):
    paths = set()
    for item in items:
        raw = item.get("path")
        if not isinstance(raw, str) or not Path(raw).is_absolute():
            raise FileMemError("Citation path is not absolute.", "eval_citation_path", 1)
        path = Path(os.path.abspath(raw))
        if (not no_links(path) or not path.is_file() or not path.is_relative_to(profile["corpus_root"])
                or not any(path == root or path.is_relative_to(root) for root in profile["sources"])):
            raise FileMemError("Citation path is outside the profile files.", "eval_citation_path", 1)
        paths.add(path.relative_to(profile["corpus_root"]).as_posix())
    return sorted(paths)


def predict(app, question, profile, recorder=None):
    start = time.monotonic()
    selected, final = set(), None
    try:
        for event in app.stream_ask(question["question"], session=None):
            if recorder:
                recorder.event("agent_event", profile=profile["name"], question_id=question["id"], event=event)
            if event["type"] == "evidence":
                selected.update(relative_paths(event["items"], profile))
            elif event["type"] == "final":
                final = event["result"]
        if final is None:
            raise FileMemError("No final answer.", "eval_no_answer", 1)
        citations = [{k: v for k, v in citation.items() if k in
                      ("path", "label", "start_line", "end_line", "locator", "native_locator")}
                     for citation in final.get("citations", [])]
        return {"status": "completed", "answer": final["answer"], "citations": citations,
                "outcome": final.get("outcome"), "validation": final.get("validation"),
                "cited_files": relative_paths(citations, profile), "selected_evidence_files": sorted(selected),
                "agent": final.get("agent", {}), "seconds": time.monotonic() - start,
                "tokens": None, "cost": None}
    except (FileMemError, OSError) as exc:
        return {"status": "error", "error_code": exc.code if isinstance(exc, FileMemError) else "eval_io",
                "answer": None, "citations": [], "cited_files": [],
                "selected_evidence_files": sorted(selected), "seconds": time.monotonic() - start,
                "tokens": None, "cost": None}


def run_eval(path, *, retry_interrupted=False, retry_judge_errors=False,
             app_factory=Application, judge_gateway=None, progress=None):
    config, manifest = prepare(path)
    def notify(message):
        if progress:
            progress(message)

    def unchanged():
        if corpus_snapshot(config["profiles"]) != manifest["corpus_stat_sha256"]:
            fail("Corpus changed during evaluation; results preserved. Start a new run.")

    with output_lock(config) as artifacts:
        recorder = DebugRecorder(config["output"] / "debug")
        recorder.event("run_start", profiles=[p["name"] for p in config["profiles"]],
                       question_count=len(manifest["question_order"]))
        manifest_path = config["output"] / "manifest.json"
        if config["resume"]:
            saved_manifest = read_json(manifest_path) if no_links(manifest_path) else None
            compatible = saved_manifest == manifest
            if retry_judge_errors and isinstance(saved_manifest, dict):
                current_spec = dict(manifest.get("configuration", {}))
                saved_spec = dict(saved_manifest.get("configuration", {}))
                current_spec.pop("judge", None)
                saved_spec.pop("judge", None)
                compatible = (current_spec == saved_spec
                              # Judge-only replay intentionally permits evaluator
                              # code changes; answer artifacts remain immutable.
                              and saved_manifest.get("profiles") == manifest.get("profiles")
                              and saved_manifest.get("corpus_stat_sha256") == manifest.get("corpus_stat_sha256")
                              and saved_manifest.get("question_order") == manifest.get("question_order"))
            if not compatible:
                fail("Resume fingerprint mismatch: config, code, GT or corpus changed.")
        else:
            artifacts.write("manifest.json", manifest)
        predictions, scores = artifacts.rows("predictions.jsonl"), artifacts.rows("scores.jsonl")
        expected_keys = {json.dumps(pair, separators=(",", ":")) for pair in manifest["question_order"]}
        if set(predictions) - expected_keys or set(scores) - set(predictions):
            fail("Unexpected evaluation records; cannot resume.")

        def current_summary():
            result = summarize(list(scores.values()))
            result.update(total_questions=len(expected_keys), scored_questions=len(scores),
                          status="completed" if len(scores) == len(expected_keys) else "partial")
            return result

        pending_path = config["output"] / "pending.json"
        if pending_path.exists():
            if not no_links(pending_path):
                fail("Unsafe pending marker.")
            pending = read_json(pending_path)
            if not isinstance(pending, dict) or pending.get("phase") not in ("answer", "judge") or pending.get("key") not in expected_keys:
                fail("Invalid pending marker; cannot resume.")
            saved = predictions if pending.get("phase") == "answer" else scores
            if pending.get("key") not in saved and not retry_interrupted:
                fail("Interrupted call has uncertain billing. Inspect pending.json; use --retry-interrupted to permit replay.")
            if pending.get("key") not in saved:
                notify("Retrying an interrupted call; duplicate provider charges are possible.")
            artifacts.clear_pending()
        # Create all append-only outputs, including an empty errors log.
        for name in ("predictions.jsonl", "scores.jsonl", "errors.jsonl"):
            target = config["output"] / name
            if not target.exists():
                artifacts.write(name, "")
        for profile in config["profiles"]:
            app = None
            with tempfile.TemporaryDirectory(prefix="filemem-eval-profile-") as temp:
                try:
                    for question in profile["questions"]:
                        key = json.dumps([profile["name"], question["id"]], separators=(",", ":"))
                        identity = {"key": key, "profile": profile["name"], "question_id": question["id"],
                                    "qa_type": question["qa_type"]}
                        if key in scores and not (retry_judge_errors
                                                  and scores[key].get("judge", {}).get("status") == "error"):
                            continue
                        unchanged()
                        notify(f"{profile['name']} / {question['id']}")
                        if key not in predictions:
                            if app is None:
                                app = app_factory(Path(temp))
                                app.configure(settings_for(config))
                                coverage = [app.add(str(root)) for root in profile["sources"]]
                                artifacts.write("ingestion-" + profile["name"] + ".json", coverage)
                                if not is_local(config["answering"]["base_url"]):
                                    for source in ["queries", *[c["source_id"] for c in coverage]]:
                                        app.privacy(approve=source, expected_destination=config["answering"]["base_url"])
                            unchanged()
                            artifacts.write("pending.json", {**identity, "phase": "answer"})
                            recorder.event("question_start", **identity, question=question["question"])
                            prediction = {**identity, "question": question["question"], **predict(app, question, profile, recorder)}
                            unchanged()
                            artifacts.append("predictions.jsonl", prediction)
                            predictions[key] = prediction
                            artifacts.clear_pending()
                            if prediction["status"] == "error":
                                artifacts.append("errors.jsonl", {**identity, "phase": "answer", "error_code": prediction["error_code"]})
                        prediction = predictions[key]
                        judgment = {"status": "skipped", "reason": "judge_disabled" if not config["judge"]["enabled"] else "answer_error"}
                        if config["judge"]["enabled"] and prediction["status"] == "completed":
                            artifacts.write("pending.json", {**identity, "phase": "judge"})
                            try:
                                judgment = judge_answer(config, question, prediction["answer"], judge_gateway)
                            except (FileMemError, OSError) as exc:
                                # Preserve a bounded diagnostic alongside the stable
                                # error code.  A code such as provider_error is not
                                # actionable when an endpoint serves the wrong model
                                # (or is unavailable), and previously forced a full
                                # rerun just to discover the cause.
                                judgment = {
                                    "status": "error",
                                    "error_code": exc.code if isinstance(exc, FileMemError) else "eval_io",
                                    "error_message": str(exc)[:500],
                                }
                                artifacts.append("errors.jsonl", {**identity, "phase": "judge", **judgment})
                        unchanged()
                        score = {**identity, "answer_status": prediction["status"],
                                 "expected_files": question["expected_files"],
                                 "files": file_scores(prediction["cited_files"], question["expected_files"]),
                                 "judge": judgment}
                        if key in scores:
                            artifacts.replace_row("scores.jsonl", score)
                        else:
                            artifacts.append("scores.jsonl", score)
                        scores[key] = score
                        artifacts.clear_pending()
                        summary = current_summary()
                        artifacts.write("summary.json", summary)
                        artifacts.write("report.md", report(summary))
                        # Keep the human-readable projection inspectable while
                        # a long profile is still running, not only at profile
                        # teardown. SQLite remains authoritative and is read
                        # through a separate read-only connection.
                        recorder.export_memory(Path(temp) / "state.sqlite3", profile["name"])
                finally:
                    if app is not None:
                        recorder.export_memory(Path(temp) / "state.sqlite3", profile["name"])
                        app.close()
        unchanged()
        summary = current_summary()
        artifacts.write("summary.json", summary)
        artifacts.write("report.md", report(summary))
        return {"output": str(config["output"]), **summary}
