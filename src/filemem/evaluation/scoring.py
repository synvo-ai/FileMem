"""Evaluator-only file metrics and a separately authorized semantic judge."""

import json
from contextlib import contextmanager
from pathlib import PurePosixPath

from filemem.errors import FileMemError
from filemem.prompts import parse_asset, read_asset
from filemem.providers.runtime import ModelGateway
from filemem.core.storage import DEFAULTS


def file_scores(predicted, expected):
    predicted, expected = set(predicted), set(expected)
    matched = set()
    for candidate in predicted:
        for locator in expected:
            if candidate == locator or PurePosixPath(candidate).is_relative_to(PurePosixPath(locator)):
                matched.add(locator)
                break
    common = len(matched)
    precision = common / len(predicted) if predicted else 0.0
    recall = common / len(expected) if expected else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def judge_answer(config, question, answer, gateway=None):
    def unique_fields(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Duplicate judge field")
            value[key] = item
        return value

    @contextmanager
    def authorize():
        if not config["disclosure"]["judge"]:
            raise FileMemError("Judge disclosure was not approved.", "permission_denied", 4)
        yield

    judge = config["judge"]
    settings = {**DEFAULTS, **{
        "models.answering." + key: judge[key] for key in ("base_url", "model", "api_key_env")
    }, "_request_timeout": judge["timeout_seconds"]}
    raw = read_asset("eval_judge")
    prompt = parse_asset(raw, "eval_judge")["content"]
    response = (gateway or ModelGateway()).complete(settings, [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps({"question": question["question"],
         "reference": question["answer"], "candidate": answer}, ensure_ascii=False)},
    ], authorize)
    try:
        result = json.loads(response, object_pairs_hook=unique_fields)
        if (not isinstance(result, dict) or set(result) != {"score", "reason"}
                or type(result["score"]) is not int or not 0 <= result["score"] <= 5
                or not isinstance(result["reason"], str) or len(result["reason"]) > 4000):
            raise ValueError("Invalid judge schema")
    except (ValueError, TypeError, RecursionError) as exc:
        raise FileMemError("Judge returned invalid scoring JSON.", "eval_judge_invalid", 1) from exc
    return {"status": "completed", **result, "passed": result["score"] >= 3}


def aggregate(rows):
    valid = [row["judge"]["score"] for row in rows if row["judge"]["status"] == "completed"]
    return {"questions": len(rows),
            "answer_errors": sum(row["answer_status"] != "completed" for row in rows),
            **{key: sum(row["files"][key] for row in rows) / len(rows) if rows else None
               for key in ("precision", "recall", "f1")},
            "judged": len(valid),
            "judge_errors": sum(row["judge"]["status"] == "error" for row in rows),
            "judge_missing": sum(row["judge"]["status"] == "skipped" for row in rows),
            "llm_score": sum(valid) / len(valid) if valid else None,
            "llm_pass_rate": sum(score >= 3 for score in valid) / len(valid) if valid else None}


def summarize(rows):
    def groups(items):
        return {"overall": aggregate(items), **{
            kind: aggregate([row for row in items if row["qa_type"] == kind])
            for kind in ("factual_retention", "profiling")}}
    return {**groups(rows), "profiles": {
        name: groups([row for row in rows if row["profile"] == name])
        for name in sorted({row["profile"] for row in rows})}}


def report(summary):
    lines = ["# FileMem evaluation", "",
             f"Status: {summary['status']}; scored {summary['scored_questions']}/{summary['total_questions']} questions.",
             "Partial-run averages cover only scored questions, not the full planned run.", "",
             "File scores are macro averages of final cited file sets.",
             "LLM means and pass rates use valid judgments only (0–5; pass >=3).", "",
             "| Group | Questions | Answer errors | P | R | F1 | Judged | Judge errors | Missing | LLM | Pass rate |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    groups = [(key, summary[key]) for key in ("overall", "factual_retention", "profiling")]
    groups += [(name + "/" + kind, values) for name, profile in summary["profiles"].items()
               for kind, values in profile.items()]
    for name, group in groups:
        cells = ["n/a" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)
                 for value in group.values()]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines += ["", "Protocol: independent chats; shared per-profile index; cheap local ingestion only.",
              "No official-protocol equivalence or quality improvement is established by this report.",
              "File overlap is not passage correctness. Review predictions, errors and ingestion coverage.",
              "Selected stream evidence is not a complete retrieval trace. Token usage and cost are unavailable.",
              "Next: inspect failures and coverage before comparing frozen configurations.", ""]
    return "\n".join(lines)
