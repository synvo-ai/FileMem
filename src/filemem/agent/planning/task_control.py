"""Bounded application-owned planning and completion, not semantic proof."""

import copy
import hashlib
import json
import re

from filemem.errors import FileMemError
from filemem.prompts import content


# Deliberately generic English work-shape signals. False negatives remain possible;
# neither these rules nor model-authored obligations certify task completeness.
FILTER_TASK = re.compile(
    r"\b(?:which|identify|find|show|list|filter|select)\b.{0,100}"
    r"\b(?:after|before|since|until|as of|at least|more than|less than|"
    r"greater than|fewer than|between|over|under|qualif\w*|meet|satisf\w*|"
    r"exceed|below|above)\b",
    re.I,
)
COLLECTION_LOOKUP = re.compile(
    r"\b(?:which\s+(?:ones|(?:[\w-]+\s+){0,2}(?:files?|documents?|papers?|"
    r"emails?|messages?|notes?|records?))|what\s+(?:files?|documents?|papers?|"
    r"emails?|messages?|notes?|records?))\b.{0,120}\b(?:mention|refer|contain|"
    r"include|discuss|describe|show|state|say|cite|identify)\b",
    re.I,
)
COMPLEX = re.compile(
    r"\b(?:compar(?:e|ison)|contrast|reconcile|cross[- ](?:file|source)|"
    r"average|aggregate|how many|total across|pattern[s]? across|"
    r"trend(?:s|ed|ing)?|evol\w*|"
    r"profile of|"
    r"match(?:es|ed|ing)?|align(?:s|ed|ing)?|cross-check|"
    r"cross-reference)\b|"
    r"\b(?:flag|identify|find)\b.{0,48}\b(?:issues?|discrepanc(?:y|ies)|mismatch(?:es)?)\b|"
    r"\b(?:all|every)\s+(?:files?|documents?|notes?|records?)\b|"
    r"\btogether\b.*\b(?:reveal|suggest|show|indicate)\b",
    re.I,
)
RECURRENT = re.compile(
    r"\b(?:recur(?:ring|rent)|repeat(?:ed|ing)|standardiz\w*|standardis\w*|"
    r"routine[s]?|workflow[s]?|habit[s]?|patterns?|usually|normally|typically)\b|"
    r"\bmy\s+(?:usual|typical)\b|"
    r"\bconsistent\s+(?:[\w-]+\s+){0,3}(?:way|approach|method|process)\b", re.I,
)
SHARED_MULTI_FACET = re.compile(
    r"\b(?:same|different|share(?:d)?|common)\b[^.!?;:]{0,80}\band\b",
    re.I,
)
# Work operators and personal grounding, not domains, recipients or answer hints.
DECISION = re.compile(r"\b(?:recommend|suggest|choose|pick|select|decide)\b", re.I)
PERSONAL = re.compile(r"\b(?:my|our|me|us|I|we)\b", re.I)


def personal_decision(question):
    shape = re.sub(r"\b[\w-]+\.[A-Za-z0-9]{1,10}\b", "", question)
    return bool(DECISION.search(shape) and PERSONAL.search(shape))


SMALL_TALK = re.compile(
    r"\s*(?:hi|hello|hey|good morning|good afternoon|good evening|"
    r"thanks|thank you|how are you)(?:\s+there)?[.!?]*\s*",
    re.I,
)


def obligation_support_identity(item):
    """Bind a checked verdict to one exact proposed task and its scope."""
    value = {key: item.get(key) for key in ("id", "claim", "claim_type", "set_id")}
    value["scope"] = item.get("scope") or ""
    value["evidence_scope"] = item.get("evidence_scope")
    value["requirement_ids"] = item.get("requirement_ids")
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode()).hexdigest()


def initial_source_search_required(question, has_active_sources):
    """Require a source-discovery tool turn for substantive questions.

    A model's ungrounded direct reply must not skip discovery when the
    application has an active corpus. This is a one-tool-call admission rule,
    not a plan or claim verifier; the normal tool and publication checks still
    apply. Keep exact small-talk fast paths model-only.
    """
    return bool(
        has_active_sources
        and isinstance(question, str)
        and question.strip()
        and not SMALL_TALK.fullmatch(question)
    )


def initial_state(question):
    # A filename such as compare.md is not a comparison request. Keep a narrow
    # listing fast path; compound instructions do not match this full expression.
    shape = re.sub(r"\b[\w-]+\.[A-Za-z0-9]{1,10}\b", "", question)
    listing = re.fullmatch(r"\s*(?:list|ls)(?:\s+(?:all\s+)?(?:the\s+)?files)?(?:\s+#\d+)?[.!?]?\s*",
                           shape, re.I)
    reason = (
        "complex_request"
        if not listing and (
            COMPLEX.search(shape)
            or RECURRENT.search(shape)
            or personal_decision(shape)
            or SHARED_MULTI_FACET.search(shape)
            or FILTER_TASK.search(shape)
            or COLLECTION_LOOKUP.search(shape)
            or shape.count("?") > 1
        )
        else None
    )
    return {"reason": reason, "plan_requested": False, "reviews": 0,
            "review_states": [], "pages": [], "read_documents": [],
            "opened_documents": []}


def required(run):
    state = run.task_state
    if not state["reason"] and len(state["read_documents"]) >= 3:
        state["reason"] = "broad_investigation"
    return bool(state["reason"] or run.obligations)


def initial_plan_needed(run):
    """Plan known broad strict work before retrieval, not every literal lookup."""
    return bool(run.claim_gate.enabled and required(run) and not run.obligations
                and not run.finalizing and can_review(run)
                and any(source.get("active") for source in run.app.sources()))


def planning_message(run):
    if required(run) and not run.obligations:
        return content("planning")
    return None


def can_review(run):
    budget = run.budget_status()
    return (not run.finalizing and not budget["finalizing"]
            and budget["model_calls_remaining"] >= (3 if run.claim_gate.enabled else 2)
            and budget["tool_calls_remaining"] > 0 and run.plan_calls < 4)


def require_plan(run):
    missing = planning_message(run)
    if (missing and not run.task_state["plan_requested"]
            and can_review(run)):
        run.task_state["plan_requested"] = True
        raise FileMemError("Recording a task plan before completing this investigation.",
                         "task_plan_required", 1)
    if missing:
        # No spare call is not evidence of task completeness.
        run.plan_missing_requirements = max(1, run.plan_missing_requirements)


def require_plan_before_expensive_comparison(run):
    """Keep a bounded multi-facet comparison plan ahead of costly screening.

    This is a work-shape gate, not a semantic check of the submitted plan.
    If the normal model/tool reserve cannot support planning, preserve the
    existing budget policy and do not add an unbudgeted call.
    """
    if not required(run) or run.obligations or not can_review(run):
        return
    run.task_state["plan_requested"] = True
    raise FileMemError(
        "Record a bounded comparison plan before spending on candidate screening.",
        "task_plan_required", 1,
    )


def record_result(run, call, args, result):
    # A top-k search returning multiple candidates is still a simple lookup.
    # Count deliberate reads and literal content matches, not ranked hits or
    # listing metadata.
    if call.name in {"read", "read_document", "read_documents", "read_file", "read_evidence", "grep"}:
        parts = result.get("documents", [result])
        for part in parts:
            content_items = (
                part.get("matches", [])
                if call.name == "grep" and isinstance(part.get("matches"), list)
                else part.get("evidence", [part])
            )
            for raw in content_items:
                item = run.evidence.get(raw.get("evidence_id"))
                if item is None or item.start_line < 1 or item.end_line < item.start_line:
                    continue
                key = json.dumps([item.source_id, item.document_id])
                read = run.task_state["read_documents"]
                # Legacy checkpoints retained only the capped breadth list.
                # Seed the new identity ledger from those known reads before
                # recording a post-resume read.
                opened = run.task_state.get("opened_documents")
                if not opened:
                    opened = list(read)
                    run.task_state["opened_documents"] = opened
                if key not in opened:
                    opened.append(key)
                if key not in read and len(read) < 3:
                    read.append(key)
    record_page(run, call, args, result)


def record_page(run, call, args, result):
    if call.name != "read_result" or not args.get("ref") or "error" in result:
        return
    record_result_page(run, args["ref"], result)


def record_result_page(run, ref, result):
    """Record only a real page returned to the model, including initial pages."""
    if (not isinstance(ref, str) or not isinstance(result, dict)
            or result.get("format") != "json-fragment"
            or type(result.get("offset")) is not int or result["offset"] < 0):
        return
    # Real returned offsets, not model-proposed cursors, establish page progress.
    key = json.dumps([ref, result["offset"]])
    if key not in run.task_state["pages"]:
        run.task_state["pages"].append(key)


def observed_page_offsets(run, ref):
    """Return offsets previously delivered for this result in the current run."""
    offsets = set()
    for encoded in run.task_state.get("pages", []):
        try:
            page_ref, offset = json.loads(encoded)
        except (TypeError, ValueError):
            continue
        if page_ref == ref and type(offset) is int and offset >= 0:
            offsets.add(offset)
    return sorted(offsets)


def finalize(run, result):
    missing = required(run) and not run.obligations
    result["task"] = {
        "planning_required": required(run),
        "reason": run.task_state["reason"] or ("model_plan" if run.obligations else None),
        "assessment": "missing_plan" if missing else result["obligations"]["assessment"],
        "plan_corrections": int(run.task_state["plan_requested"]),
        "gap_reviews": run.task_state["reviews"],
    }
    if not missing:
        if result["obligations"]["unresolved"] and not run.claim_gate.enabled:
            result["answer"] = "Partial answer — task coverage remains incomplete.\n\n" + result["answer"]
        return
    warning = "Task coverage incomplete: the required investigation plan was not recorded."
    result["outcome"] = "partial" if result["citations"] else "insufficient"
    result["status"] = "partial" if result["citations"] else "insufficient_evidence"
    result["validation"] += " " + warning
    result["answer"] = warning + "\n\n" + result["answer"]
    if run.claim_gate.enabled:
        # Never mutate the gate's cached assessment; this is task completeness,
        # independent of the already-checked individual claims.
        result["admissibility"] = copy.deepcopy(result["admissibility"])
        result["admissibility"].update(status=result["outcome"], complete=False,
                                       answer=result["answer"])
        result["admissibility"].setdefault("gaps", []).append({"reason": "missing_task_plan"})


def question_work(run):
    """Independent acquisition needs, never implicit facts or support approval.

    Explicit user list items cannot vanish with an omitted plan row. A personal
    decision additionally needs source context beyond discovery snippets. This
    does not infer unstated preferences or prove semantic plan completeness.
    """
    from filemem.agent.planning.plan_demands import requirement_items, bind_requirements, scope_text
    if not run.claim_gate.enabled or not required(run):
        return []
    items = requirement_items(run.question)
    if items:
        missing = bind_requirements(items,
            [o["claim"] + " " + scope_text(o) for o in run.obligations],
            [o.get("requirement_ids", []) for o in run.obligations])
        return [{"id": f"q{i + 1}", "text": items[i]} for i in missing]
    if personal_decision(run.question) and not run.task_state.get("opened_documents"):
        return [{"id": "q1", "text": run.question}]
    return []



def review_focus(run):
    """Current requested outcomes and unmet work; no completeness authority."""
    from filemem.agent.planning.plan_demands import question_requirements
    pending = run.pending_obligations((run.claim_gate.result or {}).get("answer"))
    weights = {o["id"]: o.get("weight", 1) for o in run.obligations}
    pending = sorted(pending, key=lambda o: -weights.get(o["id"], 1))
    checked = [{"text": c["claim"], "claim_type": c["claim_type"], "evidence": c["evidence"]}
               for c in (run.claim_gate.result or {}).get("claims", [])
               if c.get("support") in {"model_verified", "model_verified_type_unconfirmed",
                                       "model_verified_representation_unconfirmed",
                                       "deterministic_exact_support"}]
    focus = {"requested_outcomes": question_requirements(run.question),
             "pending_obligations": pending, "checked_wording": checked,
             "omitted": {}, "authority": "navigation_only_not_evidence_or_completion"}
    # Keep whole records and expose omissions; original question/evidence stays
    # in the run. This block cannot turn a trimmed requirement into completion.
    for field in ("checked_wording", "pending_obligations", "requested_outcomes"):
        while focus[field] and len(json.dumps(focus, ensure_ascii=False)) > 6000:
            focus[field].pop()
            focus["omitted"][field] = focus["omitted"].get(field, 0) + 1
    return focus
