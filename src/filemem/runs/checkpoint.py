"""Bounded, owner-approved continuation at completed model boundaries.

No executable pending tool batch or partial provider response is saved.
"""

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from filemem.core import session_store
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import FilesystemTools
from filemem.harness.tool_schemas import TOOLS
from filemem.knowledge.policy.contracts import Evidence
from filemem.core.skills import MAX_TOTAL_LOADED_BYTES

MAX_DECISION_BYTES = 1024 * 1024
PENDING = "pending_checkpoint_v1"
INFLIGHT = "inflight_checkpoint_v1"
INVALID = "invalid_checkpoint_v1"
VALUES = (
    "protocol_events", "protocol_events_dropped", "protocol_stage_states",
    "labels", "memory_observations", "content_lookup_completed",
    "initial_search_completed", "initial_discovery_completed",
    "escalation_attempted", "presentation_promotion_attempted", "fidelity_check_completed", "claim_repair_used",
    "compacted_observations", "obligations", "obligation_seq", "plan_calls",
    "claim_continuations", "model_retries", "task_state", "format_correction_pending", "claim_feedback_refs",
    "aggregate_search_calls", "aggregate_memory_calls", "aggregate_search_exhausted",
    "video_inspection_calls", "video_inspection_frames", "image_inspection_calls", "verify_calls",
    "media_budget_used_seconds",
    "admissibility_check_completed", "plan_check_completed",
    "planning_followup_required", "planning_followup_reason", "plan_required_count",
    "plan_missing_requirements", "coverage_receipts", "coverage_followup_required",
)
SETS = ("filesystem_evidence", "observation_evidence", "seen_call_ids", "claim_gap_states",
        "loaded_skills", "injected_skills")


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def compatibility(run):
    from filemem.agent.evidence.source_files import agent_source_files
    from filemem.harness import ToolCallingStrategy

    # Trusted packaged code only, never indexed corpus files. A changed contract
    # cannot silently consume a checkpoint made by a different implementation.
    root = Path(__file__).parents[1]  # the filemem package
    digest = hashlib.sha256()
    for name in ("runs/checkpoint.py", "runs/freshness.py", "claims/ledger.py",
                 "claims/strict_support.py", "claims/review.py", "claims/literal_numbers.py", "runs/protocol_trace.py", "claims/types.py", "agent/planning/plan_demands.py", "claims/diagnostics.py", "runs/recovery.py", "core/session_store.py", "core/result_pages.py", "files/filesystem_tools.py", "agent/planning/task_control.py",
                 "harness/runner.py", "harness/feedback.py", "harness/tools.py", "harness/tool_schemas.py", "harness/facade.py", "harness/contracts.py", "harness/plan_schema.py",
                 "knowledge/calibration/certification.py", "knowledge/evidence/observations.py", "prompts/__init__.py",
                 "knowledge/policy/working_state.py", "core/result_objects.py", "providers/request_budget.py", "claims/evidence_review.py",
                 "providers/reasoning.py", "runs/media_progress.py", "harness/reasoning_schedule.py", "knowledge/evidence/query_preview.py",
                 "knowledge/analysis/escalation.py", "knowledge/analysis/task_demands.py", "knowledge/analysis/grouped_sets.py", "knowledge/analysis/action_costs.py",
                 "knowledge/evidence/final_evidence.py", "knowledge/policy/step_context.py", "knowledge/evidence/query_contracts.py", "knowledge/evidence/observation_queries.py", "knowledge/evidence/profile_discovery.py", "files/visual_detail.py", "ingestion/rich.py", "ingestion/media/image.py", "claims/set_claims.py", "files/set_boundary.py"):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    for path in sorted([*(root / "app").rglob("*.py"), *(root / "claims" / "gate").rglob("*.py")]):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    for name, path in agent_source_files():
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return {"code": digest.hexdigest(), "strategy": ToolCallingStrategy.version,
            "certification": run.certification_snapshot,
            "tools": hashlib.sha256(packed(TOOLS).encode()).hexdigest(),
            "skills": run.skills.manifest(),
            "prompts": run.prompt_manifest,
            "policies": run.knowledge.describe()}


def capture(run, *, before_send=False, boundary=None):
    boundary = boundary if boundary is not None else run.loop_checkpoint
    if not (run.checkpoint_supported and (before_send or run.checkpoint_failed) and boundary
            and run.tool_calls and run.retained and run.session):
        return None
    with run.authorize_send():
        session = {
            "history": run.history, "lineage": list(run.lineage.values()),
            "filesystem": run.filesystem.observations, "cwd": run.filesystem.cwd,
            "used_memory": run.used_memory, "results": run.results,
            "working_state": run.working_state,
        }
        try:
            saved_session = json.loads(session_store.encode(session, run.app.result_objects))
        except FileMemError as exc:
            if exc.code in {"budget_exhausted", "result_storage_full"}:
                return None
            raise
        body = {
            "schema": 1, "compatibility": compatibility(run),
            "session": saved_session,
            "messages": boundary["messages"],
            "loop": boundary["state"],
            "values": {key: getattr(run, key) for key in VALUES},
            "sets": {key: sorted(getattr(run, key)) for key in SETS},
            "evidence": [asdict(item) for item in run.evidence.values()],
            "observations": [asdict(item) for item in run.observations.values()],
            "stamps": run.stamps, "observation_stamps": run.observation_stamps,
            "repair_permit": boundary.get("repair_permit", run.checkpoint_repair_permit),
            "gate": {"enabled": run.claim_gate.enabled,
                     "escalated": sorted(run.claim_gate.escalated, key=packed),
                     "escalation_actions": sorted(run.claim_gate.escalation_actions),
                     "escalation_round": run.claim_gate.escalation_round,
                     "escalation_progress": sorted(run.claim_gate.escalation_progress),
                     "verification_calls": run.claim_gate.verification_calls,
                     "review_seconds": run.claim_gate.review_seconds,
                     "review_failed": run.claim_gate.review_failed,
                     "review_attempts": sorted(run.claim_gate.review_attempts),
                     "last_supported_submission": run.claim_gate.last_supported_submission},
        }
        if boundary is not None and boundary is run.tool_checkpoint:
            # Unknown tool work may have consumed the complete media allowance.
            # Never reset that allowance when approving a retained prefix.
            body['values']['media_budget_used_seconds'] = max(
                run.media_budget_used_seconds, run.settings.get('harness.media_max_seconds', 600))
        raw = packed(body)
        if len(raw.encode()) > MAX_DECISION_BYTES:
            return None
        # Detach all mutable state before the failed run unwinds.
        return {"body": json.loads(raw), "sha256": hashlib.sha256(raw.encode()).hexdigest()}


def restore(run, checkpoint):
    try:
        body = checkpoint["body"]
        raw = packed(body)
        if (len(raw.encode()) > MAX_DECISION_BYTES
                or hashlib.sha256(raw.encode()).hexdigest() != checkpoint["sha256"]
                or body["schema"] != 1
                or body["compatibility"] != compatibility(run)
                or set(body["values"]) != set(VALUES)
                or set(body["sets"]) != set(SETS)):
            raise ValueError()
        session = session_store.decode(packed(body["session"]), run.app.result_objects)
        session_store.validate(run.app, session)
        run.history, run.results = session["history"], session["results"]
        run.working_state = session["working_state"]
        run.lineage = {item.id: item for item in session["lineage"]}
        run.filesystem = FilesystemTools(run, session)
        run.used_memory = session["used_memory"]
        run.messages = body["messages"]
        run.resume_loop_state = body["loop"]
        for key in VALUES:
            setattr(run, key, body["values"][key])
        spent = run.media_budget_used_seconds
        if type(spent) not in (int, float) or not math.isfinite(spent) or spent < 0:
            raise ValueError("invalid media budget accounting")
        for key in SETS:
            setattr(run, key, set(body["sets"][key]))
        run.loaded_skill_bytes = sum(
            len(run.skills.load(skill_id)["content"].encode("utf-8"))
            for skill_id in run.loaded_skills
        )
        if run.loaded_skill_bytes > MAX_TOTAL_LOADED_BYTES:
            raise ValueError("checkpoint exceeds the per-run skill budget")
        run.evidence = {item["id"]: Evidence(**item) for item in body["evidence"]}
        run.observations = {item["id"]: Evidence(**item) for item in body["observations"]}
        run.stamps = {key: tuple(value) for key, value in body["stamps"].items()}
        run.observation_stamps = {key: tuple(value) for key, value in body["observation_stamps"].items()}
        run.repair_permit = body["repair_permit"]
        run.claim_gate.enabled = body["gate"]["enabled"]
        run.claim_gate.escalated = {tuple(item) for item in body["gate"]["escalated"]}
        review_calls = body["gate"]["verification_calls"]
        if (type(review_calls) is not int or review_calls < 0
                or (run.settings.get("harness.strict_verifier") == "semantic_once"
                    and not review_calls <= min(1, run.calls))):
            raise ValueError("invalid support review accounting")
        if (run.settings.get("harness.strict_verifier") == "semantic_adaptive"
                and review_calls > min(3, run.calls)):
            raise ValueError("invalid adaptive review accounting")
        seconds = body["gate"]["review_seconds"]
        failed = body["gate"]["review_failed"]
        attempts = body["gate"]["review_attempts"]
        if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0
                or type(failed) is not bool or not isinstance(attempts, list) or len(attempts) > 36
                or any(not isinstance(k, str) or len(k) != 64
                       or any(c not in "0123456789abcdef" for c in k) for k in attempts)
                or len(set(attempts)) != len(attempts)
                or (attempts and not review_calls)):
            raise ValueError("invalid adaptive review history")
        run.claim_gate.review_seconds = seconds
        run.claim_gate.review_failed = failed
        run.claim_gate.review_attempts = set(attempts)
        run.claim_gate.verification_calls = review_calls
        candidate = body["gate"]["last_supported_submission"]
        if candidate is not None and (not isinstance(candidate, str) or len(candidate) > 32000):
            raise ValueError("invalid prior finding candidate")
        run.claim_gate.last_supported_submission = candidate
        escalation_round = body["gate"]["escalation_round"]
        escalation_progress = body["gate"]["escalation_progress"]
        escalation_actions = body["gate"]["escalation_actions"]
        if (escalation_round is not None
                and (type(escalation_round) is not int or escalation_round < 0)):
            raise ValueError("invalid escalation continuation")
        for values, width in ((escalation_progress, 2), (escalation_actions, 1)):
            if (not isinstance(values, list) or any(
                    not isinstance(item, list) or len(item) != width
                    or any(not isinstance(value, str) or not value for value in item)
                    for item in values)):
                raise ValueError("invalid escalation progress identity")
        if (bool(escalation_actions) != (escalation_round is not None)
                or (escalation_actions and not escalation_progress)
                or (escalation_round is not None and (
                    escalation_round > run.claim_continuations
                    or len(escalation_actions) > run.calls))):
            raise ValueError("inconsistent escalation continuation state")
        run.claim_gate.escalation_round = escalation_round
        run.claim_gate.escalation_progress = frozenset(tuple(item) for item in escalation_progress)
        run.claim_gate.escalation_actions = {tuple(item) for item in escalation_actions}
        # Do not carry verifier results/caches across an approval boundary.
        with run.authorize_send():
            pass
    except (KeyError, TypeError, ValueError, OSError, RecursionError) as exc:
        raise FileMemError("Recovery checkpoint is corrupt or incompatible; start a new request.",
                         "session_unavailable", 1) from exc
