"""Batched model support review within the verifier budget."""

import copy
import hashlib
import json
from filemem.errors import FileMemError
from filemem.prompts import content
from filemem.providers.reasoning import review_request_settings, request_options
from filemem.claims import review as claim_review
from filemem.agent.planning.plan_demands import scope_text
from filemem.claims.ledger import (
    MODEL_SUPPORT,
    REVIEW_BUDGET_FAULTS,
    UNRESOLVED_HEADER,
)
from filemem.claims.ledger import review_failure_kind, locus, json_objects


class SupportVerification:
    """Batched model support review within the verifier budget."""

    def _review_batches(self, payload, settings, prompt, *, checked=()):
        """Bounded batches with mode-specific shared time and no failed-call replay."""
        run = self.run
        adaptive = run.settings.get("harness.strict_verifier") == "semantic_adaptive"
        once = run.settings.get("harness.strict_verifier") in {"semantic_once", "semantic_adaptive"}
        # Exact packet identity includes source text/version/locus, typed scope,
        # question, model and prompt. Callers already performed live canonical
        # source/Cert/literal checks. A label or satisfied flag is never a receipt.
        if adaptive:
            originals = payload["claims"]
            def identity(packet):
                value = copy.deepcopy(packet)
                value["text"] = " ".join(value.get("text", "").split())
                for field in ("observations", "task_obligations"):
                    value[field] = sorted(value.get(field, []), key=lambda v: json.dumps(v, sort_keys=True))
                return hashlib.sha256(json.dumps([payload["question"], value, settings, prompt],
                    sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            keys = [identity(packet) for packet in originals]
            for index, cert in checked:
                self.review_verdicts[keys[index]] = {"row": {"index": index, "supported": True,
                    "type_correct": True, "supported_obligation_ids": cert.get("supported_obligation_ids", [])},
                    "complete": False}
            pending = [i for i, key in enumerate(keys) if key not in self.review_verdicts]
            if not pending:
                rows = [{**self.review_verdicts[key]["row"], "index": i} for i,key in enumerate(keys)]
                run.trace.append({"event": "support_review_reused", "claims": len(rows),
                                  "source_revalidated": True, "review_calls": self.verification_calls})
                return {"complete": tuple(keys) in self.review_complete_signatures, "claims": rows}, set()
            # Pending packets alone receive verdicts. Prior checked source-bound
            # findings inform question coverage, never become source observations.
            retained = [claim_review.coverage_context(packet, self.review_verdicts[keys[i]]["row"])
                        for i,packet in enumerate(originals) if i not in pending
                        and self.review_verdicts[keys[i]]["row"]["supported"]
                        and self.review_verdicts[keys[i]]["row"]["type_correct"]]
            payload = {**payload, "claims": [originals[i] for i in pending]}
        # Keep whole source units, but transmit identical influential inputs
        # only once in a joint request. Never truncate them into apparent proof.
        catalog = {}
        if once and len(payload["claims"]) > 1:
            payload = copy.deepcopy(payload)
            identities = {}
            for claim in payload["claims"]:
                references = []
                for observation in claim["observations"]:
                    key = json.dumps(observation, sort_keys=True, ensure_ascii=False)
                    if key not in identities:
                        identifier = "observation_" + str(len(identities) + 1)
                        identities[key] = identifier
                        catalog[identifier] = observation
                    references.append({"observation_ref": identities[key]})
                claim["observations"] = references
        policy = run.settings.get("harness.strict_verifier", "deterministic")
        from filemem.agent.planning.plan_demands import question_requirements
        requirements = question_requirements(run.question) if adaptive else []
        def build(group, prior=()):
            # Worst-case checked metadata reserves space for all prior packets.
            context = [*retained, *[claim_review.coverage_context(packet, {
                "supported_obligation_ids": [o["id"] for o in packet.get("task_obligations", [])]})
                for packet in prior]] if adaptive else []
            return claim_review.review_request(payload["question"], group, policy=policy,
                catalog=catalog, retained=context, requirements=requirements)
        groups = (claim_review.adaptive_batches(payload["claims"], build) if adaptive else
                  [payload["claims"]] if once else claim_review.batches(payload["claims"]))
        if adaptive:
            run.trace.append({"event": "support_review_packing", "pending_claims": len(payload["claims"]),
                              "batch_count": len(groups), "retained_claims": len(retained),
                              "whole_observations": True, "character_limit": claim_review.MAX_REQUEST_CHARACTERS})
        total_limit, per_call_limit = self.review_time_limits
        review_allowance = max(0, total_limit - self.review_seconds) if adaptive else total_limit
        deadline = run.clock() + max(0, min(review_allowance, run.deadline - run.clock() - 2))
        rows, unavailable = [], set()
        complete = True
        discarded_bindings = {i for i, key in enumerate(keys)
                              if self.review_verdicts.get(key, {}).get("binding_discarded")} if adaptive else set()
        offset = 0
        for batch_index, group in enumerate(groups):
            run.check(rehash=True)
            request, fmt = claim_review.review_request(payload["question"], group, policy=policy,
                catalog=catalog, retained=retained if adaptive else [], requirements=requirements)
            encoded = json.dumps(request, ensure_ascii=False)
            remaining = min(deadline - run.clock(), run.deadline - run.clock() - 2)
            timeout = min(per_call_limit, remaining if adaptive else remaining / (len(groups) - batch_index))
            issue = None
            failure = None
            verdict = None
            if adaptive and self.review_failed:
                failure = "prior_review_failed"
            elif adaptive and any(keys[i] in self.review_attempts for i in pending[offset:offset + len(group)]):
                failure = "unchanged_review_packet"
            elif once and self.verification_calls >= (3 if adaptive else 1):
                failure = "review_allowance_consumed"
            elif len(encoded) + len(json.dumps(fmt, ensure_ascii=False)) > claim_review.MAX_REQUEST_CHARACTERS:
                failure = "context_limit"
            elif run.calls >= run.settings["harness.max_steps"] or timeout < 0.1:
                failure = "budget_exhausted"
            elif not callable(getattr(run.gateway, "complete", None)):
                failure = "unavailable"
            else:
                run.calls += 1
                self.verification_calls += 1
                if adaptive:
                    self.review_attempts.update(keys[i] for i in pending[offset:offset + len(group)])
                request_settings = {**settings, "_request_timeout": timeout, "_response_format": fmt}
                started = run.clock()
                try:
                    raw = run.complete_model_stage(request_settings, [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": encoded},
                    ], run.authorize_send, purpose="strict_claim_support")
                    verdict = next(iter(json_objects(raw)), None)
                    issue = claim_review.validate_verdict(verdict, group, feedback=adaptive)
                    if adaptive and issue == "obligation_binding_schema":
                        verdict, rejected = claim_review.discard_invalid_ordinary_bindings(
                            verdict, group, feedback=True)
                        if rejected:
                            claim_indices = [pending[offset + i] for i in rejected]
                            discarded_bindings.update(claim_indices)
                            run.trace.append({"event": "support_review_bindings_discarded",
                                              "claim_indices": claim_indices})
                            issue = None
                    if issue:
                        failure = "invalid_response"
                except (FileMemError, OSError, ValueError, TypeError, RecursionError) as exc:
                    failure = review_failure_kind(exc)
                if adaptive and failure:
                    self.review_failed = True
                    self.review_failure_kind = self.review_failure_kind or failure
                # Revocation, cancellation, staleness and the run deadline are
                # application errors, never a reason to publish an old verdict.
                if adaptive:
                    self.review_seconds += max(0, run.clock() - started)
                run.check(rehash=True)
                if run.clock() > deadline and failure is None:
                    failure = "timeout"
                run.trace.append({
                    "event": "support_review", "mode": "strict", "model_step": run.calls,
                    **({"review_round": self.verification_calls,
                        "review_seconds_used": self.review_seconds,
                        "review_budget_seconds": total_limit,
                        "review_call_cap_seconds": per_call_limit,
                        "retained_claims": len(retained)} if adaptive else {}),
                    "policy": run.settings.get("harness.strict_verifier", "deterministic"),
                    "seconds": max(0, run.clock() - started),
                    "outcome": "failed" if failure else "verdict_received",
                    "claim_count": len(group), "claim_offset": offset,
                    "batch_index": batch_index, "batch_count": len(groups),
                    "request_timeout_seconds": timeout,
                    "request_characters": claim_review.request_characters(request, fmt),
                    "reasoning_requested": request_options(settings),
                    **({"failure_kind": failure} if failure else {}),
                    **({"response_schema_issue": issue} if issue else {}),
                })
            if failure:
                # Budget faults (deadline, review allowance, steps, request size)
                # are not content verdicts; advisory publication may keep those
                # claims labelled unverified. Malformed or failed reviewer
                # replies still withhold, and a reviewed packet is never relabelled.
                if (failure in REVIEW_BUDGET_FAULTS or (failure == "prior_review_failed"
                        and self.review_failure_kind in REVIEW_BUDGET_FAULTS)):
                    self.review_timed_out.update(range(offset, offset + len(group)))
                if adaptive and failure == "timeout":
                    self.review_failed = True
                    self.review_failure_kind = self.review_failure_kind or failure
                complete = False
                unavailable.update(range(offset, offset + len(group)))
                rows.extend({"index": i + offset, "supported": False, "type_correct": False}
                            for i in range(len(group)))
                run.trace.append({"event": "support_review_unavailable", "claim_offset": offset,
                                  "claim_count": len(group), "failure_kind": failure})
            else:
                if adaptive:
                    # The last batch sees all previously checked findings. Any
                    # unavailable batch still forbids full-submission completion.
                    complete = verdict["complete"] and not unavailable and not discarded_bindings
                    retained.extend(claim_review.coverage_context(packet, row)
                        for packet, row in zip(group, verdict["claims"])
                        if row["supported"] and row["type_correct"])
                else:
                    complete = complete and verdict["complete"]
                rows.extend({**row, "index": row["index"] + offset} for row in verdict["claims"])
            offset += len(group)
        if adaptive:
            indexed = {}
            for j, index in enumerate(pending):
                row = {**rows[j], "index": index}
                indexed[index] = row
                if j not in unavailable:
                    self.review_verdicts[keys[index]] = {"row": row, "complete": complete,
                                                        "binding_discarded": index in discarded_bindings}
            for i,key in enumerate(keys):
                if i not in indexed:
                    indexed[i] = {**self.review_verdicts[key]["row"], "index": i}
            unavailable = {pending[j] for j in unavailable}
            rows = [indexed[i] for i in range(len(originals))]
            if complete and not unavailable:
                self.review_complete_signatures.add(tuple(keys))
        return {"complete": complete, "claims": rows}, unavailable

    def _verify(self, claims, gaps):
        if self.run.settings.get("harness.strict_verifier", "deterministic") == "deterministic":
            from filemem.claims.strict_support import verify
            return verify(self, claims, gaps)
        if self.run.settings.get("harness.strict_verifier") in {"semantic_once", "semantic_adaptive"}:
            from filemem.claims.strict_support import verify
            local = verify(self, claims, gaps)
            if local["status"] == "admitted":
                return local
            local_task = list(self.verified_task_claims)
            local_sets = list(self.verified_set_claims)
            reviewed = self._verify_model(claims, gaps, local=local)
            # A failed/negative reviewer never erases independently established
            # source findings. No model verdict or cached receipt is reused.
            if not reviewed.get("claims") and local.get("claims"):
                self.verified_task_claims = local_task
                self.verified_set_claims = local_sets
                return {**local, "status": "partial", "complete": False,
                        "gaps": [*local.get("gaps", []), *reviewed.get("gaps", [])]}
            return reviewed
        return self._verify_model(claims, gaps)

    def _verify_model(self, claims, gaps, *, local=None):
        from filemem.agent.planning.task_control import obligation_support_identity
        from filemem.claims.strict_support import _source_text

        run = self.run
        obligations = copy.deepcopy(run.obligations)
        obligation_bindings = {o["id"]: obligation_support_identity(o) for o in obligations}
        payload = {"question": run.question, "claims": [
            {"text": c["text"], "claim_type": c["claim_type"],
             **({"literal_review_required": c["literal_review_required"]}
                if c.get("literal_review_required") else {}),
             **({"basis": "parametric"} if c["claim_type"] == "WORLD" else {}),
             **({"qualification": "indicative", "source_quote": c["quote"],
                 "submitted_assertion": c["submitted_text"]}
                if c.get("qualification") == "indicative" else {}),
             "task_obligations": [{"id": o["id"], "claim": o["claim"],
                                   "claim_type": o["claim_type"],
                                   "scope": scope_text(o), "set_id": o.get("set_id"),
                                   "evidence_scope": o.get("evidence_scope"),
                                   "requirement_ids": o.get("requirement_ids")}
                 for o in obligations if o["claim_type"] == c["claim_type"]
                 and (c["claim_type"] != "AGGREGATE"
                      or o.get("set_id") == c["assessment"]["set_id"])
                 and c["claim_type"] != "WORLD" and not c.get("qualification")],
             **({"set_certificate": c["assessment"], "submitted_assertion": c["submitted_text"]}
                if c["claim_type"] == "AGGREGATE" else {}),
             "observations": [
                {"source_id": e.source_id, "path": run._relative(e), "source_version": e.version,
                 "locus": locus(e), "text": (_source_text(c["claim_type"], e)
                     if run.settings.get("harness.strict_verifier") in {"semantic_once", "semantic_adaptive"} else e.text),
                 "certifies": list(e.certifies)} for e in c["items"]]}
            for c in claims]}
        from filemem.claims.set_claims import referent_packet, check_referents
        for claim, packet in zip(claims, payload["claims"]):
            if claim["claim_type"] == "AGGREGATE" and claim["assessment"].get("requested_referent"):
                packet["referent_check"] = referent_packet(run, claim["assessment"])
        settings = review_request_settings(run.settings)
        prompt = content("claim_verify")
        checked = [(i, cert) for i, claim in enumerate(claims) for cert in (local or {}).get("claims", [])
                   if cert.get("support") == "deterministic_exact_support"
                   and cert["claim"] == claim["text"] and cert["evidence"] == claim["evidence"]]
        self.review_timed_out = set()
        verdict, unavailable = self._review_batches(payload, settings, prompt, checked=checked)
        if unavailable:
            gaps = [*gaps, *[self.gap(claims[index], "review_unavailable") for index in sorted(unavailable)]]
        # Advisory publication keeps deterministically checked claims when the
        # reviewer itself is unavailable, labelled unverified; never as support.
        def keep_unreviewed(index):
            claim = claims[index]
            return (self.advisory_review and index in self.review_timed_out
                    and claim["claim_type"] not in {"AGGREGATE", "WORLD"} and not claim.get("qualification"))
        if len(unavailable) == len(claims) and not any(map(keep_unreviewed, unavailable)):
            return {**self.reject("support_review_unavailable"), "gaps": gaps,
                    "review_failure_kind": "review_unavailable"}
        certificates = []
        admitted = []
        for review_index, (c, check, packet) in enumerate(zip(claims, verdict["claims"], payload["claims"])):
            exact = next((cert for cert in (local or {}).get("claims", [])
                          if cert.get("support") == "deterministic_exact_support"
                          and cert["claim"] == c["text"] and cert["evidence"] == c["evidence"]), None)
            if exact and (run.settings.get("harness.strict_verifier") == "semantic_adaptive"
                          or review_index in unavailable or not check["supported"] or not check["type_correct"]):
                admitted.append(c)
                certificates.append(exact)
                continue
            if review_index in unavailable:
                if keep_unreviewed(review_index):
                    c = {**c, "review_unavailable": True}
                    admitted.append(c)
                    certificates.append({"claim": c["text"], "claim_type": c["claim_type"],
                                         "evidence": c["evidence"], "representation": c["assessment"],
                                         "support": "review_unavailable_unverified"})
                continue
            self._record_producer_outcome(c, check["supported"] and check["type_correct"])
            world = c["claim_type"] == "WORLD"
            qualified = c.get("qualification") == "indicative"
            type_unconfirmed = (not check["type_correct"] and check["supported"] and not world
                                and self.advisory_review and c["claim_type"] != "AGGREGATE")
            if (not check["supported"] or (not check["type_correct"] and not type_unconfirmed)
                    or (world and not check["corpus_independent"])):
                gap = self.gap(c, "type_not_verified" if not check["type_correct"] else "support_not_verified")
                if check.get("gap_code"):
                    gap["review_gap_code"] = check["gap_code"]
                    gap["missing_evidence"] = check.get("missing_evidence", "")
                gaps.append(gap)
                continue
            if c["claim_type"] == "AGGREGATE":
                referent = packet.get("referent_check")
                member_checked = referent is not None and check_referents(referent, check.get("member_referents"))
                if referent is not None:
                    c["assessment"] = {**c["assessment"], "subject_verified": member_checked,
                                       "referent_method": "fallible_member_support_check",
                                       "referent_bindings": check.get("member_referents", []) if member_checked else []}
                if (not check["subject_matches_scope"]
                        or c["assessment"].get("subject_demand") in {"ambiguous_plan", "conflicting_submission"}
                        or (referent is not None and not member_checked)):
                    check["subject_matches_scope"] = False
                    gaps.append(self.gap(c, "set_referent_not_verified"))
            admitted.append(c)
            certificates.append({"claim": c["text"], "claim_type": c["claim_type"],
                                 "supported_obligation_ids": check.get("supported_obligation_ids", []),
                                 "obligation_bindings": {
                                     o["id"]: obligation_bindings[o["id"]]
                                     for o in packet["task_obligations"]
                                     if o["id"] in check.get("supported_obligation_ids", [])},
                                 **({"scope_match": {
                                     "method": "fallible_model_scope_check",
                                     "question_scope_matches": check["subject_matches_scope"],
                                 }} if c["claim_type"] == "AGGREGATE" else {}),
                                 "evidence": c["evidence"], "representation": c["assessment"],
                                 "source_bindings": [{"source_id": e.source_id, "source_version": e.version,
                                                      "locus": locus(e), "content_sha256": hashlib.sha256(e.text.encode()).hexdigest()}
                                                     for e in c["items"]],
                                 "support": ("application_computation_with_model_scope_assessment"
                                             if c["claim_type"] == "AGGREGATE" else
                                             "parametric_unverified" if world else
                                             "quoted_observation_unverified" if qualified else
                                             "model_verified_type_unconfirmed" if type_unconfirmed else
                                             "model_verified_representation_unconfirmed"
                                             if c.get("representation_review_required") else "model_verified"),
                                 "observations": [
                                     run.app.observation_memory.record_support(
                                         e, run.question, c["text"], c["claim_type"], settings,
                                         hashlib.sha256(prompt.encode()).hexdigest()) for e in c["items"]
                                     if c["claim_type"] != "AGGREGATE" and not qualified and not world],
                                 "verifier_model": settings["models.answering.model"],
                                 "verifier_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
        rendered = "\n\n".join(("General background (parametric; not verified from your files): "
                                 if c["claim_type"] == "WORLD" else
                                 "Not separately verified (support review unavailable): "
                                 if c.get("review_unavailable") else "") + c["text"]
                               + (" " if c["evidence"] else "")
                               + "".join(f"[{r['label']}]" for r in c["evidence"]) for c in admitted)
        # Aggregate receipts belong to the whole computation, never one file.
        self.verified_set_claims = [c for c in certificates if c["claim_type"] == "AGGREGATE"]
        self.verified_task_claims = [c for c in certificates if c["support"] in {*MODEL_SUPPORT, "deterministic_exact_support"}]
        pending = run.pending_obligations(rendered)
        if pending:
            gaps.append({"reason": "unresolved_obligations", "obligations": pending,
                         "next_action": "Resolve the listed obligations with current evidence, or explicitly leave them unanswered."})
        if run.plan_missing_requirements:
            gaps.append({"reason": "incomplete_task_coverage",
                         "missing_explicit_requirements": run.plan_missing_requirements,
                         "next_action": "Retain the omitted explicit requirements in the task plan; publish supported findings only as partial until that work is resolved."})
        if not verdict["complete"]:
            gaps.append({"reason": "incomplete_task_coverage",
                         "next_action": "Compare the requested parts with the supported claims; search/read the missing parts without asserting complete coverage."})
        if any(c.get("qualification") == "indicative" for c in admitted):
            gaps.append({"reason": "unverified_observations",
                         "next_action": "Acquire certified support before treating quoted observations as findings."})
        if admitted and all(c["claim_type"] == "WORLD" for c in admitted):
            gaps.append({"reason": "parametric_background_only",
                         "next_action": "Background knowledge does not establish an answer from the files."})
        if not admitted:
            return {**self.reject("support_or_coverage_not_verified"), "gaps": gaps}
        complete = not gaps
        if not complete:
            rendered = UNRESOLVED_HEADER + "\n\n" + rendered
            descriptions = {
                "representation_or_quote_not_certified": "required representation or exact quotation",
                "unsupported_numeric_literal": "numeric support",
                "unsupported_quoted_literal": "quoted literal support",
                "unsupported_date_literal": "date literal support",
                "support_not_verified": "support for additional claims",
                "type_not_verified": "claim-type justification",
                "unresolved_obligations": "remaining planned work",
                "incomplete_task_coverage": "complete coverage of the request",
                "unverified_observations": "certified support for quoted observations",
                "parametric_background_only": "an answer established from the files",
                "review_unavailable": "support review unavailable for additional claims",
            }
            unresolved = list(dict.fromkeys(descriptions.get(g["reason"], g["reason"]) for g in gaps))
            rendered += "\n\nNot established: " + "; ".join(unresolved) + "."
        return {"status": "admitted" if complete else "partial", "answer": rendered,
                "claims": certificates, "complete": complete, "gaps": gaps,
                "verifier": "model_support_check_not_truth_proof"}
