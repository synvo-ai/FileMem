"""Bounded model-assisted support AND coverage review, not certification."""

import hashlib
import json

from filemem.claims.gate import ClaimGate
from filemem.claims.ledger import MAX_VERIFIER_SECONDS, canonical_evidence, locus, strict_json, review_failure_kind
from filemem.errors import FileMemError
from filemem.prompts import content
from filemem.providers.reasoning import review_request_settings, request_options

MAX_PACKET_BYTES = 60000


class EvidenceReviewGate(ClaimGate):
    def validate(self, raw):
        run = self.run
        run.check(rehash=True)
        claims = self.parse(raw)
        if claims is None:
            self.result = {**self.reject("invalid_claim_ledger"),
                           "submission_issues": self._submission_feedback(raw)}
            return self.result
        packet = {
            "question": run.question,
            "claims": [{key: c[key] for key in ("text", "claim_type", "evidence", "quote")
                        if key in c} for c in claims],
            "evidence": [
                {"label": run.labels[e.id], "source_id": e.source_id,
                 "source_version": e.version, "path": run._relative(e),
                 "locus": locus(e), "text": e.text,
                 "representation_capabilities": list(canonical_evidence(run, e).certifies)}
                for e in run.evidence.values()
            ],
            "obligations": run.obligations,
            "coverage_receipts": run.coverage_receipts,
            "coverage": "All currently selected evidence, not all corpus files or stored results.",
        }
        encoded = json.dumps(packet, ensure_ascii=False, sort_keys=True)
        signature = hashlib.sha256(encoded.encode()).hexdigest()
        if signature in self.cache:
            self.result = self.cache[signature]
            return self.result
        result = self._review(encoded, claims)
        run.check(rehash=True)
        self.cache[signature] = self.result = result
        return result

    def _review(self, encoded, claims):
        run = self.run
        if len(encoded.encode()) > MAX_PACKET_BYTES:
            return self.reject("review_context_limit")
        if self.verification_calls >= 2 or run.calls >= run.settings["harness.max_steps"]:
            return self.reject("review_budget_exhausted")
        complete = getattr(run.gateway, "complete", None)
        if not callable(complete):
            return self.reject("reviewer_unavailable")
        run.check(rehash=True)
        run.calls += 1
        self.verification_calls += 1
        settings = {**review_request_settings(run.settings), "_request_timeout": max(MAX_VERIFIER_SECONDS * 0.1, min(MAX_VERIFIER_SECONDS, run.deadline - run.clock()))}
        started = run.clock()
        try:
            raw = run.complete_model_stage(settings, [
                {"role": "system", "content": content("evidence_review")},
                {"role": "user", "content": encoded},
            ], run.authorize_send, purpose="evidence_support_and_coverage")
            if not isinstance(raw, str) or len(raw.encode()) > 16000:
                raise ValueError("invalid review length")
            verdict = strict_json(raw)
            self._validate_verdict(verdict, len(claims))
        except (FileMemError, OSError, ValueError, TypeError, RecursionError) as exc:
            run.check(rehash=True)  # Revocation/cancellation/deadline are never swallowed.
            run.trace.append({"event": "support_review", "model_step": run.calls,
                              "seconds": max(0, run.clock() - started), "outcome": "failed",
                              "failure_kind": review_failure_kind(exc),
                              "reasoning_requested": request_options(settings)})
            return self.reject("review_failed")
        run.check(rehash=True)
        run.trace.append({"event": "support_review", "model_step": run.calls,
                          "seconds": max(0, run.clock() - started), "outcome": "verdict_received",
                          "reasoning_requested": request_options(settings)})
        admitted, gaps = [], []
        for claim, decision in zip(claims, verdict["claims"]):
            quoted = claim.get("quote")
            quote_ok = claim["claim_type"] != "TEXT-VERBATIM" or (
                isinstance(quoted, str) and bool(quoted.strip())
                and any(quoted in e.text for e in claim["items"])
            )
            if decision["status"] == "supported" and quote_ok:
                admitted.append(claim)
            else:
                gaps.append({"claim_index": claim["index"],
                             "reason": decision["status"] if quote_ok else "invalid_quote"})
        gaps.extend({"reason": "missing_requirement", "detail": item}
                    for item in verdict["missing_requirements"])
        gaps.extend({"reason": "review_issue", "detail": item} for item in verdict["issues"])
        if not verdict["complete"]:
            gaps.append({"reason": "incomplete_task_coverage"})
        if not admitted:
            return {**self.reject("no_supported_claims"), "gaps": gaps,
                    "verifier": "model_evidence_review_not_truth_proof"}
        rendered = "\n\n".join(c["text"] + " " + "".join(
            f"[{ref['label']}]" for ref in c["evidence"]) for c in admitted)
        if gaps:
            rendered = ("Partial answer — supported findings only; some requested parts or conflicts "
                        "remain unresolved.\n\n" + rendered)
        return {"status": "partial" if gaps else "admitted", "answer": rendered,
                "claims": [{"claim": c["text"], "claim_type": c["claim_type"],
                            "evidence": c["evidence"], "support": "model_reviewed"} for c in admitted],
                "complete": not gaps, "gaps": gaps,
                "verifier": "model_evidence_review_not_truth_proof"}

    @staticmethod
    def _validate_verdict(value, count):
        if (not isinstance(value, dict)
                or set(value) != {"complete", "claims", "missing_requirements", "issues"}
                or type(value["complete"]) is not bool
                or not isinstance(value["claims"], list) or len(value["claims"]) != count):
            raise ValueError("invalid verdict")
        for index, item in enumerate(value["claims"]):
            if (not isinstance(item, dict) or set(item) != {"index", "status"}
                    or type(item["index"]) is not int or item["index"] != index
                    or item["status"] not in ("supported", "unsupported", "contradicted", "uncertain")):
                raise ValueError("invalid claim verdict")
        for key in ("missing_requirements", "issues"):
            if (not isinstance(value[key], list) or len(value[key]) > 12
                    or any(not isinstance(item, str) or not 1 <= len(item) <= 500 for item in value[key])):
                raise ValueError("invalid review gaps")
