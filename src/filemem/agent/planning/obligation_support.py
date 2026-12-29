"""Checking that evidence supports an obligation before it is marked done."""

from filemem.agent.planning import task_control
from filemem.agent.planning.bound_obligation import BoundObligation
from filemem.agent.service import RunService
from filemem.claims.citations import citation_labels
from filemem.claims.ledger import MODEL_SUPPORT, canonical_evidence
from filemem.knowledge.evidence.observations import assess


class ObligationSupport(RunService):
    """Checking that evidence supports an obligation before it is marked done."""

    def check(self, item, answer=None):
        """Record why an obligation is not supported yet, and correct its status.

        In strict mode, completion also requires a claim that the claim gate
        verified. Other modes check the bindings between plan and evidence.
        """
        bound = BoundObligation(self.run, item, answer)
        reasons = self._plan_reasons(item)
        claims = []
        if self._is_strict and bound.claim_type == "AGGREGATE":
            reasons += self._aggregate_reasons(bound)
            reasons = list(dict.fromkeys(reasons))
        else:
            if self._needs_verified_claim(bound):
                claims = self._verified_claims(bound)
                if claims:
                    # Judge only this obligation's verified sentences, not the
                    # rest of the answer.
                    bound.answer = "\n".join(
                        claim["claim"] + " " + "".join(f"[{ref['label']}]" for ref in claim["evidence"])
                        for claim in claims)
                else:
                    reasons.append("task_claim_not_verified")
            reasons += self._set_reasons(bound)
            reasons += self._evidence_reasons(bound, claims)
            reasons += self._open_question_reasons(item)
            if bound.is_set_claim and not bound.complete_set_receipts:
                reasons.append("set_coverage_unverified")
            if answer is not None:
                reasons += self.run.answer_grounding.reasons(bound, reasons)
        item["support_check"] = reasons
        if not reasons and self._uses_semantic_review and any(
                claim.get("support") in MODEL_SUPPORT for claim in claims):
            item["status"] = "satisfied"
        if item["status"] == "satisfied" and reasons:
            item["status"] = "conflicting" if item["counterevidence_labels"] else "unresolved"

    @property
    def _is_strict(self):
        return self.run.settings["harness.claim_admissibility"] == "strict"

    @property
    def _uses_semantic_review(self):
        return self.run.settings.get("harness.strict_verifier") in {"semantic_once", "semantic_adaptive"}

    @staticmethod
    def _plan_reasons(item):
        check, reasons = item.get("requirement_check", {}), []
        if check.get("unverified_ids"):
            reasons.append("requirement_binding_unverified")
        if check.get("split_required"):
            reasons.append("compound_obligation_split_required")
        return reasons

    @staticmethod
    def _open_question_reasons(item):
        reasons = []
        if item["gaps"]:
            reasons.append("known_gaps")
        if item["counterevidence_labels"]:
            reasons.append("counterevidence")
        return reasons

    @staticmethod
    def _is_bound_claim(claim, item, answer):
        """Whether a verified claim still belongs to this obligation and answer."""
        return (item["id"] in claim["supported_obligation_ids"]
                and claim.get("obligation_bindings", {}).get(item["id"])
                == task_control.obligation_support_identity(item)
                and claim["claim"] in answer)

    def _needs_verified_claim(self, bound):
        return (bound.answer is not None and self._is_strict
                and (bound.item["status"] == "satisfied" or self._uses_semantic_review))

    def _verified_claims(self, bound):
        claims = []
        for claim in getattr(self.run.claim_gate, "verified_task_claims", []):
            labels = {ref["label"] for ref in claim["evidence"]}
            if (claim["claim_type"] == bound.claim_type and labels
                    and labels <= bound.labels and labels <= bound.cited_labels
                    and self._is_bound_claim(claim, bound.item, bound.answer)):
                claims.append(claim)
        return claims

    def _aggregate_reasons(self, bound):
        """A strict total rests on the set it was computed from."""
        from filemem.claims.set_claims import assess_set_claim

        item, answer, reasons = bound.item, bound.answer, []
        certification = assess_set_claim(self.run, {
            "set_id": item.get("set_id"),
            "items": [canonical_evidence(self.run, evidence) for evidence in bound.support],
        })
        item["certification"] = certification
        if not bound.labels and certification.get("operation") != "count":
            reasons.append("missing_support")
        reasons += certification["reasons"]
        reasons += self._open_question_reasons(item)
        if answer is not None and not any(
                claim["representation"].get("set_id") == item.get("set_id")
                and claim["scope_match"]["question_scope_matches"] is True
                and self._is_bound_claim(claim, item, answer)
                and bound.labels <= citation_labels(answer)
                for claim in getattr(self.run.claim_gate, "verified_set_claims", [])):
            reasons.append("set_claim_not_verified")
        return reasons

    @staticmethod
    def _set_reasons(bound):
        if not bound.is_set_claim:
            return []
        if not bound.item.get("set_id"):
            return ["missing_set_receipt"]
        if not bound.set_receipts:
            return ["unknown_set_receipt"]
        if not bound.complete_set_receipts:
            return ["set_receipt_incomplete"]
        files = bound.files_of(bound.labels)
        return [] if files and files <= bound.set_members else ["support_outside_set_members"]

    def _evidence_reasons(self, bound, claims):
        if not bound.labels:
            return ["missing_support"]
        reasons = self._certification_reasons(bound, claims) if self._is_strict else []
        certified = any(bound.claim_type in getattr(evidence, "certifies", ())
                        for evidence in bound.support)
        if not certified and not bound.has_computed_result:
            reasons.append("support_not_certified")
        return reasons

    def _certification_reasons(self, bound, claims):
        """Ask whether this kind of evidence can carry this kind of claim."""
        item = bound.item
        certification = assess(
            bound.claim_type,
            [canonical_evidence(self.run, evidence) for evidence in bound.support],
            item.get("support_quote"))
        ignored = {"set_coverage_unverified"}
        if (self._uses_semantic_review and item.get("support_quote") is None
                and any(claim.get("support") == "model_verified" for claim in claims)):
            # A current semantic verdict may replace a missing quote; the
            # model's own satisfied flag may not.
            ignored.add("missing_quote")
        if bound.has_computed_result:
            ignored.add("representation_mismatch")
        reasons = [reason for reason in certification["reasons"] if reason not in ignored]
        if bound.has_computed_result:
            certification = {
                **certification,
                "status": "set_field_supported",
                "reasons": reasons,
                "support_method": "complete_application_set_receipt",
            }
        item["certification"] = certification
        return reasons
