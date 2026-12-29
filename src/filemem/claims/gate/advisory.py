"""Advisory representation review and deterministic literal grounding."""

import copy
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from filemem.errors import FileMemError
from filemem.knowledge.evidence.observations import _quote_key
from filemem.prompts import content
from filemem.claims import review as claim_review
from filemem.claims import diagnostics as claim_diagnostics
from filemem.agent.planning import task_control
from filemem.claims.ledger import (
    CONCLUSION_PREFIX,
    FINDINGS_HEADING,
    MODEL_SUPPORT,
    PARTIAL_HEADER,
    PARTIAL_NOTE,
    RETAINED_TRAILER,
    UNRESOLVED_HEADER,
)
from filemem.claims.ledger import conclusion_text, locus, json_objects


class AdvisoryReview:
    """Advisory representation review and deterministic literal grounding."""

    def _advisory_representation_review(self, claims, result):
        """Advisory gates: review content of claims dropped only for representation.

        Runs after the ordinary flow, so certified acquisition (page or image
        escalation) keeps priority: nothing happens if a page, image or parse
        promotion just completed, because the next validation reassesses with
        the new evidence. An index search cannot certify a representation, so
        it does not defer the review. Otherwise claims whose only fault is representation or
        quote shape (not missing support, not AGGREGATE) get the same model
        entailment review; entailed ones are published with support
        ``model_verified_representation_unconfirmed`` and the result stays
        partial with its representation gaps.
        """
        run = self.run
        # Defer only to a completed promotion (page/image/parse) that may
        # certify the claim's representation; an index search cannot.
        promoted = self.last_action_completed and any(
            operation != "search" for operation in getattr(self, "last_round_operations", ()))
        if (not self.advisory_review or not claims or promoted
                or result.get("status") == "admitted"):
            return result
        admitted = {(c.get("claim"), json.dumps(c.get("evidence"), sort_keys=True))
                    for c in result.get("claims", [])}
        candidates = []
        for claim in claims:
            reasons = set(claim.get("assessment", {}).get("reasons", []))
            if (claim.get("assessment", {}).get("status") == "unmet" and reasons
                    and reasons <= {"representation_mismatch", "missing_quote", "quote_not_found"}
                    and claim["claim_type"] != "AGGREGATE" and claim.get("items")
                    and (claim["text"], json.dumps(claim["evidence"], sort_keys=True)) not in admitted):
                # Literals follow the same rule as representation-ready claims:
                # an exact contradiction (quoted phrase, same-unit quantity) is
                # still refused deterministically, while a derived value such as
                # a count of listed items goes to semantic review only under a
                # semantic verifier. Ungrounded literals are never admitted
                # without that review.
                failure = ("unsupported_date_literal" if not self._date_literals_grounded(claim)
                           else "unsupported_numeric_literal" if not self._numbers_grounded(claim)
                           else None)
                if failure and self.literal_review_route(
                        claim, run.settings.get("harness.strict_verifier")) != "semantic_required":
                    continue
                extra = {"literal_review_required": failure} if failure else {}
                candidates.append({**claim, **extra, "representation_review_required": sorted(reasons)})
        if not candidates:
            return result
        run.trace.append({"event": "claim_representation_review_routed", "claims": len(candidates),
                          "authority": "none_requires_semantic_support"})
        kept_verified = list(self.verified_task_claims)
        try:
            reviewed = self._verify(candidates, [])
        except FileMemError:
            self.verified_task_claims = kept_verified
            return result
        self.verified_task_claims = kept_verified
        added = [c for c in reviewed.get("claims", [])
                 if c.get("support") == "model_verified_representation_unconfirmed"]
        if not added:
            return result
        rendered = "\n\n".join(c["claim"] + " " + "".join(f"[{r['label']}]" for r in c["evidence"])
                                 for c in added)
        base = result.get("answer") if result.get("status") == "partial" else (
            UNRESOLVED_HEADER)
        run.trace.append({"event": "claim_representation_review_admitted", "claims": len(added)})
        return {**result, "status": "partial", "complete": False,
                "reason": result.get("reason") if result.get("status") == "partial" else "representation_unconfirmed",
                "claims": [*result.get("claims", []), *added],
                "answer": base.rstrip() + "\n\n" + rendered}

    def _with_conclusion(self, raw, result):
        """Advisory gates: append the ledger's optional conclusion, labelled.

        The conclusion is the model's direct answer (an option, yes/no, a
        computed value) inferred from its claims. It is never a claim, carries
        no certificate, supports no obligation and has its citation labels
        removed; it is shown only next to admitted or partial findings.
        """
        run = self.run
        if (run.settings.get("harness.publication_gates", "advisory") != "advisory"
                or result.get("status") not in {"admitted", "partial"}
                or not isinstance(raw, str)):
            return result
        conclusion = next((
            conclusion_text(value.get("conclusion")) for value in json_objects(raw)
            if value.get("outcome") == "answered" and isinstance(value.get("claims"), list)
            and value.get("conclusion")), None)
        if not conclusion:
            return result
        run.trace.append({"event": "unverified_conclusion_published", "status": result["status"]})
        # Lead with the direct answer; the checked findings follow as support.
        # A partial outcome keeps one explicit note instead of stacked hedges.
        body = result["answer"].strip()
        for header in (PARTIAL_HEADER, UNRESOLVED_HEADER):
            if body.startswith(header):
                body = body[len(header):].lstrip()
        if body.endswith(RETAINED_TRAILER):
            body = body[:-len(RETAINED_TRAILER)].rstrip()
        answer = CONCLUSION_PREFIX + conclusion + "\n\n" + FINDINGS_HEADING + "\n\n" + body
        if result["status"] == "partial":
            answer += "\n\n" + PARTIAL_NOTE
        return {**result, "conclusion": conclusion, "answer": answer}

    def _retain_semantic_findings(self, result):
        """Retain only previously assessed wording after live source revalidation.

        Same-run receipts are support assessments, never generated source facts.
        New wording cannot inherit them; checkpoint restore does not restore them.
        """
        run = self.run
        context = (hashlib.sha256(run.question.encode()).hexdigest(),
                   run.settings.get("models.answering.model"),
                   run.settings.get("models.answering.base_url"),
                   hashlib.sha256(content("claim_verify").encode()).hexdigest())
        fresh = [cert for cert in result.get("claims", []) if cert.get("support") in MODEL_SUPPORT]
        adaptive = run.settings.get("harness.strict_verifier") == "semantic_adaptive"
        if fresh:
            prior = self.semantic_findings if adaptive and self.semantic_findings_context == context else []
            self.semantic_findings = copy.deepcopy(fresh + [c for c in prior if not any(
                c["claim"] == v["claim"] and c["evidence"] == v["evidence"] for v in fresh)])[:12]
            self.semantic_findings_context = context
            if not adaptive:
                return result
        if (result["status"] == "admitted" or not self.semantic_findings
                or self.semantic_findings_context != context):
            return result
        run.check(rehash=True)
        retained = []
        repairs = self.ledger_repairs
        for cert in self.semantic_findings:
            try:
                claim = self._adapt({"outcome": "answered", "claims": [{
                    "text": cert["claim"], "claim_type": cert["claim_type"],
                    "evidence": copy.deepcopy(cert["evidence"])}]})[0]
                bindings = [{"source_id": e.source_id, "source_version": e.version,
                             "locus": locus(e), "content_sha256": hashlib.sha256(e.text.encode()).hexdigest()}
                            for e in claim["items"]]
                if (claim["assessment"]["status"] == "unmet" or bindings != cert["source_bindings"]
                        or self.literal_review_route(claim, run.settings.get("harness.strict_verifier")) == "reject"):
                    continue
                saved = copy.deepcopy(cert)
                valid_ids = {o["id"] for o in run.obligations
                             if saved.get("obligation_bindings", {}).get(o["id"])
                             == task_control.obligation_support_identity(o)}
                saved["supported_obligation_ids"] = [i for i in saved["supported_obligation_ids"] if i in valid_ids]
                saved["obligation_bindings"] = {i: v for i, v in saved.get("obligation_bindings", {}).items() if i in valid_ids}
                saved["receipt_revalidation"] = "same_run_live_source_bindings"
                retained.append(saved)
            except (ValueError, TypeError, KeyError, RecursionError):
                continue
            finally:
                self.ledger_repairs = repairs
        if not retained:
            return result
        current = [cert for cert in result.get("claims", [])
                   if cert.get("support") in {"deterministic_exact_support", "deterministic_path_observation"}
                   and not any(cert["claim"] == old["claim"] and cert["evidence"] == old["evidence"] for old in retained)]
        certificates = [*retained, *current][:12]
        self.verified_task_claims = [c for c in certificates if c.get("support") in {
            *MODEL_SUPPORT, "deterministic_exact_support"}]
        self.verified_set_claims = []
        rendered = "\n\n".join(c["claim"] + " " + "".join(f"[{r['label']}]" for r in c["evidence"])
                                for c in certificates)
        pending = run.pending_obligations(rendered)
        gaps = list(result.get("gaps", []))
        if not adaptive:
            gaps.append({"reason": "review_unavailable", "review_failure_kind": "allowance_consumed",
                "next_action": "Preserve rechecked prior findings; new assertions have not been reviewed."})
        if pending:
            gaps.append({"reason": "unresolved_obligations", "obligations": pending})
        run.trace.append({"event": "semantic_findings_retained", "claims": len(retained),
                          "source_revalidated": True, "additional_review_calls": 0})
        return {"status": "partial", "answer": PARTIAL_HEADER + "\n\n" + rendered
                + "\n\n" + RETAINED_TRAILER,
                "claims": certificates, "complete": False, "gaps": gaps,
                "reason": "retained_model_findings", "verifier": "revalidated_same_run_support_assessment"}

    def _trace_claim_diagnostics(self, claims, result):
        """Bounded, content-free per-claim record: no source or model-written text."""
        run = self.run
        if self.ledger_repairs:
            run.trace.append({"event": "claim_ledger_normalized",
                              "repairs": [dict(r) for r in self.ledger_repairs[:12]],
                              "authority": "none_spelling_only"})
        by_claim = {}
        for gap in result.get("gaps", []):
            if isinstance(gap, dict) and isinstance(gap.get("claim_index"), int):
                by_claim.setdefault(gap["claim_index"], []).append(str(gap.get("reason")))
        records = [claim_diagnostics.claim_record(claim, claim.get("index", position),
                                                  by_claim.get(claim.get("index", position), []), result)
                   for position, claim in enumerate(claims[:claim_diagnostics.MAX_TRACE_RECORDS])]
        review_gaps = {g.get("claim_index"): g.get("review_gap_code") for g in result.get("gaps", [])
                       if g.get("review_gap_code") in claim_review.GAP_CODES}
        for record in records:
            if record.get("claim_index") in review_gaps:
                record["review_gap_code"] = review_gaps[record["claim_index"]]
        run.trace.append({
            "event": "claim_ledger_diagnostics", "result_status": result.get("status"),
            "result_reason": result.get("reason"), "claim_count": len(claims),
            "hint_kinds": [h["reason"] for h in self.correction_hints],
            "claims": records, "content": "none",
        })

    @staticmethod
    def _numbers_grounded(claim):
        if (claim.get("assessment", {}).get("status") == "record_scoped"
                and claim["text"] == claim["assessment"].get("canonical_statement")):
            return True
        def numbers(text, *, source=False):
            """Claim numbers are whole tokens; source numbers are any digit run.

            A source writes "24th", "9am-1pm" or "2024年"; a claim that says
            "24", "9" or "2024" is literally present, so source digit runs are
            not required to end at a word boundary. A hyphen is a sign only at
            a token start; in "2014-2015" or "9-12" it joins two values.
            """
            result = set()
            number = r"\d+(?:,\d{3})*(?:\.\d+)?"
            patterns = ((rf"(?<!\d)(-?)({number})",) if source else
                        (rf"(?<![\w-])(-?)({number})(?!\w)", rf"(?<=\w-)()({number})(?!\w)"))
            for pattern in patterns:
                for match in re.finditer(pattern, text):
                    sign, digits = match.group(1), match.group(2)
                    if source and sign and match.start() and text[match.start() - 1].isalnum():
                        sign = ""
                    try:
                        result.add(Decimal(sign + digits.replace(",", "")))
                    except InvalidOperation:
                        pass
            return result

        observed = set().union(*(numbers(e.text, source=True) for e in claim["items"]))
        computed = claim.get("assessment", {}).get("computed_value")
        if claim.get("assessment", {}).get("status") == "record_scoped":
            observed.update(numbers(str(computed), source=True))
        return numbers(claim["text"]) <= observed

    @staticmethod
    def _quoted_literals_grounded(claim):
        """Reject invented exact phrases before invoking the fallible verifier."""
        quoted = re.findall(r'["“]([^"”\n]{2,200})["”]', claim["text"])
        if not quoted:
            return True
        # Same extraction-only normalization as quote certification: PDF line
        # wraps and typographic quotes must not hide a phrase that is present.
        observed = _quote_key(" ".join(e.text for e in claim["items"])).casefold()
        return all(_quote_key(value).casefold() in observed for value in quoted)

    @staticmethod
    def _date_literals_grounded(claim):
        dates = re.findall(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b", claim["text"])
        if not dates:
            return True
        observed = " ".join(e.text for e in claim["items"])
        return all(value in observed for value in dates)

    @classmethod
    def literal_review_route(cls, claim, mode, *, check_quotes=True):
        """Literal mismatch is uncertainty, not entailment or automatic conflict.

        Only explicit semantic policies can assess uncertain notation. An exact
        phrase still must match. A differing unscaled quantity with the same
        explicit unit stays refused; conversions/magnitudes/dates need review.
        This deliberately does not normalize locale-dependent dates or currencies.
        """
        if check_quotes and not cls._quoted_literals_grounded(claim):
            return "reject"
        date_ok = cls._date_literals_grounded(claim)
        number_ok = cls._numbers_grounded(claim)
        if date_ok and number_ok:
            return "literal_checks_passed"
        if mode not in {"semantic_once", "semantic_adaptive"}:
            return "reject"
        source = " ".join(e.text for e in claim["items"])
        # Exact date comparisons, scale words and suffix notation cannot be
        # resolved by a digit lexer. They still require actual semantic support.
        notation = r"\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:hundred|thousand|million|billion|trillion)\b|\d(?:k|m|bn)\b"
        dates = r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b"
        if (not date_ok or re.search(notation, source + " " + claim["text"], re.I)
                or re.search(dates, source + " " + claim["text"])
                or re.search(r"\d[.,]\d", source + " " + claim["text"])):
            return "semantic_required"
        quantity = r"(?<![\w.-])(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*(days?|hours?|minutes?|seconds?|weeks?|months?|years?|dollars?|euros?|percent|%)(?!\w)"
        def quantities(text):
            values = {}
            for value, unit in re.findall(quantity, text, re.I):
                unit = unit.lower().rstrip("s") if unit != "%" else "percent"
                values.setdefault(unit, set()).add(Decimal(value.replace(",", "")))
            from filemem.claims.literal_numbers import currency_literals
            for literal in currency_literals(text):
                currency = re.search(r"(?:US|S)\$|\$|USD|SGD", literal.raw, re.I)
                if currency and literal.value is not None:
                    values.setdefault(currency.group().upper(), set()).add(literal.value)
            return values
        observed, asserted = quantities(source), quantities(claim["text"])
        for unit, values in asserted.items():
            if unit in observed and not values <= observed[unit] and set(observed) == {unit}:
                return "reject"
        return "semantic_required"
