"""Checking that every currency amount in a draft comes from cited evidence."""

import json

from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.claims.literal_numbers import currency_literals, decimal_values, support_values


class AmountCheck(RunService):
    """Checking that every currency amount in a draft comes from cited evidence."""

    def check(self, draft):
        literals = currency_literals(draft.text)
        values = {item.value for item in literals if item.value is not None}
        unreadable = [item for item in literals if item.value is None]
        if not values and not unreadable:
            return
        cited = [item for item in self.run.evidence.values()
                 if self.run.labels.get(item.id) in draft.citations]
        unsupported = sorted(values - self._supported_values(draft, cited))
        if unsupported or unreadable:
            raise self._unsupported_amount(unsupported, unreadable, cited)

    def _supported_values(self, draft, cited):
        """Amounts in the cited text, in cited complete reductions, or derived from them."""
        supported = set().union(*(support_values(item.text) for item in cited))
        cited_paths = {(item.source_id, item.path) for item in cited}
        for receipt in self.run.coverage_receipts:
            if receipt.get("complete") is not True:
                continue
            reduction = receipt.get("reduction") or {}
            operand_paths = {
                (item.get("source_id"), item.get("path"))
                for item in reduction.get("operands") or [] if isinstance(item, dict)
            }
            value = reduction.get("value")
            is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if is_number and operand_paths and operand_paths <= cited_paths:
                supported.update(decimal_values([value]))
        for receipt in self.run.answer_evidence.currency_derivation_receipts(draft.text):
            supported.update(decimal_values([receipt["result"]]))
            self.run.trace.append({
                "model_step": self.run.calls,
                "event": "currency_arithmetic_receipt_accepted",
                "receipt": receipt,
            })
        return supported

    def _unsupported_amount(self, unsupported, unreadable, cited):
        self.run.trace.append({
            "model_step": self.run.calls,
            "event": "currency_literal_not_grounded",
            "count": len(unsupported) + len(unreadable),
        })
        amounts = [format(value, "f") for value in unsupported]
        options = self.run.answer_evidence.currency_source_repair_options(cited)
        repair_hint = (
            " The cited PDF excerpts may not preserve spatial value-label bindings. "
            "If tools and budget remain, inspect an appropriate current source location "
            "using one option below. Keep a supplied inspection question unchanged so "
            "the original requested relationship is preserved. If a question is required, "
            "include all needed operands, not just the rejected amount. These are navigation only, "
            "not content support or permission grants: "
            + json.dumps(options, ensure_ascii=True)
            if options else ""
        )
        return FileMemError(
            "Currency amount(s) "
            + ", ".join([*amounts, *(item.raw[:80] for item in unreadable[:8])])
            + " are not present in the cited evidence or a complete cited reduction. "
            "Read the exact source range or remove the unsupported amount." + repair_hint,
            "invalid_citations",
            1,
            details={"reason": "currency_literal_not_grounded",
                     "unsupported_values": amounts[:32],
                     "invalid_literal_count": len(unreadable),
                     "source_read_options": options},
        )
