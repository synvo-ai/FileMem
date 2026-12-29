"""Following a paged set to its end."""

from filemem.agent.service import RunService


class SetPages(RunService):
    """Following a paged set to its end."""

    def complete_chain(self, set_id, fields, labels, where=None):
        """Promote only contiguous pages of the same persisted projection."""
        if not set_id:
            return
        wanted_fields = list(fields or [])
        wanted_labels = list(labels or [])
        wanted_where = where or []
        pages = [
            receipt for receipt in self.run.coverage_receipts
            if receipt.get("set_id") == set_id
            and receipt.get("fields", []) == wanted_fields
            and receipt.get("labels", []) == wanted_labels
            and (receipt.get("where") or []) == wanted_where
        ]
        pages.sort(key=lambda receipt: receipt.get("offset", -1))
        expected = 0
        previous_offset = None
        previous_page = None
        for receipt in pages:
            page_identity = (
                receipt.get("offset"), receipt.get("next_offset"),
                receipt.get("limit"), receipt.get("content_complete", True),
            )
            if receipt.get("offset") == previous_offset:
                if page_identity == previous_page:
                    continue
                return
            if receipt.get("offset") != expected:
                return
            next_offset = receipt.get("next_offset")
            previous_offset = receipt.get("offset")
            previous_page = page_identity
            if next_offset is None:
                if receipt.get("exhaustive") and all(
                    page.get("content_complete", True) for page in pages
                ):
                    for page in pages:
                        page["complete"] = True
                        page["coverage_status"] = "complete"
                return
            if type(next_offset) is not int or next_offset <= expected:
                return
            expected = next_offset

    def pending_receipt(self):
        if not self.run.coverage_followup_required:
            return None
        for receipt in reversed(self.run.coverage_receipts):
            if (
                isinstance(receipt, dict)
                and not receipt.get("superseded")
                and type(receipt.get("next_offset")) is int
            ):
                return receipt
        return None

    def pending_member(self, source_id, path):
        receipt = self.pending_receipt()
        if receipt is None or not isinstance(source_id, str) or not isinstance(path, str):
            return False
        return (source_id, path) in {
            tuple(ref) for ref in receipt.get("member_refs", [])
            if isinstance(ref, (tuple, list)) and len(ref) == 2
        }

    def pending_result_ref(self, ref):
        receipt = self.pending_receipt()
        if receipt is None or not isinstance(ref, str):
            return False
        record = self.run.results.get(ref)
        if not isinstance(record, dict) or record.get("tool") != "analyze_set":
            return False
        payload = record.get("payload")
        return bool(
            isinstance(payload, dict)
            and payload.get("set_id") == receipt.get("set_id")
            and payload.get("offset") == receipt.get("offset")
            and payload.get("next_offset") == receipt.get("next_offset")
        )
