"""Which set a call works on: a new one, the next page, or a replacement."""

import copy
import re

from filemem.agent.service import RunService
from filemem.agent.sets.request import changes_filter, scope_of
from filemem.errors import FileMemError

_FILTERS_OF_A_NEW_SET = (
    "extension", "status", "level", "text", "text_match", "path_prefix", "path", "reduce",
)


class SetScope(RunService):
    """Which set a call works on: a new one, the next page, or a replacement."""

    def default_source(self, args):
        """Fill in the only active source; with several, keep the all-source scope."""
        if not args.get("source_id") and args.get("set_id") is None:
            active = [row["id"] for row in self.run.app.sources() if row.get("active")]
            if len(active) == 1:
                args["source_id"] = active[0]

    def resolve(self, request):
        """Bind the call to the pending set, replace that set, or leave it as new."""
        if self.run.coverage_followup_required:
            self._resolve_pending(request)
        self._replace_named_set(request)
        self._move_source_id(request.args)

    def pending_page(self):
        """The latest set that still has a next page, if any."""
        return next((
            receipt for receipt in reversed(self.run.coverage_receipts)
            if not receipt.get("superseded")
            and type(receipt.get("next_offset")) is int
            and isinstance(receipt.get("set_id"), str)
            and receipt.get("complete") is not True
        ), None)

    def _resolve_pending(self, request):
        pending = self.pending_page()
        if pending is None:
            self.run.coverage_followup_required = False
        elif changes_filter(request.args, pending):
            # An explicit new filter defines a new boundary. Replace the
            # incomplete set instead of answering with its next page; the
            # result's boundary_notice says that the old set stays incomplete.
            self._supersede(request, pending)
            self._start_new_set(request.args, pending)
            request.recorded_scope = scope_of(request.args)
        else:
            self._continue(request, pending)

    @staticmethod
    def _continue(request, pending):
        """Use the stored set and its exact next page.

        Stale projection or offset arguments cannot skip or alter that page.
        """
        groups = pending.get("group_by") is not None
        if groups:
            request.group_operation = pending.get("group_reduce")
        previous_scope = pending.get("scope_filters")
        request.recorded_scope = copy.deepcopy(previous_scope) if isinstance(previous_scope, dict) else {}
        request.is_continuation = True
        request.args = {
            "source_id": pending.get("source_id"),
            "set_id": pending["set_id"],
            "offset": pending["next_offset"],
            "limit": pending.get("limit", 20),
            "fields": pending.get("fields") or None,
            "labels": pending.get("labels") or None,
            "where": pending.get("where") or None,
        }
        if groups:
            request.args.update(
                group_by=pending["group_by"], reduce_label=pending.get("reduce_label"))

    def _replace_named_set(self, request):
        """Treat a changed filter next to a set_id as a new set.

        This also covers a set without a next page that stays incomplete because
        some of its files have no indexed text.
        """
        args = request.args
        if args.get("set_id") is None or all(args.get(key) is None for key in _FILTERS_OF_A_NEW_SET):
            return
        prior = next((
            receipt for receipt in reversed(self.run.coverage_receipts)
            if receipt.get("set_id") == args["set_id"] and not receipt.get("superseded")
        ), None)
        if prior is None or not changes_filter(args, prior):
            return
        if prior.get("complete") is not True:
            self._supersede(request, prior)
        request.recorded_scope = scope_of(args)
        self._start_new_set(args, prior)

    def _supersede(self, request, receipt):
        for other in self.run.coverage_receipts:
            if other.get("set_id") == receipt["set_id"]:
                other["superseded"] = True
                other["superseded_reason"] = "explicit_scope_refinement"
        request.replaced_set_id = receipt["set_id"]
        self.run.coverage_followup_required = False

    @staticmethod
    def _start_new_set(args, replaced):
        args.pop("set_id", None)
        args.pop("offset", None)
        if not args.get("source_id"):
            args["source_id"] = replaced.get("source_id")

    def _move_source_id(self, args):
        """Accept a known source id that a model put in the set_id slot.

        Source ids are 32 hex characters and set ids are SHA-256. Only a local
        source matches, and collect still applies the ordinary scope checks.
        """
        value = args.get("set_id")
        if (not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value)
                or args.get("source_id") not in (None, value)):
            return
        try:
            self.run.app._source(value)
        except FileMemError:
            return
        args["source_id"] = args.pop("set_id")
