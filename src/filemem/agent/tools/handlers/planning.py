"""Tools that change the task plan or the fidelity at which a source is read."""

from filemem.agent.service import RunService


class PlanningHandlers(RunService):
    """Tools that change the task plan or the fidelity at which a source is read."""

    def update_plan(self, request):
        args = request.args
        return self.run.plan.update(args)

    def plan_escalation(self, request):
        args = request.args
        return self.run.app.plan_escalation(
            args["query"],
            args["claim_type"],
            args.get("source_id"),
            args["limit"],
        )

    def escalate(self, request):
        """Promote one file, then drop evidence collected before its publication."""
        args = request.args
        self.run.filesystem.resolve(
            {"source_id": args["source_id"], "path": args["path"]}
        )
        result = self.run.app.escalate_document(
            args["source_id"], args["path"]
        )
        self.run.check(rehash=True)
        # Escalation publishes content and bumps the global revision;
        # it rechecks access itself. Any indexed text evidence and
        # claim-plan labels collected before publication are stale;
        # discard them so the model must search/read the new layer
        # instead of failing later with a misleading revision error.
        self.run.evidence.clear()
        self.run.lineage.clear()
        self.run.labels.clear()
        self.run.filesystem_evidence.clear()
        self.run.obligations.clear()
        self.run.obligation_seq = 0
        self.run.plan_required_count = 0
        self.run.plan_missing_requirements = 0
        self.run.revision = self.run.app.store.revision()
        return result
