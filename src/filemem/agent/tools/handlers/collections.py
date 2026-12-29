"""Tools over sets of files and dated events."""

from filemem.agent.answers.wording.coverage import classify_coverage
from filemem.agent.service import RunService


class CollectionHandlers(RunService):
    """Tools over sets of files and dated events."""

    def analyze_set(self, request):
        return self.run.set_analysis.analyze(request.call)

    def collect(self, request):
        args = request.args
        result = self.run.app.collect(
            source_id=args.get("source_id"),
            extension=args.get("extension"),
            status=args.get("status"),
            level=args.get("level"),
            event_kind=args.get("event_kind"),
            modified_after=args.get("modified_after"),
            modified_before=args.get("modified_before"),
            text=args.get("text"),
            reduce=args.get("reduce"),
            offset=args.get("offset", 0),
            limit=args.get("limit", 50),
            expect_generation=args.get("expect_generation"),
            persist=bool(args.get("persist", False)),
            set_id=args.get("set_id"),
            owner_only=bool(args.get("owner_only", False)),
        )
        result["coverage_status"] = classify_coverage(result)
        self.run.coverage_receipts.append({
            "set_id": result.get("set_id"),
            "exhaustive": bool(result.get("exhaustive")),
            "coverage_status": result["coverage_status"],
            "observed": result.get("observed"),
            "count": result.get("count"),
            "reduction": result.get("reduction"),
            "coverage": result.get("coverage", ""),
        })
        return result

    def map_extract(self, request):
        args = request.args
        result = self.run.app.map_extract(
            args["set_id"], args["fields"], args.get("limit", 200),
            args.get("reduce"),
            args.get("labels"),
            where=args.get("where"),
        )
        certificate = result.get("certificate") or {}
        boundary = certificate.get("set_boundary") or {}
        result["coverage_status"] = classify_coverage(result, boundary=boundary)
        self.run.coverage_receipts.append({
            "set_id": result.get("set_id"),
            "exhaustive": bool(boundary.get("exhaustive")),
            "complete": bool(
                result.get("complete")
                and (result.get("reduction") or {}).get("complete", True)
            ),
            "coverage_status": result["coverage_status"],
            "observed": result.get("observed"),
            "count": result.get("count"),
            "reduction": result.get("reduction"),
            "coverage": result.get("coverage", ""),
            "fields": list(args.get("fields") or []),
            "content_complete": bool(result.get("content_complete")),
        })
        return result

    def profile_events(self, request):
        args = request.args
        return self.run.app.profile_events(
            source_id=args.get("source_id"),
            start=args.get("start"),
            end=args.get("end"),
            group_by=args.get("group_by", "weekday"),
            event_kind=args.get("event_kind"),
            owner_only=bool(args.get("owner_only", False)),
            limit=args.get("limit", 100),
        )

    def verify_event_pattern(self, request):
        args = request.args
        return self.run.app.verify_event_pattern(
            source_id=args.get("source_id"),
            start=args.get("start"),
            end=args.get("end"),
            group_by=args.get("group_by", "weekday"),
            group=args["group"],
            event_kind=args.get("event_kind"),
            owner_only=bool(args.get("owner_only", False)),
            min_support=args.get("min_support", 2),
            min_contrast=args.get("min_contrast", 1.5),
        )
