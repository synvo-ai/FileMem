"""Which tools a model request offers and whether it must call one."""

from filemem.agent.planning import task_control
from filemem.agent.service import RunService
from filemem.errors import FileMemError

_PAGE_TOOLS = {"analyze_set", "read", "read_result"}
_DISCOVERY_TOOLS = {"search", "search_catalog", "find", "ls"}


def _force(name):
    return {"type": "function", "function": {"name": name}}


def _name(tool):
    return (tool.get("function") or {}).get("name") if isinstance(tool, dict) else None


class TurnPlanner(RunService):
    """Which tools a model request offers and whether it must call one.

    Most turns offer every tool and leave the choice to the model. A pending
    step of the application (a plan, the next page of a set, the anchor file, or
    a first search) narrows one turn to the tools that can complete it.
    """

    def choose(self):
        """Return the tool choice and the offered tools for the next request."""
        self._request_initial_plan()
        if self.run.finalizing:
            self._close_pending_steps()
            return "none", self.run.model_tools
        if self.run.planning_followup_required:
            if self._has("update_plan"):
                return _force("update_plan"), self._only({"update_plan"})
            return "required", self.run.model_tools
        if self.run.coverage_followup_required:
            if not self._has("analyze_set"):
                raise FileMemError(
                    "The planned evidence set needs another analyze_set page, but that "
                    "tool is unavailable.",
                    "set_coverage_required",
                    1,
                )
            # Reading one member can show which labels the next page needs, so
            # analyze_set itself is not forced.
            return "required", self._only(_PAGE_TOOLS)
        if self.run.question_anchor_candidate is not None and not self.run.question_anchor_content_read:
            return _force("read"), self._only({"read"})
        if self._needs_first_search():
            if not self.run.initial_discovery_completed:
                # The first turn may look at file names before file contents.
                return "required", self._only(_DISCOVERY_TOOLS)
            # File names are not citable, so contents come next.
            return _force("search"), self.run.model_tools
        return "auto", self.run.model_tools

    def require_pending_call(self, calls, *, page_was_required):
        """Refuse a response that skips the step this turn was narrowed to."""
        names = {call.name for call in calls.calls} if calls is not None else set()
        if self.run.planning_followup_required:
            is_first_plan = self.run.planning_followup_reason == "initial_task_plan"
            if self._has("update_plan"):
                made = names == {"update_plan"} if is_first_plan else "update_plan" in names
            else:
                made = bool(names) and (not is_first_plan or names == {"update_plan"})
            if not made:
                # Access may have been revoked during the request; that takes
                # priority over reporting the missing call.
                self.run.check(rehash=True)
                raise FileMemError(
                    "The bounded planning correction did not produce its required "
                    "planning or investigation tool call. The draft was withheld.",
                    "task_plan_tool_required",
                    1,
                )
        elif page_was_required and not names & _PAGE_TOOLS:
            raise FileMemError(
                "The pending complete-set continuation did not call an allowed "
                "set-page or current-member read tool. "
                "The draft was withheld.",
                "set_coverage_required",
                1,
            )

    def _has(self, name):
        return any(_name(tool) == name for tool in self.run.model_tools)

    def _only(self, names):
        return [tool for tool in self.run.model_tools if _name(tool) in names]

    def _request_initial_plan(self):
        if not task_control.initial_plan_needed(self.run):
            return
        if not self.run.planning_followup_required:
            self.run.trace.append({"event": "initial_task_plan_required", "model_step": self.run.calls})
        self.run.planning_followup_required = True
        self.run.planning_followup_reason = "initial_task_plan"
        self.run.task_state["plan_requested"] = True

    def _close_pending_steps(self):
        """Give up steps that no longer fit, so that findings can still be published.

        An unread page leaves the coverage incomplete; the final prompt asks for
        that caveat, and answer validation still rejects exhaustive claims.
        """
        if self.run.planning_followup_required:
            self.run.finish_planning_incomplete()
        if self.run.coverage_followup_required:
            self.run.coverage_budget_exhausted = True
            self.run.coverage_followup_required = False

    def _needs_first_search(self):
        return (
            not self.run.initial_search_completed
            and not self.run.evidence
            and not self.run.observations
            and self._has("search")
            and task_control.initial_source_search_required(
                self.run.question,
                any(bool(source.get("active")) for source in self.run.app.sources()),
            )
        )
