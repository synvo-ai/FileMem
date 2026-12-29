"""Everything that one run remembers while it answers a question."""

import re
import threading
import uuid

from filemem.agent.planning import task_control
from filemem.ingestion.media.runtime import RunMediaCache
from filemem.prompts import content as prompt_content, manifest as prompt_manifest
from filemem.runs.metrics import RunMetrics

_COUNTING_QUESTION = re.compile(
    r"\b(how many|how much|count|number of|bao nhiêu|đếm|quarterly|"
    r"quarter[- ]by[- ]quarter|year[- ]over[- ]year|trended|trend|margin)\b", re.I)
_ANNOTATION_QUESTION = re.compile(
    r"\b(?:marked in red|red[- ]marked|highlighted|circled|annotated|annotation)\b", re.I)


class RunState:
    """Everything that one run remembers while it answers a question.

    The parts of a run share this state. Each group below belongs to the
    package of the same topic, which is the only one that should change it.
    """

    def __init__(self, question, session, clock, trace_content):
        self.metrics = RunMetrics()
        self.id = uuid.uuid4().hex
        self.question, self.session, self.clock = question, session, clock
        self.cancelled = threading.Event()
        self.aggregate_question = bool(_COUNTING_QUESTION.search(question))
        self.annotation_question = bool(_ANNOTATION_QUESTION.search(question))
        self._start_session_state()
        self._start_model_state()
        self._start_tool_state()
        self._start_evidence_state()
        self._start_perception_state()
        self._start_planning_state()
        self._start_answer_state()
        self._start_profile_state()
        self._start_trace_state(trace_content)

    def _start_session_state(self):
        self.started = self.clock()
        self.prior_seconds = 0
        self.parent_run = None
        self._next_control_revision_check_at = self.clock()
        # File hashes prepared before taking the application lock. They belong
        # to one thread and one check; see AccessGuard.prehashed_check.
        self._prehash = None
        self.checkpoint_supported = False
        self.checkpoint_failed = False
        self.checkpoint_repair_permit = False
        self.loop_checkpoint = None
        self.tool_checkpoint = None
        self.tool_journal_id = None
        self.resume_loop_state = {}
        # Set while the last draft is published after the deadline.
        self.salvage_publication = False

    def _start_model_state(self):
        self.calls = 0
        self.model_retries = 0
        self.context_budget = None
        self.compacted_observations = 0
        # Set for a turn that must answer: by the budget, or once by a repair.
        self.finalizing = False
        self.final_answer_only = False
        self.repair_permit = False
        # A malformed claim ledger gets one turn with a response schema.
        self.ledger_schema_turn = False
        self.format_correction_pending = False
        self.format_correction_turn = False
        self.prompt_manifest = prompt_manifest()
        self.citation_repair_prompt = prompt_content("citation_repair")
        self.content_lookup_prompt = prompt_content("content_lookup")
        self.fidelity_escalation_prompt = prompt_content("fidelity_escalation")
        self.no_progress_prompt = prompt_content("no_progress")
        self.finalize_prompt = prompt_content("finalize")
        self.obligations_prompt = prompt_content("obligations")

    def _start_tool_state(self):
        self.tool_calls = 0
        self.seen_call_ids = set()
        self._last_tool_fingerprint = None
        self._same_tool_streak = 0
        self._tool_progress_by_fingerprint = {}
        self.exhausted_result_cursors = set()
        self.initial_search_completed = False
        self.initial_discovery_completed = False
        self.aggregate_search_calls = 0
        self.aggregate_memory_calls = 0
        self.aggregate_search_exhausted = False
        self.facade_text_search_count = 0
        self.facade_searched_tokens = set()
        self.recovery_known_tokens = set()
        self.media_recovery_surfaced = False
        self.media_recovery_replayed = False

    def _start_evidence_state(self):
        self.evidence = {}
        self.labels = {}
        self.memory_observations = {}
        self.filesystem_evidence = set()
        self.evidence_context_overflow = 0
        # What reads delivered. Search previews do not count as a read, because
        # opening a hit can show much more of the same unit.
        self._read_delivered_evidence_ids = set()
        self._read_no_new_evidence_streak = 0
        # The result that first delivered each complete passage.
        self._delivered_evidence_text_refs = {}
        # Model observations, checked by file content instead of index chunks.
        self.observations = {}
        self.observation_evidence = set()
        self.observation_stamps = {}
        self.observation_extractors = {}
        self.observation_identities = {}
        self.observation_query_hashes = {}
        # Notices about metadata placeholders that an observation replaced.
        self._superseded_evidence_events = []
        self._representation_updates = []
        self._representation_updates_overflow = False
        # Receipts of analyze_set pages, and repeated identical sets.
        self.coverage_receipts = []
        self.coverage_followup_required = False
        self.coverage_budget_exhausted = False
        self._set_cache = {}
        # Complete scans of one file without a match; they say nothing about
        # other files.
        self.scoped_grep_receipts = []

    def _start_perception_state(self):
        self.media_decode_cache = RunMediaCache()
        self.media_budget_used_seconds = 0.0
        self._media_active_deadline = None
        self._media_active_reserve_seconds = 0.0
        self.image_inspection_calls = 0
        self.visual_pages_seen = {}
        self.page_count_ledgers = {}
        # Pages that one parse_document call should read, by (source id, path).
        self.document_page_focus = {}
        # Limits are per video, so that one cannot use up the shared budget.
        self.video_inspection_calls = 0
        self.video_inspection_frames = 0
        self.video_inspection_passes = {}
        self.video_query_pass_counts = {}
        self.video_sparse_inspected = set()
        self.video_screened_candidates = set()
        self.video_screen_results = {}
        self.video_screen_versions = {}

    def _start_planning_state(self):
        self.task_state = task_control.initial_state(self.question)
        self.obligations = []
        self.obligation_seq = 0
        self.plan_calls = 0
        self.plan_required_count = 0
        self.plan_missing_requirements = 0
        self.planning_followup_required = False
        self.planning_followup_reason = None
        self.verify_calls = 0
        self.verify_results = {}
        self.question_anchor_candidate = None
        self.question_anchor_content_read = False

    def _start_answer_state(self):
        self.last_answer_draft = None
        self.last_prose_draft = None
        self.claim_feedback_refs = []
        self.claim_continuations = 0
        self.claim_gap_states = set()
        # Each check below sends a draft back at most once.
        self.claim_repair_used = False
        self.content_lookup_completed = False
        self.escalation_attempted = False
        self.presentation_promotion_attempted = False
        self.fidelity_check_completed = False
        self.admissibility_check_completed = False
        self.plan_check_completed = False
        self.annotation_visual_reminded = False
        self.set_synthesis_repair_used = False
        # In advisory mode a check advises once; later failures are recorded.
        self.advisory_gate_nudges = set()
        self.advisory_gate_waivers = []

    def _start_profile_state(self):
        """Questions about habits and recurring patterns."""
        self.profile_candidate_receipts = []
        self.profile_question_anchor_refs = set()
        self.profile_question_anchor_read_refs = set()
        self.profile_search_refs = set()
        self.profile_navigation_candidates = {}
        self.profile_navigation_search_refs = {}
        self.profile_navigation_read_refs = set()
        self.profile_navigation_attempted_terms = set()
        self.profile_navigation_continuations = 0
        self.profile_navigation_unmet = []
        self.profile_scope_advised = False
        self.profile_scope_notice = None

    def _start_trace_state(self, trace_content):
        """Diagnostics; the trace itself never holds file content."""
        self.trace = []
        self.protocol_events = []
        self.protocol_events_dropped = 0
        self.protocol_stage_states = {}
        self.trace_content = bool(trace_content)
        self.trace_content_bytes = 0
        self.trace_content_truncated = False
