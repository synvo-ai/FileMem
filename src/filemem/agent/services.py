"""The parts of a run, created on first use and reached by name."""

from functools import cached_property

from filemem.agent.answers.checks.amounts import AmountCheck
from filemem.agent.answers.claim_review import ClaimReview
from filemem.agent.answers.checks.dates import DateChecks
from filemem.agent.answers.checks.evidence import AnswerEvidenceChecks
from filemem.agent.answers.final_result import FinalResult
from filemem.agent.answers.checks.profiles import ProfileChecks
from filemem.agent.answers.wording.profile_coverage import ProfileCoverage
from filemem.agent.answers.publication import AnswerPublication
from filemem.agent.answers.checks.reading import ReadingChecks
from filemem.agent.answers.checks.sets import SetChecks
from filemem.agent.evidence.ledger import EvidenceLedger
from filemem.agent.evidence.result_progress import ResultProgress
from filemem.agent.evidence.results import ToolResults
from filemem.agent.model.claim_prompts import ClaimPrompts
from filemem.agent.model.compacted_result import CompactedResult
from filemem.agent.model.context import ContextCompactor
from filemem.agent.model.ledger_format import LedgerFormat
from filemem.agent.model.turn_plan import TurnPlanner
from filemem.agent.model.turns import ModelTurns
from filemem.agent.observations.archive import ObservationArchive
from filemem.agent.observations.identity import ObservationIdentity
from filemem.agent.observations.receipts import ObservationReceipts
from filemem.agent.observations.store import ObservationStore
from filemem.agent.observations.stored_pages import StoredPageObservations
from filemem.agent.perception.action_costs import ActionCosts
from filemem.agent.perception.audio import AudioTranscription
from filemem.agent.perception.capabilities import MediaCapabilities
from filemem.agent.perception.documents.budget import DocumentBudget
from filemem.agent.perception.documents.joint_pages import JointPageInspection
from filemem.agent.perception.documents.office import OfficeParsing
from filemem.agent.perception.documents.office_views import OfficeViews
from filemem.agent.perception.documents.page_counts import PageCounts
from filemem.agent.perception.documents.page_layout import PageLayout
from filemem.agent.perception.documents.page_views import PageViews
from filemem.agent.perception.documents.parsing import DocumentParsing
from filemem.agent.perception.documents.pdf_layout import PdfLayout
from filemem.agent.perception.documents.pdf_pages import PdfPageInspection
from filemem.agent.perception.documents.pdf_native import PdfNative
from filemem.agent.perception.documents.pdf_views import PdfViews
from filemem.agent.perception.escalation import Escalation
from filemem.agent.perception.images import ImageInspection
from filemem.agent.perception.media_time import MediaTimeBudget
from filemem.agent.perception.video.budget import VideoBudget
from filemem.agent.perception.video.comparison import VideoComparison
from filemem.agent.perception.video.decoding import VideoDecoding
from filemem.agent.perception.video.passes import VideoPasses
from filemem.agent.perception.video.screening import VideoScreening
from filemem.agent.perception.video.soundtrack import Soundtrack
from filemem.agent.planning.answer_grounding import AnswerGrounding
from filemem.agent.planning.obligation_support import ObligationSupport
from filemem.agent.planning.plan import TaskPlan
from filemem.agent.retrieval.question_anchors import QuestionAnchors
from filemem.agent.session.access import AccessGuard
from filemem.agent.session.budget import RunBudget
from filemem.agent.session.checkpoints import LoopCheckpoints
from filemem.agent.session.lifecycle import RunLifecycle
from filemem.agent.session.salvage import AnswerSalvage
from filemem.agent.session.tracing import RunTracing
from filemem.agent.sets.analysis import SetAnalysis
from filemem.agent.sets.media_recovery import MediaRecovery
from filemem.agent.sets.pages import SetPages
from filemem.agent.sets.projection import SetProjection
from filemem.agent.sets.scope import SetScope
from filemem.agent.sets.topic_advice import TopicAdvice
from filemem.agent.tools.execution import ToolExecution
from filemem.agent.tools.handlers.collections import CollectionHandlers
from filemem.agent.tools.handlers.documents import DocumentHandlers
from filemem.agent.tools.handlers.images import ImageHandlers
from filemem.agent.tools.handlers.memory import MemoryHandlers
from filemem.agent.tools.handlers.pdf import PdfHandlers
from filemem.agent.tools.handlers.planning import PlanningHandlers
from filemem.agent.tools.handlers.recordings import RecordingHandlers
from filemem.agent.tools.handlers.search import SearchHandlers
from filemem.agent.tools.normalization import RequestNormalizer
from filemem.agent.tools.read_followup import ReadFollowup


class RunServices:
    """The parts of a run, created on first use and reached by name.

    Every part gets the run itself, so a part calls another one as
    ``self.run.<name>``. Each has one responsibility; see its class.
    """

    @cached_property
    def access(self):
        return AccessGuard(self)

    @cached_property
    def budget(self):
        return RunBudget(self)

    @cached_property
    def checkpoints(self):
        return LoopCheckpoints(self)

    @cached_property
    def tracing(self):
        return RunTracing(self)

    @cached_property
    def lifecycle(self):
        return RunLifecycle(self)

    @cached_property
    def final_result(self):
        return FinalResult(self)

    @cached_property
    def salvage(self):
        return AnswerSalvage(self)

    @cached_property
    def model(self):
        return ModelTurns(self)

    @cached_property
    def turn_planner(self):
        return TurnPlanner(self)

    @cached_property
    def ledger_format(self):
        return LedgerFormat(self)

    @cached_property
    def compacted_result(self):
        return CompactedResult(self)

    @cached_property
    def context(self):
        return ContextCompactor(self)

    @cached_property
    def claim_prompts(self):
        return ClaimPrompts(self)

    @cached_property
    def plan(self):
        return TaskPlan(self)

    @cached_property
    def obligation_support(self):
        return ObligationSupport(self)

    @cached_property
    def answer_grounding(self):
        return AnswerGrounding(self)

    @cached_property
    def ledger(self):
        return EvidenceLedger(self)

    @cached_property
    def tool_results(self):
        return ToolResults(self)

    @cached_property
    def result_progress(self):
        return ResultProgress(self)

    @cached_property
    def observation_identity(self):
        return ObservationIdentity(self)

    @cached_property
    def observation_store(self):
        return ObservationStore(self)

    @cached_property
    def observation_receipts(self):
        return ObservationReceipts(self)

    @cached_property
    def observation_archive(self):
        return ObservationArchive(self)

    @cached_property
    def stored_pages(self):
        return StoredPageObservations(self)

    @cached_property
    def capabilities(self):
        return MediaCapabilities(self)

    @cached_property
    def media_time(self):
        return MediaTimeBudget(self)

    @cached_property
    def video(self):
        return VideoPasses(self)

    @cached_property
    def video_screen(self):
        return VideoScreening(self)

    @cached_property
    def video_comparison(self):
        return VideoComparison(self)

    @cached_property
    def video_decoding(self):
        return VideoDecoding(self)

    @cached_property
    def soundtrack(self):
        return Soundtrack(self)

    @cached_property
    def video_budget(self):
        return VideoBudget(self)

    @cached_property
    def audio(self):
        return AudioTranscription(self)

    @cached_property
    def images(self):
        return ImageInspection(self)

    @cached_property
    def joint_pages(self):
        return JointPageInspection(self)

    @cached_property
    def page_counts(self):
        return PageCounts(self)

    @cached_property
    def pdf_pages(self):
        return PdfPageInspection(self)

    @cached_property
    def document_parsing(self):
        return DocumentParsing(self)

    @cached_property
    def office_parsing(self):
        return OfficeParsing(self)

    @cached_property
    def office_views(self):
        return OfficeViews(self)

    @cached_property
    def page_layout(self):
        return PageLayout(self)

    @cached_property
    def page_views(self):
        return PageViews(self)

    @cached_property
    def pdf_layout(self):
        return PdfLayout(self)

    @cached_property
    def pdf_native(self):
        return PdfNative(self)

    @cached_property
    def pdf_views(self):
        return PdfViews(self)

    @cached_property
    def document_budget(self):
        return DocumentBudget(self)

    @cached_property
    def action_costs(self):
        return ActionCosts(self)

    @cached_property
    def escalation(self):
        return Escalation(self)

    @cached_property
    def set_analysis(self):
        return SetAnalysis(self)

    @cached_property
    def set_scope(self):
        return SetScope(self)

    @cached_property
    def topic_advice(self):
        return TopicAdvice(self)

    @cached_property
    def set_projection(self):
        return SetProjection(self)

    @cached_property
    def set_pages(self):
        return SetPages(self)

    @cached_property
    def media_recovery(self):
        return MediaRecovery(self)

    @cached_property
    def tools(self):
        return ToolExecution(self)

    @cached_property
    def requests(self):
        return RequestNormalizer(self)

    @cached_property
    def read_followup(self):
        return ReadFollowup(self)

    @cached_property
    def search_tools(self):
        return SearchHandlers(self)

    @cached_property
    def document_tools(self):
        return DocumentHandlers(self)

    @cached_property
    def pdf_tools(self):
        return PdfHandlers(self)

    @cached_property
    def image_tools(self):
        return ImageHandlers(self)

    @cached_property
    def recording_tools(self):
        return RecordingHandlers(self)

    @cached_property
    def collection_tools(self):
        return CollectionHandlers(self)

    @cached_property
    def memory_tools(self):
        return MemoryHandlers(self)

    @cached_property
    def planning_tools(self):
        return PlanningHandlers(self)

    @cached_property
    def answer(self):
        return AnswerPublication(self)

    @cached_property
    def reading_checks(self):
        return ReadingChecks(self)

    @cached_property
    def claim_review(self):
        return ClaimReview(self)

    @cached_property
    def set_checks(self):
        return SetChecks(self)

    @cached_property
    def profile_checks(self):
        return ProfileChecks(self)

    @cached_property
    def amount_check(self):
        return AmountCheck(self)

    @cached_property
    def date_checks(self):
        return DateChecks(self)

    @cached_property
    def answer_evidence(self):
        return AnswerEvidenceChecks(self)

    @cached_property
    def profile(self):
        return ProfileCoverage(self)

    @cached_property
    def question_anchors(self):
        return QuestionAnchors(self)

    # Interface used by strategies and other application modules.
