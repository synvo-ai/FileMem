from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class EvidenceUnit:
    """One versioned native extraction unit behind the legacy line view."""

    id: str
    source_id: str
    document_id: str
    version: str
    path: str
    locator_kind: str
    locator: str
    text: str
    fields: dict
    extractor: str
    extractor_version: str
    warnings: tuple[str, ...] = ()

    def as_evidence(self, start_line: int, end_line: int, score: float = 0.0):
        """Adapt a native unit to the existing line-addressed contract."""
        return Evidence(
            id=self.id,
            source_id=self.source_id,
            document_id=self.document_id,
            version=self.version,
            path=self.path,
            start_line=start_line,
            end_line=end_line,
            text=self.text,
            score=score,
            locator=self.locator,
        )


@dataclass(frozen=True)
class Evidence:
    id: str
    source_id: str
    document_id: str
    version: str
    path: str
    start_line: int
    end_line: int
    text: str
    score: float = 0.0
    # Native locator (page/slide/sheet/message/time) when known; line bounds
    # remain the compatibility view.
    locator: str | None = None
    # Claim types this representation certifies for the located content
    # (deterministic lookup).
    certifies: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryDelta:
    text: str
    kind: str


@dataclass(frozen=True)
class MemoryProposal:
    """Validated corpus-derived proposal; persistence requires a separate commit."""

    id: str
    text: str
    kind: str
    generation: int
    support_unit_ids: tuple[str, ...]
    counterevidence_unit_ids: tuple[str, ...]
    lineage: tuple[dict, ...]
    derivation: str


@dataclass(frozen=True)
class ContextBundle:
    messages: list[dict[str, str]]
    evidence: tuple[Evidence, ...]
    memory_ids: tuple[str, ...]
    # Stable identity for the model-facing projection. Raw evidence remains
    # owned by the AgentRun registry; these fields describe only what entered
    # this bounded context window.
    bundle_id: str = ""
    omitted_evidence: int = 0
    coverage: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalTrace:
    hits: tuple[Evidence, ...]
    # All candidates exposed to the policy, not just the selected/cited ones.
    lineage: tuple[Evidence, ...]
    calls: int
    candidates: int


class NativeUnitServices(Protocol):
    def native_units(self, source_id: str, path: str = ".", limit: int = 4000) -> list[EvidenceUnit]: ...


class SearchServices(NativeUnitServices, Protocol):
    def lexical(self, query: str, limit: int) -> list[Evidence]: ...


class RetrievalPolicy(Protocol):
    def retrieve(
        self, query: str, limit: int, services: SearchServices
    ) -> list[Evidence]: ...


class MemoryPolicy(Protocol):
    def propose(self, text: str, kind: str) -> MemoryDelta: ...


class ContextPolicy(Protocol):
    def assemble(
        self,
        question: str,
        evidence: list[Evidence],
        memories: list[dict],
        history: list[dict],
    ) -> ContextBundle: ...
