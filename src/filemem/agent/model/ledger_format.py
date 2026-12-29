"""A response schema for answers that must carry a claim ledger."""

from filemem.agent.service import RunService
from filemem.claims.ledger import canonical_evidence, evidence_extractor, ledger_response_format


class LedgerFormat(RunService):
    """A response schema for answers that must carry a claim ledger."""

    def take(self):
        """Return the schema if this turn needs it, else None.

        It applies to a requested correction of a malformed ledger, once, and to
        every final synthesis when the settings ask for it.
        """
        is_correction = self.run.ledger_schema_turn
        is_final_ledger = (
            self.run.finalizing and self.run.claim_gate.enabled
            and self.run.settings.get("harness.ledger_correction_format") == "json_schema"
        )
        self.run.ledger_schema_turn = False
        if not self.run.finalizing or not (is_correction or is_final_ledger):
            return None
        if is_correction:
            self.run.format_correction_pending = True
        self.run.trace.append({"event": "ledger_correction_schema", "model_step": self.run.calls})
        return self._schema()

    def _schema(self):
        """Limit each claim type to the labels whose evidence can support it."""
        verbatim, indicative, speech = [], [], []
        for item in self.run.evidence.values():
            label = self.run.labels[item.id]
            certifies = canonical_evidence(self.run, item).certifies
            if "SPEECH" in certifies:
                speech.append(label)
            if "TEXT-VERBATIM" in certifies:
                verbatim.append(label)
            elif self._is_indicative_text(item):
                indicative.append(label)
        return ledger_response_format(
            [self.run.labels.get(item.id) for item in self.run.evidence.values()],
            text_labels=verbatim, indicative_text_labels=indicative, speech_labels=speech,
            semantic_review=self.run.settings.get("harness.strict_verifier")
            in {"semantic_once", "semantic_adaptive"},
        )

    def _is_indicative_text(self, item):
        if (self.run.settings["harness.claim_admissibility"] != "strict"
                or not 1 <= item.start_line <= item.end_line):
            return False
        levels = self.run.app.certification_levels_for(
            item, evidence_extractor(self.run, item),
            producer_identity=self.run.observation_identities.get(item.id),
            query_agnostic=self.run.observation_query_hashes.get(item.id) is None)
        return levels.get("TEXT-VERBATIM") == "indicative"
