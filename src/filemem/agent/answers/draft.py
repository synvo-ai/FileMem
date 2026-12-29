"""One drafted answer with the facts that several publication checks need."""

from functools import cached_property

from filemem.agent.answers.wording.coverage import (
    coverage_claim_text,
    has_coverage_disclosure,
    has_exhaustive_coverage_claim,
    is_bounded_abstention,
)
from filemem.claims.citations import citation_labels


class DraftAnswer:
    """The text of a draft and what it says about its own coverage.

    Properties are computed on first use: parsing malformed citations raises,
    and that error must come from the check that needs the citations.
    """

    def __init__(self, text, run):
        self.text = text
        self._run = run

    @cached_property
    def citations(self):
        return citation_labels(self.text)

    @cached_property
    def abstains(self):
        return is_bounded_abstention(self.text)

    @cached_property
    def discloses_gaps(self):
        return has_coverage_disclosure(self.text)

    @cached_property
    def claims_everything(self):
        """Whether it claims exhaustive coverage beyond completed single-file searches."""
        return has_exhaustive_coverage_claim(
            coverage_claim_text(self.text, self._run.scoped_grep_receipts))

    @property
    def overstates_coverage(self):
        """Whether readers could mistake partial findings for complete ones."""
        return not self.discloses_gaps or self.claims_everything

    @cached_property
    def is_profile_partial(self):
        """A recurring-pattern answer that openly limits itself to inspected files."""
        return (
            not self._run.claim_gate.enabled
            and self._run.profile.is_required()
            and self._run.profile.is_scoped_partial(self.text)
        )
