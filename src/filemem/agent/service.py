"""Base class for the parts that make up one agent run."""


class RunService:
    """One responsibility of an agent run.

    State shared by several parts (settings, evidence, labels, budgets used)
    lives on the run. A service reads it through ``self.run`` and calls other
    parts by name, for example ``self.run.ledger.record(...)``.
    """

    def __init__(self, run):
        self.run = run

    @property
    def metrics(self):
        """Counters used by the ``measured`` decorator."""
        return self.run.metrics
