"""Owner CLI and full-screen terminal entry point."""

from filemem.interfaces.cli.common import app
from filemem.interfaces.cli.lifecycle import main
import filemem.interfaces.cli.library  # noqa: F401  (registers commands)
import filemem.interfaces.cli.answers  # noqa: F401  (registers commands)
import filemem.interfaces.cli.jobs  # noqa: F401  (registers commands)
import filemem.interfaces.cli.setup  # noqa: F401  (registers commands)
import filemem.interfaces.cli.settings  # noqa: F401  (registers commands)

__all__ = ["app", "main"]
