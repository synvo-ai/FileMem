"""Full-screen Linux/WSL terminal adapter with background I/O and bounded views.

The controller is independently testable. Curses owns rendering/input only;
all data operations use the same authenticated daemon application services.
"""

from filemem.interfaces.tui.terminal import run_tui

__all__ = ["run_tui"]
