"""View state, layout and colour palette."""

import curses
import os
from dataclasses import dataclass, field


@dataclass
class ViewState:
    messages: list[tuple[str, str]] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    # Collapsible citations: index -> id(item) at the time it was expanded.
    evidence_expanded: dict = field(default_factory=dict)
    snapshot: dict = field(default_factory=dict)
    revision: int = 0
    status: str = "Connecting"
    last_seconds: float | None = None
    draft: str = ""

@dataclass(frozen=True)
class Layout:
    rows: int
    columns: int
    sidebar: int
    body_top: int = 4

    @property
    def body_height(self):
        return max(1, self.rows - 10)

    @property
    def chat_width(self):
        return self.columns - self.sidebar - (1 if self.sidebar else 0)

    @classmethod
    def measure(cls, rows, columns):
        return cls(rows, columns, min(46, columns // 3) if columns >= 100 else 0)

# Role: (256-colour foreground, background, 8-colour fallback). The mid-tones are
# the logo's periwinkle and emerald, readable on light and dark backgrounds.
THEME = {
    "accent": (104, -1, curses.COLOR_CYAN),
    "user": (104, -1, curses.COLOR_MAGENTA),
    "assistant": (36, -1, curses.COLOR_CYAN),
    "success": (36, -1, curses.COLOR_GREEN),
    "warning": (172, -1, curses.COLOR_YELLOW),
    "error": (167, -1, curses.COLOR_RED),
    "border": (103, -1, curses.COLOR_CYAN),
    "brand": (231, 61, None),
    "focus": (231, 61, None),
}


class Palette:
    """Initialize once on the UI thread; retain the terminal background."""

    def __init__(self):
        self.colors = {}
        if os.environ.get("NO_COLOR"):
            return
        try:
            if not curses.has_colors():
                return
            curses.start_color()
            curses.use_default_colors()
            rich = getattr(curses, "COLORS", 8) >= 256
            for number, (name, (color, background, basic)) in enumerate(THEME.items(), 1):
                if number >= curses.COLOR_PAIRS:
                    break
                if rich:
                    curses.init_pair(number, color, background)
                elif basic is not None:
                    curses.init_pair(number, basic, -1)
                else:
                    continue
                self.colors[name] = curses.color_pair(number)
        except curses.error:
            self.colors.clear()  # No forced background on unsupported terminals.

    def __call__(self, name, extra=0):
        if name in ("focus", "brand") and name not in self.colors:
            return self.colors.get("accent", 0) | curses.A_REVERSE | extra
        if name == "muted":
            return curses.A_DIM | extra
        emphasis = curses.A_BOLD if name not in ("normal", "border") else 0
        return self.colors.get(name, 0) | emphasis | extra
