from __future__ import annotations

import re
from html.parser import HTMLParser


class _MammothMarkdown(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.trailing_newlines = 0
        self.table_depth = 0
        self.list_stack: list[dict[str, int | str]] = []
        self.link_stack: list[str] = []
        self.pre_depth = 0

    def _write(self, value: str) -> None:
        if not value:
            return
        self.parts.append(value)
        if value.endswith("\n"):
            self.trailing_newlines = len(value) - len(value.rstrip("\n"))
        else:
            self.trailing_newlines = 0

    def _newlines(self, count: int) -> None:
        if self.trailing_newlines < count:
            self._write("\n" * (count - self.trailing_newlines))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        raw = self.get_starttag_text() or f"<{tag}>"
        if self.table_depth:
            self._write(raw)
            if tag == "table":
                self.table_depth += 1
            return
        if tag == "table":
            self._newlines(2)
            self._write(raw)
            self.table_depth = 1
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._newlines(2)
            self._write(f"{'#' * int(tag[1])} ")
        elif tag in {"p", "div", "section", "article"}:
            self._newlines(2)
        elif tag == "br":
            self._newlines(1)
        elif tag in {"strong", "b"}:
            self._write("**")
        elif tag in {"em", "i"}:
            self._write("*")
        elif tag in {"s", "strike"}:
            self._write("~~")
        elif tag == "u":
            self._write("<u>")
        elif tag == "pre":
            self._newlines(2)
            self._write("```\n")
            self.pre_depth += 1
        elif tag == "code" and not self.pre_depth:
            self._write("`")
        elif tag == "a":
            href = next((value or "" for name, value in attrs if name.lower() == "href"), "")
            self.link_stack.append(href)
            self._write("[")
        elif tag in {"ul", "ol"}:
            self._newlines(1)
            self.list_stack.append({"kind": tag, "counter": 0})
        elif tag == "li":
            self._newlines(1)
            depth = max(0, len(self.list_stack) - 1)
            marker = "-"
            if self.list_stack and self.list_stack[-1]["kind"] == "ol":
                self.list_stack[-1]["counter"] = int(self.list_stack[-1]["counter"]) + 1
                marker = f"{self.list_stack[-1]['counter']}."
            self._write(f"{'  ' * depth}{marker} ")
        elif tag == "blockquote":
            self._newlines(2)
            self._write("> ")
        elif tag == "img":
            self._write(raw)
        elif tag in {"sup", "sub"}:
            self._write(f"<{tag}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        raw = self.get_starttag_text() or f"<{tag} />"
        if self.table_depth or tag.lower() == "img":
            self._write(raw)
        elif tag.lower() == "br":
            self._newlines(1)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.table_depth:
            self._write(f"</{tag}>")
            if tag == "table":
                self.table_depth -= 1
                if self.table_depth == 0:
                    self._newlines(2)
            return
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "section", "article"}:
            self._newlines(2)
        elif tag in {"strong", "b"}:
            self._write("**")
        elif tag in {"em", "i"}:
            self._write("*")
        elif tag in {"s", "strike"}:
            self._write("~~")
        elif tag == "u":
            self._write("</u>")
        elif tag == "pre":
            self.pre_depth = max(0, self.pre_depth - 1)
            self._newlines(1)
            self._write("```")
            self._newlines(2)
        elif tag == "code" and not self.pre_depth:
            self._write("`")
        elif tag == "a":
            href = self.link_stack.pop() if self.link_stack else ""
            self._write(f"]({href})")
        elif tag == "li":
            self._newlines(1)
        elif tag in {"ul", "ol"}:
            if self.list_stack:
                self.list_stack.pop()
            self._newlines(2 if not self.list_stack else 1)
        elif tag == "blockquote":
            self._newlines(2)
        elif tag in {"sup", "sub"}:
            self._write(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if self.table_depth or self.pre_depth:
            self._write(data)
            return
        self._write(data.replace("\r\n", "\n").replace("\r", "\n"))

    def handle_entityref(self, name: str) -> None:
        self._write(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._write(f"&#{name};")


def mammoth_html_to_markdown(html: str) -> str:
    parser = _MammothMarkdown()
    parser.feed(html)
    parser.close()
    markdown = "".join(parser.parts).strip()
    return re.sub(
        r'<sup>\[\[(\d+)\]\]\(#footnote-\d+\)</sup>',
        r'<sup data-footnote-ref="\1">[\1]</sup>',
        markdown,
    )
