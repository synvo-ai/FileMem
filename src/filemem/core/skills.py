"""Owner-authored, bounded procedural skills loaded from a FileMem state."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from filemem.errors import FileMemError

_SKILL_ID = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*\Z")
_MAX_SKILLS = 8
_MAX_BYTES = 8192
MAX_TOTAL_LOADED_BYTES = 16384
_MAX_DESCRIPTION = 240


def parse_enabled(value: str) -> tuple[str, ...]:
    if not isinstance(value, str) or len(value) > 512:
        raise FileMemError("harness.skills must be a bounded comma-separated list.")
    names = tuple(item.strip() for item in value.split(",") if item.strip())
    if (len(names) > _MAX_SKILLS or len(set(names)) != len(names)
            or any(len(item) > 64 or not _SKILL_ID.fullmatch(item) for item in names)):
        raise FileMemError(
            "harness.skills must contain up to eight unique lowercase skill IDs."
        )
    return names


class SkillRegistry:
    """Read only explicitly enabled Markdown skills from ``<state>/skills``.

    Skill files are owner-authored prompt instructions, never corpus documents.
    They have no permission, tool, budget, or publication authority.
    """

    def __init__(self, state_root: Path, enabled: str):
        self.enabled = parse_enabled(enabled)
        self.root = Path(state_root) / "skills"
        self._skills: dict[str, dict[str, str]] = {}
        for skill_id in self.enabled:
            self._skills[skill_id] = self._read(skill_id)

    def _read(self, skill_id: str) -> dict[str, str]:
        try:
            if self.root.is_symlink():
                raise ValueError("skills directory must not be a symlink")
            path = self.root / f"{skill_id}.md"
            if path.is_symlink() or not path.is_file():
                raise ValueError("skill file is missing or not a regular file")
            raw = path.read_bytes()
            if len(raw) > _MAX_BYTES:
                raise ValueError("skill file exceeds 8192 bytes")
            text = raw.decode("utf-8")
            if "\x00" in text or not text.startswith("---\n"):
                raise ValueError("invalid skill header")
            header, separator, body = text[4:].partition("\n---\n")
            if not separator:
                raise ValueError("invalid skill header")
            fields = {}
            for line in header.splitlines():
                key, sep, value = line.partition(":")
                if not sep or key not in {"id", "description"} or key in fields:
                    raise ValueError("unsupported skill header")
                fields[key] = value.strip()
            description = fields.get("description", "")
            body = body.strip()
            if (fields.get("id") != skill_id or not description
                    or len(description) > _MAX_DESCRIPTION or not body):
                raise ValueError("skill metadata/content is invalid")
            return {"id": skill_id, "description": description, "content": body}
        except (OSError, UnicodeError, ValueError) as exc:
            raise FileMemError(
                f"Enabled skill {skill_id!r} could not be loaded: {exc}",
                "skill_unavailable", 1,
            ) from exc

    def catalog(self) -> tuple[dict[str, str], ...]:
        return tuple(
            {"id": skill["id"], "description": skill["description"]}
            for skill in self._skills.values()
        )

    def load(self, skill_id: str) -> dict[str, str]:
        if skill_id not in self._skills:
            raise FileMemError("Skill is not enabled for this run.", "invalid_tool", 2)
        return dict(self._skills[skill_id])

    def manifest(self) -> list[dict[str, str]]:
        return [
            {
                "id": f"filemem.skill.{skill_id}",
                "version": hashlib.sha256(
                    (skill["description"] + "\0" + skill["content"]).encode()
                ).hexdigest()[:16],
                "sha256": hashlib.sha256(
                    (skill["description"] + "\0" + skill["content"]).encode()
                ).hexdigest(),
            }
            for skill_id, skill in self._skills.items()
        ]
