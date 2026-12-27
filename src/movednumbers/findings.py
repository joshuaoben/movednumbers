"""The record a check produces, and how it is printed."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

WHY = {
    "tolerance": "A looser tolerance lets a result further from the reference pass.",
    "tolerance-constant": "Every comparison that uses this value now accepts a different error.",
    "bound": "The assertion now accepts values it used to reject.",
    "expected-value": "The answer the test expects changed, so a pass no longer means the old result.",
    "reference-data": "Results are compared with this file, so changing it changes what counts as correct.",
    "skip": "A check that used to run may no longer run or may no longer be able to fail.",
}


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    kind: str
    direction: str  # looser, changed, unknown or disabled
    old: str
    new: str
    scope: str = ""
    note: str = ""

    @property
    def why(self) -> str:
        return WHY[self.kind]

    def as_dict(self) -> dict:
        return {**asdict(self), "why": self.why}


@dataclass
class Report:
    findings: list
    files_read: int = 0
    unreadable: list = None
    source_files_changed: int = 0

    def to_json(self) -> str:
        return json.dumps(
            {
                "findings": [f.as_dict() for f in self.findings],
                "files_read": self.files_read,
                "unreadable": self.unreadable or [],
                "source_files_changed": self.source_files_changed,
            },
            indent=2,
        )

    def to_text(self) -> str:
        out = []
        for f in self.findings:
            where = f"{f.file}:{f.line}" if f.line else f.file
            title = f"{where}  [{f.kind}, {f.direction}]"
            if f.scope:
                title += f"  in {f.scope}"
            out.append(printable(title))
            out.append(printable(f"    old: {f.old}"))
            out.append(printable(f"    new: {f.new}"))
            out.append(f"    why: {f.why}")
            if f.note:
                out.append(printable(f"    note: {f.note}"))
        for path in self.unreadable or []:
            out.append(printable(f"not checked (could not be read or parsed): {path}"))
        count = len(self.findings)
        summary = f"{count} finding{'' if count == 1 else 's'} in {self.files_read} changed test or data file(s)."
        if count and self.source_files_changed:
            summary += (
                f" The same change also edits {self.source_files_changed} other Python or"
                " compiled source file(s)."
            )
        out.append(summary)
        return "\n".join(out)


def printable(text: str) -> str:
    """Escape control characters, so file content cannot rewrite the terminal."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in text)
