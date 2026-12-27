"""Read the two sides of a change from a git repository without running anything in it."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

_SAFE = ["-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "core.quotePath=false"]


class GitError(Exception):
    pass


@dataclass(frozen=True)
class Change:
    status: str  # one of A, D, M, R
    old_path: str
    path: str
    old_blob: str
    new_blob: str  # all zeros when the new side is the working tree


class Repo:
    def __init__(self, path: str):
        self.root = self._run(["rev-parse", "--show-toplevel"], cwd=path).decode().strip()

    def _run(self, args, cwd=None, stdin=None) -> bytes:
        result = subprocess.run(
            ["git", *_SAFE, *args], cwd=cwd or self.root, input=stdin,
            capture_output=True, check=False,
        )
        if result.returncode != 0:
            raise GitError(result.stderr.decode(errors="replace").strip() or "git failed")
        return result.stdout

    def commit(self, rev: str) -> str:
        if rev.startswith("-"):
            raise GitError(f"not a revision: {rev}")
        return self._run(["rev-parse", "--verify", f"{rev}^{{commit}}"]).decode().strip()

    def resolve(self, spec: str | None, staged: bool) -> list:
        """Turn a command line range into the arguments of ``git diff``."""
        if staged:
            if spec and ".." in spec:
                raise GitError("--staged takes a single base revision, not a range")
            return ["--cached", self.commit(spec or "HEAD")]
        if not spec:
            return [self.commit("HEAD")]
        if "..." in spec:
            base, head = spec.split("...", 1)
            head = self.commit(head or "HEAD")
            merge_base = self._run(["merge-base", self.commit(base or "HEAD"), head])
            return [merge_base.decode().strip(), head]
        if ".." in spec:
            base, head = spec.split("..", 1)
            return [self.commit(base or "HEAD"), self.commit(head or "HEAD")]
        return [self.commit(spec)]

    def changes(self, revisions: list) -> list:
        raw = self._run(
            ["diff", "--raw", "-z", "--no-abbrev", "-M", "--no-ext-diff", "--no-textconv",
             *revisions, "--"]
        )
        fields = raw.split(b"\x00")
        changes, index = [], 0
        while index < len(fields) - 1:
            meta = fields[index].decode().lstrip(":").split()
            old_mode, new_mode, old_blob, new_blob, status = meta
            letter = status[0]
            paths = 2 if letter in "RC" else 1
            names = [os.fsdecode(f) for f in fields[index + 1 : index + 1 + paths]]
            index += 1 + paths
            if any(mode in ("120000", "160000") for mode in (old_mode, new_mode)):
                continue
            if letter == "C":
                letter = "A"
            elif letter == "T":
                letter = "M"
            changes.append(Change(letter, names[0], names[-1], old_blob, new_blob))
        return changes

    def blob(self, sha: str) -> bytes:
        return self._run(["cat-file", "blob", sha])

    def read_new(self, change: Change) -> bytes:
        if change.new_blob.strip("0"):
            return self.blob(change.new_blob)
        full = os.path.join(self.root, change.path)
        if os.path.islink(full):
            raise GitError(f"{change.path} is a symbolic link")
        with open(full, "rb") as handle:
            return handle.read()
