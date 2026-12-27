"""Read the two sides of a change from a git repository without running anything in it."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

_SAFE = ["-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "core.quotePath=false"]
# No transport is allowed, so a missing object is an error and never a download.
_ENV = {"GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0"}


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
        self._filters: list = []
        top = self._run(["rev-parse", "--show-toplevel"], cwd=path)
        self.root = os.fsdecode(top.rstrip(b"\r\n") if os.name == "nt" else top.removesuffix(b"\n"))
        self._filters = self._filters_off()

    def _filters_off(self) -> list:
        """Options that switch off every filter command the configuration defines."""
        try:
            raw = self._run(["config", "-z", "--name-only", "--get-regexp", r"^filter\."])
        except GitError:
            return []  # none defined
        options = []
        for key in dict.fromkeys(os.fsdecode(k) for k in raw.split(b"\x00") if k):
            name = key.rpartition(".")[0]
            if "=" in name:
                raise GitError(f"the filter {name!r} cannot be switched off, so nothing was read")
            for setting in ("clean=", "smudge=", "process=", "required=false"):
                options += ["-c", f"{name}.{setting}"]
        return options

    def _run(self, args, cwd=None, stdin=None) -> bytes:
        result = subprocess.run(
            ["git", *_SAFE, *self._filters, *args], cwd=cwd or self.root, input=stdin,
            capture_output=True, check=False, env={**os.environ, **_ENV},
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
             "--ignore-submodules=dirty", *revisions, "--"]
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

    def named_in_python(self, names: set, revisions: list) -> set:
        """Which of these file names, without their endings, the new side's Python files mention."""
        stems = {n: n.split(".")[0] for n in names}
        args = ["grep", "-h", "-o", "-I", "-F"]
        for stem in sorted(set(stems.values())):
            args += ["-e", stem]
        args += ["--cached"] if revisions[0] == "--cached" else revisions[1:2]
        try:
            raw = self._run([*args, "--", "*.py"])
        except GitError as error:
            if str(error) != "git failed":
                raise
            return set()  # git grep exits with 1, and says nothing, when it finds nothing
        seen = set(os.fsdecode(raw).splitlines())
        return {n for n, stem in stems.items() if any(stem in s or s in stem for s in seen)}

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
