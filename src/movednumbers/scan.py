"""Walk the changed files of a change and collect findings."""

from __future__ import annotations

import io
import tokenize
import warnings
from pathlib import PurePosixPath

from .compare import compare_python
from .datafiles import MAX_BYTES, compare_data, is_reference_data
from .findings import Report
from .gitrepo import GitError, Repo

_TEST_DIRS = {"tests", "test", "testing", "_tests"}
_COMPILED = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".f", ".f90", ".f95", ".pyx", ".pxd",
             ".pyf", ".rs", ".jl"}


def is_test_file(path: str) -> bool:
    pure = PurePosixPath(path)
    name = pure.name
    return (
        name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
        or bool({p.lower() for p in pure.parts[:-1]} & _TEST_DIRS)
    )


def decode(data: bytes) -> str:
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    return data.decode(encoding)


def scan(repo: Repo, revisions: list) -> Report:
    findings: list = []
    unreadable: list = []
    files_read = source_changed = 0
    for change in repo.changes(revisions):
        suffix = PurePosixPath(change.path).suffix.lower()
        python = suffix == ".py"
        data = not python and is_reference_data(change.old_path)
        tests = python and is_test_file(change.path)
        if (python and not tests) or suffix in _COMPILED:
            source_changed += 1
        if change.status == "A" or not (python or data):
            continue
        if change.old_blob == change.new_blob:
            continue  # renamed or mode change only
        try:
            if data:
                files_read += 1
                new = None if change.status == "D" else repo.read_new(change)
                findings += compare_data(change.path, repo.blob(change.old_blob), new)
                continue
            if change.status == "D":
                continue
            old_bytes, new_bytes = repo.blob(change.old_blob), repo.read_new(change)
            if max(len(old_bytes), len(new_bytes)) > MAX_BYTES:
                unreadable.append(change.path)
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                found = compare_python(change.path, decode(old_bytes), decode(new_bytes), tests)
            findings += found
            files_read += 1 if tests or found else 0
        except (SyntaxError, ValueError, UnicodeError, LookupError, RecursionError, MemoryError,
                OSError, GitError):
            unreadable.append(change.path)
    findings.sort(key=lambda f: (f.file, f.line, f.kind))
    return Report(findings, files_read, unreadable, source_changed)
