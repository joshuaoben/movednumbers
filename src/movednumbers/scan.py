"""Walk the changed files of a change and collect findings."""

from __future__ import annotations

import io
import re
import tokenize
import warnings
from dataclasses import replace
from pathlib import PurePosixPath

from .compare import changed_functions, compare_python
from .datafiles import compare_data, is_reference_data
from .findings import Report
from .gitrepo import Repo

MAX_PYTHON_BYTES = 4_000_000
_TEST_DIRS = {"test", "testing", "testsuite"}
_ANSWERS = re.compile(r"ref|expect|baseline|golden|result|answer|truth|output|benchmark", re.I)
_COMPILED = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".f", ".f90", ".f95", ".pyx", ".pxd",
             ".pyf", ".rs", ".jl"}


def is_test_file(path: str) -> bool:
    pure = PurePosixPath(path)
    name = pure.name
    folders = [p.lower() for p in pure.parts[:-1]]
    return (
        name.startswith("test_") or name.endswith("_test.py")
        or name in ("conftest.py", "testing.py", "tests.py")
        or any(p in _TEST_DIRS or p.endswith("tests") for p in folders)
    )


def decode(data: bytes) -> str:
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    return data.decode(encoding)


def _removed_with_test(finding, tests_changed: list):
    """Explain a removed data file when the test that named it stopped naming it too."""
    if finding.new != "file removed":
        return finding
    pure = PurePosixPath(finding.file)
    names = [n for n in (pure.name, pure.stem) if len(n) > 3]
    used = [new for old, new in tests_changed if any(n in old for n in names)]
    if used and not any(n in new for new in used for n in names):
        return replace(finding, explained="the test that read it was removed or no longer uses it")
    return finding


def _unread_by_tests(findings: list, repo: Repo, revisions: list) -> list:
    """Explain a removed data file that nothing in the new version names any more.

    One whose path says it holds answers stays clear: a loop over the folder may have read it.
    """
    gone = {PurePosixPath(f.file).name for f in findings
            if f.new == "file removed" and not f.explained and not _ANSWERS.search(f.file)}
    named = repo.named_in_python(gone, revisions) if gone else set()
    return [
        replace(f, explained="no Python file names it any more")
        if f.new == "file removed" and PurePosixPath(f.file).name in gone - named else f
        for f in findings
    ]


def _support_for(path: str, support: dict) -> dict:
    """Changed functions of the support files a test can reach, by the file's name."""
    folders = PurePosixPath(path).parents
    reach: dict = {}
    for other, names in support.items():
        pure = PurePosixPath(other)
        if other != path and (pure.stem != "conftest" or pure.parent in folders):
            reach.setdefault(pure.stem, set()).update(names)
    return reach


def scan(repo: Repo, revisions: list) -> Report:
    findings: list = []
    unreadable: list = []
    tests_changed: list = []  # (old text, new text) of each edited or deleted test file
    edited: list = []  # (path, old text, new text) of each test file to compare
    support: dict = {}  # path of a changed support file -> functions that changed in it
    files_read = source_changed = 0
    for change in repo.changes(revisions):
        suffix = PurePosixPath(change.path).suffix.lower()
        python = suffix == ".py"
        data = not python and is_reference_data(change.old_path)
        tests = python and is_test_file(change.path)
        if (python and not tests) or suffix in _COMPILED:
            source_changed += 1
        if change.status == "A" or not (tests or data):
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
                tests_changed.append((decode(repo.blob(change.old_blob)), ""))
                continue
            old_bytes, new_bytes = repo.blob(change.old_blob), repo.read_new(change)
            if max(len(old_bytes), len(new_bytes)) > MAX_PYTHON_BYTES:
                unreadable.append(change.path)
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                old_text, new_text = decode(old_bytes), decode(new_bytes)
                tests_changed.append((old_text, new_text))
                if not PurePosixPath(change.path).name.startswith("test_"):
                    support[change.path] = changed_functions(old_text, new_text)
            edited.append((change.path, old_text, new_text))
        except Exception:  # one odd file must not hide the rest, or pass for a finding
            unreadable.append(change.path)
    for path, old_text, new_text in edited:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                findings += compare_python(path, old_text, new_text, _support_for(path, support))
            files_read += 1
        except Exception:
            unreadable.append(path)
    findings = [_removed_with_test(f, tests_changed) for f in findings]
    findings = _unread_by_tests(findings, repo, revisions)
    findings.sort(key=lambda f: (f.file, f.line, f.kind))
    return Report(findings, files_read, unreadable, source_changed)
