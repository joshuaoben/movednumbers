import os
import sys
import textwrap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from movednumbers.compare import compare_python  # noqa: E402


def compare(old, new, in_tests=True, path="tests/test_model.py"):
    return compare_python(path, textwrap.dedent(old), textwrap.dedent(new), in_tests)


def summary(findings):
    return [(f.kind, f.direction) for f in findings]
