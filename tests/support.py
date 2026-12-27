import contextlib
import io
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from movednumbers.cli import main  # noqa: E402
from movednumbers.compare import compare_python  # noqa: E402


def compare(old, new, path="tests/test_model.py"):
    return compare_python(path, textwrap.dedent(old), textwrap.dedent(new))


def summary(findings):
    return [(f.kind, f.direction) for f in findings]


class Repository(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = self.directory.name
        self.git("init", "-q")
        self.write("tests/test_a.py", "def test_a():\n    assert f() == 1.5\n")
        self.write("tests/data/ref.csv", "0,1.0\n")
        self.write("pkg.py", "def f():\n    return 1.5\n")
        self.commit()

    def tearDown(self):
        self.directory.cleanup()

    def git(self, *args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
             "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
            cwd=self.root, check=True, capture_output=True,
        )

    def write(self, path, text):
        full = os.path.join(self.root, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as handle:
            handle.write(text)

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-qm", "c")

    def run_tool(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--repo", self.root, *args])
        return code, out.getvalue(), err.getvalue()

    def change_both(self):
        self.write("tests/test_a.py", "def test_a():\n    assert f() == 1.75\n")
        self.write("tests/data/ref.csv", "0,2.0\n")
        self.write("pkg.py", "def f():\n    return 1.75\n")
