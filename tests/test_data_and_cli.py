import contextlib
import io
import json
import os
import struct
import subprocess
import tempfile
import unittest
import zipfile

from tests import support  # noqa: F401  (puts src on the path)

from movednumbers.cli import main
from movednumbers.datafiles import compare_data, is_reference_data


def npy(values, descr="<f8"):
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': ({len(values)},), }}"
    header = header.ljust(117) + "\n"
    return (
        b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode()
        + struct.pack(f"<{len(values)}d", *values)
    )


class DataFiles(unittest.TestCase):
    def note(self, path, old, new):
        found = compare_data(path, old, new)
        self.assertEqual(len(found), 1, found)
        return found[0]

    def test_csv_values_moved(self):
        found = self.note("tests/ref.csv", b"t,y\n0,1.0\n1,2.0\n", b"t,y\n0,1.0\n1,2.5\n")
        self.assertEqual(found.line, 3)
        self.assertIn("largest relative change 0.2", found.note)

    def test_csv_quiet_cases(self):
        old = b"t,y\n0,1.0\n1,2.0\n"
        for new in [b"t,y\n0,1.00\n1,2e0\n", old + b"2,3.0\n", b"t,y\n1,2.0\n0,1.0\n",
                    b"time,value\n0,1.0\n1,2.0\n", b"# new comment\n" + old]:
            with self.subTest(new=new):
                self.assertEqual(compare_data("tests/ref.csv", old, new), [])

    def test_rows_removed(self):
        found = self.note("tests/ref.txt", b"1 2\n3 4\n", b"1 2\n")
        self.assertIn("removed", found.note)

    def test_json(self):
        found = self.note("tests/ref.json", b'{"a": [1.0, 2.0]}', b'{"a": [1.0, 3.0]}')
        self.assertIn("$.a[1]", found.note)
        self.assertEqual(compare_data("tests/ref.json", b'{"a": 1}', b'{ "a": 1, "b": 2 }'), [])

    def test_npy_and_npz(self):
        found = self.note("tests/ref.npy", npy([1.0, 2.0]), npy([1.0, 4.0]))
        self.assertIn("1 of 2", found.note)

        def npz(values):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr("flux.npy", npy(values))
            return buffer.getvalue()

        self.assertIn("flux", self.note("tests/ref.npz", npz([1.0]), npz([9.0])).note)
        self.assertEqual(compare_data("tests/ref.npz", npz([1.0]), npz([1.0]) + b""), [])

    def test_rows_appended_to_an_array(self):
        for new in [[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]]:
            with self.subTest(new=new):
                self.assertEqual(compare_data("tests/ref.npy", npy([1.0, 2.0]), npy(new)), [])
        found = self.note("tests/ref.npy", npy([1.0, 2.0]), npy([1.0, 2.5, 3.0]))
        self.assertIn("shape", found.note)

    def test_object_arrays_are_never_loaded(self):
        found = self.note("tests/ref.npy", npy([1.0]), npy([1.0], "|O8"))
        self.assertEqual(found.direction, "unknown")

    def test_binary_formats_are_reported_not_compared(self):
        for name in ["tests/ref.h5", "tests/ref.nc", "tests/data/ref.fits"]:
            with self.subTest(name=name):
                found = self.note(name, b"\x89HDF1", b"\x89HDF22")
                self.assertIn("not compared", found.note)

    def test_which_files_count(self):
        for path in ["tests/data/a.csv", "pkg/tests/expected.npy", "results_reference.json",
                     "lib/baseline_images/plot.png"]:
            self.assertTrue(is_reference_data(path), path)
        for path in ["README.txt", "requirements.txt", "tests/CMakeLists.txt", "docs/plot.png",
                     "package.json", "pkg/config.json", "tests/test_a.py", "logo.png"]:
            self.assertFalse(is_reference_data(path), path)


class CommandLine(unittest.TestCase):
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

    def test_no_change(self):
        code, out, _ = self.run_tool()
        self.assertEqual(code, 0)
        self.assertIn("0 findings", out)

    def test_working_tree_staged_and_range(self):
        self.change_both()
        for step, args in [("tree", []), ("staged", ["--staged"]), ("range", ["HEAD~1..HEAD"])]:
            with self.subTest(step=step):
                if step == "staged":
                    self.git("add", ".")
                if step == "range":
                    self.git("commit", "-qm", "d")
                code, out, _ = self.run_tool(*args, "--format", "json")
                report = json.loads(out)
                self.assertEqual(code, 1)
                self.assertEqual(
                    sorted(f["kind"] for f in report["findings"]),
                    ["expected-value", "reference-data"],
                )
                self.assertEqual(report["source_files_changed"], 1)
                self.assertTrue(all(f["why"] for f in report["findings"]))

    def test_text_output_and_exit_zero(self):
        self.change_both()
        code, out, _ = self.run_tool("--exit-zero")
        self.assertEqual(code, 0)
        self.assertIn("tests/test_a.py:2", out)
        self.assertIn("also edits 1 other", out)

    def test_deleted_reference_file(self):
        os.remove(os.path.join(self.root, "tests/data/ref.csv"))
        code, out, _ = self.run_tool()
        self.assertEqual(code, 1)
        self.assertIn("file removed", out)

    def test_renamed_reference_file_is_quiet(self):
        self.git("mv", "tests/data/ref.csv", "tests/data/ref2.csv")
        self.assertEqual(self.run_tool("--staged")[0], 0)

    def test_unreadable_file_is_not_a_pass(self):
        self.write("tests/test_a.py", "def test_a(:\n")
        code, out, _ = self.run_tool()
        self.assertEqual(code, 2)
        self.assertIn("not checked", out)

    def test_bad_revision(self):
        code, _, err = self.run_tool("nope..HEAD")
        self.assertEqual(code, 2)
        self.assertIn("movednumbers:", err)


if __name__ == "__main__":
    unittest.main()
