import contextlib
import io
import json
import os
import struct
import subprocess
import tempfile
import unittest
import zipfile

from tests.support import Repository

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

    def test_a_very_large_file_that_only_gained_a_final_newline(self):
        big = b"[" + b"1.25, " * 800_000 + b"1.25]"
        self.assertEqual(compare_data("tests/a.json", big, big + b"\n"), [])
        self.assertEqual(len(compare_data("tests/a.json", big, big.replace(b"1.25]", b"1.35]"))), 1)


class CommandLine(Repository):
    def test_only_what_a_test_accepts_is_reported(self):
        line = "tol = {}\nroot(f, x0, xtol={})\n"
        paths = ["solve.py", "helpers/testsuite/checks.py", "MyTests/checks.py"]
        for path in paths:
            self.write("lib/" + path, line.format("1e-9", "1e-9"))
        self.commit()
        for path in paths:
            self.write("lib/" + path, line.format("1e-3", "1e-3"))
        code, out, _ = self.run_tool("--format", "json")
        report = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual({f["file"] for f in report["findings"]}, {"lib/" + p for p in paths[1:]})
        self.assertEqual(report["source_files_changed"], 1)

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
