"""Hostile repositories, unusual files, and answers kept in unusual places."""

import gzip
import hashlib
import json
import os
import time
import unittest

from tests.support import compare
from tests.test_data_and_cli import CommandLine as _Repository

from movednumbers.datafiles import compare_data


def pointer(data):
    digest = hashlib.sha256(data).hexdigest()
    return (f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\n"
            f"size {len(data)}\n").encode()


class Repository(_Repository):
    """The repository fixture without its own tests."""

    def test_filter_commands_are_never_run(self):
        marker = os.path.join(self.root, "ran")
        self.write(".gitattributes", "*.csv filter=evil\n")
        self.git("config", "filter.evil.clean", f"touch '{marker}'; cat")
        self.git("config", "filter.evil.smudge", f"touch '{marker}'; cat")
        self.git("config", "filter.evil.required", "true")
        self.write("tests/data/ref.csv", "0,2.0\n")
        code, out, _ = self.run_tool()
        self.assertFalse(os.path.exists(marker))
        self.assertEqual(code, 1)
        self.assertIn("ref.csv", out)

    def test_an_unchecked_file_is_never_hidden_by_findings(self):
        self.change_both()
        self.write("tests/test_b.py", "def test_b(): pass\n")
        self.commit()
        self.change_both()
        self.write("tests/data/ref.csv", "0,3.0\n")
        self.write("tests/test_b.py", "def test_b(:\n")
        for args in [(), ("--exit-zero",)]:
            with self.subTest(args=args):
                code, out, _ = self.run_tool(*args)
                self.assertEqual(code, 2)
                self.assertIn("ref.csv", out)
                self.assertIn("not checked", out)

    def test_very_large_integers(self):
        self.write("tests/test_a.py", "def test_a():\n    assert f() == 1" + "0" * 400 + "\n")
        self.commit()
        self.write("tests/test_a.py", "def test_a():\n    assert f() == 2" + "0" * 400 + "\n")
        self.assertEqual(self.run_tool()[0], 1)


for _name in [n for n in dir(_Repository) if n.startswith("test_")]:
    setattr(Repository, _name, None)
del _Repository


class StoredFiles(unittest.TestCase):
    def one(self, path, old, new):
        found = compare_data(path, old, new)
        self.assertEqual(len(found), 1, found)
        return found[0]

    def test_git_lfs_pointers(self):
        old, new = b"0,1.0\n", b"0,2.0\n"
        self.assertEqual(compare_data("tests/ref.csv", old, pointer(old)), [])
        self.assertIn("Git LFS", self.one("tests/ref.csv", pointer(old), pointer(new)).note)
        self.assertIn("Git LFS", self.one("tests/ref.csv", pointer(old), new).note)

    def test_a_damaged_archive_is_reported(self):
        whole = gzip.compress(b"0,1.0\n" * 50)
        for damaged in [whole[:20], whole[:12] + b"\xff\xff\xff" + whole[15:]]:
            with self.subTest(damaged=damaged):
                found = self.one("tests/ref.csv.gz", whole, damaged)
                self.assertEqual(found.direction, "unknown")

    def test_number_styles_in_text(self):
        for old, new in [(b"a|1.0|2.0\n", b"a|1.0|2.5\n"), (b"energy=1.5\n", b"energy=1.7\n"),
                         (b"x 1.0D+05\n", b"x 2.0D+05\n"), (b"x 12%\n", b"x 14%\n"),
                         (b"x 5.1eV\n", b"x 5.3eV\n")]:
            with self.subTest(old=old):
                self.one("tests/ref.txt", old, new)
        self.assertEqual(compare_data("tests/ref.txt", b"x 1.0D+05\n", b"x 1.0e5\n"), [])

    def test_json_answers_that_are_not_plain_numbers(self):
        for old, new in [(True, False), (1.5, None), ("1.5", "1.7")]:
            with self.subTest(old=old):
                self.one("tests/ref.json", json.dumps({"a": old}).encode(),
                         json.dumps({"a": new}).encode())
        self.assertEqual(
            compare_data("tests/ref.json", b'{"title": "old"}', b'{"title": "new"}'), [])

    def test_a_long_table_takes_seconds(self):
        old = [f"{i},{i * 0.5}" for i in range(20000)]
        new = [f"{i},{i * 0.5 + (i % 2)}" for i in range(20000)]
        start = time.monotonic()
        self.one("tests/ref.csv", "\n".join(old).encode(), "\n".join(new).encode())
        self.assertLess(time.monotonic() - start, 20)


class AnswersElsewhere(unittest.TestCase):
    def kinds(self, old, new, **kwargs):
        return [f.kind for f in compare(old, new, **kwargs)]

    def test_a_column_used_as_the_expected_side(self):
        text = """
            import pytest
            @pytest.mark.parametrize("x, y", [(1, 2.0), (2, {})])
            def test_a(x, y):
                assert f(x) == y
        """
        self.assertEqual(self.kinds(text.format("4.0"), text.format("4.5")), ["expected-value"])

    def test_an_input_column_is_quiet(self):
        text = """
            import pytest
            @pytest.mark.parametrize("x, y", [(1, 2.0), ({}, 4.0)])
            def test_a(x, y):
                assert f(x) == y
        """
        self.assertEqual(self.kinds(text.format("2"), text.format("3")), [])

    def test_a_module_of_stored_results(self):
        old = "params = [1.0, 2.0]\nfit = Bunch(bse=0.5, nobs=10)\n"
        for new in [old.replace("2.0", "2.5"), old.replace("0.5", "0.6")]:
            with self.subTest(new=new):
                self.assertEqual(
                    self.kinds(old, new, path="pkg/tests/results/ols.py"), ["expected-value"])
                self.assertEqual(self.kinds(old, new, path="pkg/tests/helpers.py"), [])

    def test_a_skip_mark_given_a_name(self):
        old = "import pytest\nslow = pytest.mark.skip\ndef test_a():\n    assert f() == 1.0\n"
        new = old.replace("def test_a", "@slow\ndef test_a")
        self.assertEqual(self.kinds(old, new), ["skip"])

    def test_values_kept_on_the_test_class(self):
        text = """
            class TestA:
                def setup_method(self):
                    self.{0} = {1}
                def test_a(self):
                    assert f() == self.{0}
        """
        self.assertEqual(self.kinds(text.format("x", 1.5), text.format("want", 1.5)), [])
        self.assertEqual(
            self.kinds(text.format("x", 1.5), text.format("x", 1.7)), ["expected-value"])
        given = text.replace("f()", "f(self.{0})")
        self.assertEqual(self.kinds(given.format("x", 1.5), given.format("x", 1.7)), [])

    def test_values_in_the_body_of_the_test_class(self):
        text = """
            class TestA:
                prec = {}
                frames = {}
                def test_a(self):
                    assert_almost_equal(f(), g(), self.prec)
                    assert_equal(h(), self.frames)
        """
        self.assertEqual(self.kinds(text.format(3, 101), text.format(0, 101)),
                         ["tolerance-constant"])
        self.assertEqual(self.kinds(text.format(3, 101), text.format(5, 101)), [])
        self.assertEqual(self.kinds(text.format(3, 101), text.format(3, 90)), ["expected-value"])

    def test_an_answer_that_is_also_tested_for_nan(self):
        text = """
            import pytest
            @pytest.mark.parametrize("x, value", [(1, 0.0), (2, {})])
            def test_a(x, value):
                if np.isnan(value):
                    return
                assert_allclose(f(x), value)
        """
        self.assertEqual(self.kinds(text.format("4.0"), text.format("4.5")), ["expected-value"])


if __name__ == "__main__":
    unittest.main()
