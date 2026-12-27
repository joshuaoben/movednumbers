"""Changes that come with a likely reason go to a second list and do not fail a run."""

import ast
import json
import os
import unittest

from tests.support import Repository, compare

from movednumbers.compare import _plain_names
from movednumbers.datafiles import compare_data, is_reference_data


def body(*lines):
    return "def test_a():\n" + "".join(f"    {line}\n" for line in lines)


class LikelyReasons(unittest.TestCase):
    def one(self, old, new):
        found = compare(old, new)
        self.assertEqual(len(found), 1, found)
        return found[0]

    def test_clear_when_only_the_answer_moved(self):
        self.assertEqual(self.one(body("assert f(2) == 4.0"), body("assert f(2) == 5.0")).explained, "")

    def test_inputs_moved_in_the_same_test(self):
        found = self.one(body("r = f(10)", "assert r == 4.0"), body("r = f(20)", "assert r == 8.0"))
        self.assertIn("inputs may differ", found.explained)

    def test_the_answer_is_not_its_own_reason(self):
        for old, new in (("-4.25", "-5.5"), ("[-1.5, 2.0]", "[-1.5, 3.0]"), ("1 / 3", "1 / 4")):
            for lines in (("assert_allclose(f(x), {})",), ("hf_111 = {}", "assert_allclose(f(x), hf_111)")):
                with self.subTest(old=old, lines=lines):
                    code = body(*lines)
                    self.assertEqual(self.one(code.format(old), code.format(new)).explained, "")

    def test_answers_beside_a_threshold_that_is_an_input(self):
        code = (
            "@pytest.mark.parametrize('threshold, expected', [(0, 6), (1, {})])\n"
            "def test_a(threshold, expected):\n    assert count(data, threshold) == expected\n"
        )
        found = self.one(code.format(4), code.format(9))
        self.assertEqual((found.kind, found.explained), ("expected-value", ""))

    def test_fixture_changed(self):
        code = (
            "@pytest.fixture\ndef grid():\n    return make({})\n\n"
            "def test_a(grid):\n    assert f(grid) == {}\n"
        )
        self.assertIn("fixture grid", self.one(code.format(10, 4.0), code.format(20, 8.0)).explained)
        self.assertEqual(self.one(code.format(10, 4.0), code.format(10, 8.0)).explained, "")

    def test_helper_changed(self):
        code = "def make():\n    return Grid({})\n\ndef test_a():\n    assert f(make()) == {}\n"
        self.assertIn("helper make", self.one(code.format(10, 4.0), code.format(20, 8.0)).explained)
        self.assertEqual(self.one(code.format(10, 4.0), code.format(10, 8.0)).explained, "")

    def test_setting_changed(self):
        lines = 'r = f("{}")', "assert r == {}"
        old, new = body(*lines), body(*lines)
        found = self.one(old.format("F444W", 4.0), new.format("F322W2", 3.0))
        self.assertIn("setting", found.explained)

    def test_range_moved_with_its_setting(self):
        lines = 'r = f("{}")', "assert r > {}"
        code = body(*lines)
        self.assertIn("setting", self.one(code.format("F444W", 3.5), code.format("F322W2", 2.0)).explained)
        self.assertEqual(self.one(code.format("F444W", 3.5), code.format("F444W", 2.0)).explained, "")

    def test_message_is_not_a_setting(self):
        code = body('assert_equal(f(2), {}, err_msg="{}")')
        self.assertEqual(self.one(code.format(4.0, "old"), code.format(5.0, "new")).explained, "")

    def test_unrelated_fixture_is_not_a_reason(self):
        code = (
            "@pytest.fixture\ndef grid():\n    return make({})\n\n"
            "def test_a():\n    assert f(3) == {}\n"
        )
        self.assertEqual(self.one(code.format(10, 4.0), code.format(20, 8.0)).explained, "")

    def test_answer_now_computed(self):
        found = self.one(body("assert f(x) == 4.25"), body("assert f(x) == 17 / g(x)"))
        self.assertIn("computed", found.explained)

    def test_answer_computed_with_the_code_under_test_stays_clear(self):
        found = self.one(body("assert f(x) == 4.25"), body("assert f(x) == f(x)"))
        self.assertEqual(found.explained, "")
        self.assertIn("with f, which the test checks", found.note)

    def test_fewer_digits(self):
        found = self.one(body("assert_allclose(f(x), 1.23456)"), body("assert_allclose(f(x), 1.2346)"))
        self.assertIn("fewer digits", found.explained)
        found = self.one(body("assert_allclose(f(x), 1.23456)"), body("assert_allclose(f(x), 1.3)"))
        self.assertEqual(found.explained, "")

    def test_new_dictionary_entries_are_quiet(self):
        old = body("assert f(x) == {'a': 1.0, 'b': 2.0}")
        self.assertEqual(compare(old, body("assert f(x) == {'a': 1.0, 'b': 2.0, 'c': 3.0}")), [])
        found = self.one(old, body("assert f(x) == {'a': 1.0, 'b': 2.5, 'c': 3.0}"))
        self.assertEqual((found.kind, found.explained), ("expected-value", ""))

    def test_loosened_tolerance_stays_clear_when_inputs_moved(self):
        found = compare(
            body("r = f(10)", "assert_allclose(r, y, rtol=1e-6)"),
            body("r = f(20)", "assert_allclose(r, y, rtol=1e-3)"),
        )
        self.assertEqual([(f.kind, f.explained) for f in found], [("tolerance", "")])


class SameMeaning(unittest.TestCase):
    def test_skip_imported_from_another_module(self):
        code = "@{}.skip_data\ndef test_a():\n    assert f(2) == 4.0\n"
        self.assertEqual(compare(code.format("tests"), code.format("_shared_utils")), [])
        self.assertEqual(len(compare(code.format("tests"), code.format("shared").replace("_data", "_all"))), 1)

    def test_version_is_not_a_tolerance(self):
        self.assertEqual(compare("pkg_acc = 'pkg>=0.13'\n", "pkg_acc = 'pkg>=0.14'\n"), [])

    def test_trailing_commas_in_json(self):
        old, new = b'{"a": [1.5, 2.5,],}', b'{"a": [1.5, 2.5]}'
        self.assertEqual(compare_data("tests/data/a.json", old, new), [])
        self.assertEqual(len(compare_data("tests/data/a.json", old, new.replace(b"2.5", b"3.5"))), 1)


class SupportFiles(Repository):
    def second_list(self):
        code, output, _ = self.run_tool("--format", "json", "HEAD^..HEAD")
        return code, json.loads(output)["with_context"]

    def test_helper_in_another_file(self):
        test = "from tests.helpers import make\n\ndef test_b():\n    assert f(make()) == {}\n"
        for size, answer in ((10, 4.0), (20, 8.0)):
            self.write("tests/helpers.py", f"def make():\n    return Grid({size})\n")
            self.write("tests/test_b.py", test.format(answer))
            self.commit()
        code, explained = self.second_list()
        self.assertEqual(code, 0)
        self.assertIn("helper make", explained[0]["explained"])

    def test_fixture_in_conftest(self):
        for size, answer in ((10, 4.0), (20, 8.0)):
            self.write("tests/conftest.py", f"@pytest.fixture\ndef grid():\n    return Grid({size})\n")
            self.write("tests/test_b.py", f"def test_b(grid):\n    assert f(grid) == {answer}\n")
            self.commit()
        code, explained = self.second_list()
        self.assertEqual(code, 0)
        self.assertIn("fixture grid", explained[0]["explained"])

    def test_removed_input_file_nothing_names(self):
        for name in ("pool.csv", "expected_pool.csv"):
            with self.subTest(name=name):
                self.write(f"tests/data/{name}", "1,2.5\n")
                self.commit()
                os.remove(os.path.join(self.root, f"tests/data/{name}"))
                self.commit()
                code, explained = self.second_list()
                self.assertEqual(code, int(name.startswith("expected")))
                self.assertEqual(len(explained), int(not name.startswith("expected")))


class DataReasons(unittest.TestCase):
    def test_renamed_keys_are_quiet(self):
        self.assertEqual(compare_data("tests/r.json", b'{"a": 1.5, "b": 2}', b'{"x": {"a": 1.5}, "b": 2}'), [])

    def test_moved_value_under_the_same_key_stays_clear(self):
        found = compare_data("tests/r.json", b'{"a": 1.5, "b": 2}', b'{"x": 2, "b": 3}')
        self.assertEqual([f.explained for f in found], [""])

    def test_new_layout(self):
        found = compare_data("tests/r.json", b'{"a": 1.5, "b": 2}', b'{"x": 7.5, "b": 2}')
        self.assertIn("laid out anew", found[0].explained)

    def test_numbers_dropped_stays_clear(self):
        found = compare_data("tests/r.json", b'{"a": 1.5, "b": 2}', b'{"b": 2}')
        self.assertEqual([f.explained for f in found], [""])

    def test_source_lists_are_not_data(self):
        self.assertFalse(is_reference_data("tests/data/sources.json"))


class SkipConditions(unittest.TestCase):
    def same(self, a, b):
        self.assertEqual(*(_plain_names(ast.parse(t, mode="eval").body) for t in (a, b)))

    def test_same_condition_written_differently(self):
        self.same("not _HAS_NET", "not _has_net()")
        self.same("sys.platform in ('linux', 'darwin')", "platform.system() in ('Darwin', 'Linux')")

    def test_different_conditions(self):
        with self.assertRaises(AssertionError):
            self.same("sys.platform == 'linux'", "sys.platform == 'win32'")


class Limits(unittest.TestCase):
    def test_limits_on_plain_names(self):
        for old, new in [
            ("max_err < 1e-6", "max_err < 1e-3"), ("w.p - 0.1 < 0.0001", "w.p - 0.1 < 0.01"),
            ("1e-6 > max_err", "1e-3 > max_err"), ("min_corr > 0.9", "min_corr > 0.5"),
            ("2 * w.x < 3", "2 * w.x < 9"),
        ]:
            with self.subTest(old=old):
                self.assertTrue(compare(body("assert " + old), body("assert " + new)))
                self.assertEqual(compare(body("assert " + new), body("assert " + old)), [])

    def test_digits_held_in_a_parametrize_column(self):
        code = (
            "@pytest.mark.parametrize('m, tol', [('a', {}), ('b', 1)])\n"
            "def test_n(m, tol):\n    assert_array_almost_equal(f(m), g(m), tol)\n"
        )
        self.assertTrue(compare(code.format(2), code.format(0)))
        self.assertEqual(compare(code.format(0), code.format(2)), [])


class TwoLists(Repository):
    def edit(self, old, new):
        self.write("tests/test_two.py", old)
        self.commit()
        self.write("tests/test_two.py", new)

    def test_likely_reason_does_not_fail_unless_asked(self):
        self.edit(body("r = f(10)", "assert r == 4.0"), body("r = f(20)", "assert r == 8.0"))
        code, out, _ = self.run_tool()
        self.assertEqual(code, 0)
        self.assertIn("Also changed, with a likely reason", out)
        self.assertIn("0 findings", out)
        self.assertIn("1 more changed", out)
        self.assertEqual(self.run_tool("--all")[0], 1)
        report = json.loads(self.run_tool("--format", "json")[1])
        self.assertEqual((len(report["findings"]), len(report["with_context"])), (0, 1))

    def test_removed_data_with_its_test(self):
        self.write("tests/test_two.py", body("assert f() == load('old_ref.csv')"))
        self.write("tests/data/old_ref.csv", "1,2\n3,4\n")
        self.commit()
        os.remove(os.path.join(self.root, "tests/data/old_ref.csv"))
        self.assertEqual(self.run_tool()[0], 1)
        os.remove(os.path.join(self.root, "tests/test_two.py"))
        code, out, _ = self.run_tool()
        self.assertEqual(code, 0)
        self.assertIn("the test that read it was removed", out)


if __name__ == "__main__":
    unittest.main()
