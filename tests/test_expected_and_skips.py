import unittest

from tests.support import compare, summary

CHANGED = [("expected-value", "changed")]


def body(*lines):
    return "def test_a():\n" + "".join(f"    {line}\n" for line in lines)


class ExpectedValues(unittest.TestCase):
    def test_equality(self):
        found = compare(body("assert total(x) == 41.5"), body("assert total(x) == 43.0"))
        self.assertEqual(summary(found), CHANGED)
        self.assertIn("41.5", found[0].old)
        self.assertIn("43.0", found[0].new)
        self.assertEqual(found[0].line, 2)

    def test_approx_and_array_forms(self):
        for old, new in [
            ("assert f(x) == pytest.approx(1.5)", "assert f(x) == pytest.approx(1.9)"),
            ("np.testing.assert_allclose(f(x), [1.0, 2.0])", "np.testing.assert_allclose(f(x), [1.0, 2.5])"),
            ("self.assertEqual(f(x), 7)", "self.assertEqual(f(x), 8)"),
            ("assert_quantity_allclose(d, 1.5 * u.m)", "assert_quantity_allclose(d, 1.7 * u.m)"),
            ("assert str(q) == '1.25 m'", "assert str(q) == '1.35 m'"),
            ("assert abs(f(x) - 1.5) < 1e-8", "assert abs(f(x) - 2.5) < 1e-8"),
        ]:
            with self.subTest(new=new):
                self.assertEqual(summary(compare(body(old), body(new))), CHANGED)

    def test_expected_held_in_a_variable(self):
        old = body("expected = np.array([1.0, 2.0])", "assert_allclose(f(), expected)")
        new = body("expected = np.array([1.0, 2.2])", "assert_allclose(f(), expected)")
        self.assertEqual(summary(compare(old, new)), CHANGED)

    def test_module_level_reference_constant(self):
        found = compare("REFERENCE = [0.1, 0.2]\n", "REFERENCE = [0.1, 0.3]\n")
        self.assertEqual(summary(found), CHANGED)

    def test_parametrize_expected_column(self):
        template = (
            "@pytest.mark.parametrize('n, expected', [(1, 2.0), (2, {})])\n"
            "def test_a(n, expected):\n    assert f(n) == expected\n"
        )
        found = compare(template.format("4.0"), template.format("5.0"))
        self.assertEqual(summary(found), CHANGED)

    def test_literal_replaced_by_computed_value(self):
        found = compare(body("assert f(x) == 4.25"), body("assert f(x) == f(x)"))
        self.assertEqual(summary(found), [("expected-value", "unknown")])

    def test_note_when_the_inputs_also_changed(self):
        found = compare(
            body("r = f(10)", "assert r == 4.0"), body("r = f(20)", "assert r == 8.0")
        )
        self.assertIn("inputs may differ", found[0].explained)

    def test_quiet_cases(self):
        for old, new in [
            (body("assert f(2) == 4"), body("assert f(3) == 9")),
            (body("assert f(x) == 4"), body("assert f(x) == 4.0")),
            (body("assert f(x) == -2"), body("assert f(x) == -(2)")),
            (body("assert f(x) == [1.0, 2.0]"), body("assert f(x) == np.array([1.0, 2.0])")),
            (body("assert f(x) == 1"), body("assert f(x) == 1", "assert g(x) == 2")),
            (body("assert f(x) == 1", "assert f(y) == 2"), body("assert f(y) == 2")),
            (body("assert name == 'alpha'"), body("assert name == 'beta'")),
            (body("x = 1.0", "assert f(x) is not None"), body("x = 2.0", "assert f(x) is not None")),
            ("EXPECTED = 4.5\n" + body("assert f() == EXPECTED"),
             "EXPECTED = 4.5\n" + body("assert f() == 4.5")),
        ]:
            with self.subTest(new=new):
                self.assertEqual(compare(old, new), [])

    def test_parametrize_new_row_and_changed_inputs_are_quiet(self):
        template = (
            "@pytest.mark.parametrize('n, expected', [{}])\n"
            "def test_a(n, expected):\n    assert f(n) == expected\n"
        )
        self.assertEqual(compare(template.format("(1, 2.0)"), template.format("(1, 2.0), (2, 4.0)")), [])
        self.assertEqual(compare(template.format("(1, 2.0)"), template.format("(3, 6.0)")), [])


class Skips(unittest.TestCase):
    def test_new_marks_on_an_existing_test(self):
        for mark in [
            "@pytest.mark.skip", "@pytest.mark.skip(reason='flaky')",
            "@pytest.mark.xfail", "@pytest.mark.skipif(True, reason='x')",
            "@unittest.skip('slow')", "@unittest.expectedFailure",
        ]:
            with self.subTest(mark=mark):
                found = compare(body("assert f()"), f"{mark}\n" + body("assert f()"))
                self.assertEqual(summary(found), [("skip", "disabled")])

    def test_inline_and_module_level(self):
        found = compare(body("assert f()"), body("pytest.skip('broken on CI')", "assert f()"))
        self.assertEqual(summary(found), [("skip", "disabled")])
        found = compare("import pytest\n", "import pytest\npytestmark = pytest.mark.skip\n")
        self.assertEqual(summary(found), [("skip", "disabled")])

    def test_mark_on_one_parametrize_row(self):
        old = "@pytest.mark.parametrize('n', [1, 2])\ndef test_a(n):\n    assert f(n)\n"
        new = old.replace("[1, 2]", "[1, pytest.param(2, marks=pytest.mark.xfail)]")
        self.assertEqual(summary(compare(old, new)), [("skip", "disabled")])

    def test_changed_condition(self):
        old = "@pytest.mark.skipif(OLD, reason='r')\n" + body("assert f()")
        new = "@pytest.mark.skipif(ALWAYS, reason='r')\n" + body("assert f()")
        self.assertEqual(summary(compare(old, new)), [("skip", "unknown")])

    def test_quiet_cases(self):
        skipped = "@pytest.mark.skip(reason='old reason')\n" + body("assert f()")
        for old, new in [
            (body("assert f()"), body("assert f()") + "\n@pytest.mark.skip\ndef test_new():\n    pass\n"),
            (skipped, skipped.replace("old reason", "a better reason")),
            (skipped, body("assert f()")),
        ]:
            with self.subTest(new=new):
                self.assertEqual(compare(old, new), [])


class SameThingSaidAnotherWay(unittest.TestCase):
    def test_a_skip_that_applies_to_the_same_runs(self):
        body = "{}\ndef test_a():\n    assert f() == 1\n"
        for old, new in [
            ("@unittest.skipIf(OLD, 'why')", "@pytest.mark.skipif(OLD, reason='why')"),
            ("@pytest.mark.skipif(not which('bader'), reason='none')",
             "@pytest.mark.skipif(not shutil.which('bader'), reason='none')"),
            ("@pytest.mark.skipif(netCDF4 is None or True, reason='a')",
             "@pytest.mark.skipif(netCDF4 is None, reason='b')"),
        ]:
            with self.subTest(old=old):
                self.assertEqual(compare(body.format(old), body.format(new)), [])

    def test_a_skip_that_applies_to_more_runs(self):
        body = "{}\ndef test_a():\n    assert f() == 1\n"
        for old, new in [
            ("@unittest.skipIf(OLD, 'why')", "@pytest.mark.skipif(OLD or MAC, reason='why')"),
            ("@pytest.mark.skipif(which('a') is None, reason='x')",
             "@pytest.mark.skipif(which('b') is None, reason='x')"),
            ("@pytest.mark.skipif(a is None, reason='x')",
             "@pytest.mark.skipif(a is None or True, reason='x')"),
        ]:
            with self.subTest(old=old):
                self.assertEqual([k for k, _ in summary(compare(body.format(old), body.format(new)))],
                                 ["skip"])

    def test_printed_output_with_the_same_numbers(self):
        body = "expected = '''ENCUT = {}\nSIGMA = 0.05\nNSW = 99\n'''\n"
        self.assertEqual(compare(body.format("500"), body.format("500.0")), [])
        self.assertEqual([k for k, _ in summary(compare(body.format("500"), body.format("500.1")))],
                         ["expected-value"])

    def test_a_message_escaped_for_matching(self):
        body = "def test_a():\n    expected_message = {}\n    check(expected_message)\n"
        self.assertEqual(compare(body.format("'version 0.5'"), body.format("re.escape('version 0.5')")), [])

    def test_a_labelled_table_that_gains_a_row(self):
        body = "constants_reference = ({})\n"
        old = "('calorie', 4.184), ('k', 0.0083)"
        self.assertEqual(compare(body.format(old), body.format("('calorie', 4.184), ('new', 1.0), ('k', 0.0083)")), [])
        self.assertEqual(
            [k for k, _ in summary(compare(body.format(old), body.format("('calorie', 4.2), ('new', 1.0), ('k', 0.0083)")))],
            ["expected-value"])
        self.assertEqual(
            [k for k, _ in summary(compare("expected = [[1, 2], [3, 4]]\n", "expected = [[1, 2], [3, 4], [5, 6]]\n"))],
            ["expected-value"])


if __name__ == "__main__":
    unittest.main()
