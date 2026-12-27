import unittest

from tests.support import compare, summary


def call(line, header="import numpy as np\nimport pytest\n"):
    return f"{header}\ndef test_a():\n    {line}\n"


class Looser(unittest.TestCase):
    def assert_looser(self, old, new):
        found = compare(call(old), call(new))
        self.assertEqual(summary(found), [("tolerance", "looser")], found)
        return found[0]

    def test_each_tolerance_keyword(self):
        for old, new in [
            ("assert x == pytest.approx(1.0, rel=1e-9)", "assert x == pytest.approx(1.0, rel=1e-3)"),
            ("assert x == pytest.approx(1.0, abs=1e-9)", "assert x == pytest.approx(1.0, abs=1e-3)"),
            ("np.testing.assert_allclose(x, y, rtol=1e-12)", "np.testing.assert_allclose(x, y, rtol=1e-4)"),
            ("np.testing.assert_allclose(x, y, atol=0)", "np.testing.assert_allclose(x, y, atol=1e-4)"),
            ("assert np.isclose(x, y, rtol=1e-8)", "assert np.isclose(x, y, rtol=1e-2)"),
            ("self.assertAlmostEqual(x, y, places=10)", "self.assertAlmostEqual(x, y, places=2)"),
            ("self.assertAlmostEqual(x, y, delta=0.01)", "self.assertAlmostEqual(x, y, delta=0.5)"),
            ("np.testing.assert_almost_equal(x, y, 12)", "np.testing.assert_almost_equal(x, y, 3)"),
            ("np.testing.assert_array_almost_equal(x, y, decimal=8)",
             "np.testing.assert_array_almost_equal(x, y, decimal=2)"),
        ]:
            with self.subTest(new=new):
                self.assert_looser(old, new)

    def test_reports_line_and_values(self):
        found = self.assert_looser(
            "np.testing.assert_allclose(x, y, rtol=1e-12)",
            "np.testing.assert_allclose(x, y, rtol=1e-4)",
        )
        self.assertEqual((found.line, found.old, found.new), (5, "rtol=1e-12", "rtol=0.0001"))
        self.assertEqual(found.scope, "test_a")

    def test_widening_past_the_library_default(self):
        self.assert_looser("assert x == pytest.approx(1.0)", "assert x == pytest.approx(1.0, rel=0.1)")

    def test_removing_a_tight_tolerance_falls_back_to_a_looser_default(self):
        self.assert_looser(
            "np.testing.assert_allclose(x, y, rtol=1e-14)", "np.testing.assert_allclose(x, y)"
        )

    def test_exact_comparison_made_approximate(self):
        found = compare(call("assert x == 3.5"), call("assert x == pytest.approx(3.5, rel=0.2)"))
        self.assertEqual(summary(found), [("tolerance", "looser")])

    def test_scaled_unknown_epsilon(self):
        self.assert_looser(
            "np.testing.assert_allclose(x, y, rtol=10 * eps)",
            "np.testing.assert_allclose(x, y, rtol=1000 * eps)",
        )

    def test_constant_named_as_tolerance(self):
        template = "import numpy as np\nRTOL = {}\n\ndef test_a():\n    np.testing.assert_allclose(f(), g(), rtol=RTOL)\n"
        found = compare(template.format("1e-10"), template.format("1e-3"))
        self.assertEqual(summary(found), [("tolerance-constant", "looser")])
        self.assertEqual((found[0].line, found[0].old, found[0].new), (2, "RTOL = 1e-10", "RTOL = 0.001"))

    def test_constant_recognised_by_use_not_by_name(self):
        template = "FUDGE = {}\n\ndef test_a():\n    assert abs(f() - g()) < FUDGE\n"
        found = compare(template.format("1e-10"), template.format("1e-3"))
        self.assertEqual(summary(found), [("tolerance-constant", "looser")])

    def test_constant_defined_without_use_in_the_same_file(self):
        found = compare("RTOL = 1e-10\n", "RTOL = 1e-3\n", path="tests/helpers.py")
        self.assertEqual(summary(found), [("tolerance-constant", "looser")])

    def test_digits_constant_is_looser_when_smaller(self):
        found = compare("DECIMAL_PLACES = 10\n", "DECIMAL_PLACES = 3\n")
        self.assertEqual(summary(found), [("tolerance-constant", "looser")])

    def test_dictionary_of_tolerances(self):
        old = "TOLERANCES = {'flux': 1e-8, 'mass': 1e-8}\n"
        new = "TOLERANCES = {'flux': 1e-2, 'mass': 1e-8}\n"
        found = compare(old, new)
        self.assertEqual(summary(found), [("tolerance-constant", "looser")])
        self.assertIn("flux", found[0].new)

    def test_literal_replaced_by_looser_name(self):
        old = "def test_a():\n    check_close(x, y, rtol=1e-12)\n"
        new = "LOOSE = 1e-2\n\ndef test_a():\n    check_close(x, y, rtol=LOOSE)\n"
        self.assertEqual(summary(compare(old, new)), [("tolerance", "looser")])

    def test_abs_difference_limit(self):
        found = compare(call("assert abs(x - 1.5) < 1e-8"), call("assert abs(x - 1.5) < 1e-1"))
        self.assertEqual(summary(found), [("tolerance", "looser")])

    def test_lower_bound_lowered(self):
        found = compare(call("assert score > 0.99"), call("assert score > 0.5"))
        self.assertEqual(summary(found), [("bound", "looser")])

    def test_parametrize_tolerance_column(self):
        template = (
            "import pytest\n@pytest.mark.parametrize('n, rtol', [(1, 1e-9), (2, {})])\n"
            "def test_a(n, rtol):\n    check_close(f(n), g(n), rtol=rtol)\n"
        )
        found = compare(template.format("1e-9"), template.format("1e-2"))
        self.assertEqual(summary(found), [("tolerance", "looser")])

    def test_solver_tolerance_in_library_code(self):
        template = "def solve(f):\n    return root(f, x0, xtol={})\n"
        found = compare(template.format("1e-12"), template.format("1e-3"), in_tests=False,
                        path="pkg/solve.py")
        self.assertEqual(summary(found), [("tolerance", "looser")])


class NotFlagged(unittest.TestCase):
    def assert_quiet(self, old, new, **kwargs):
        self.assertEqual(compare(old, new, **kwargs), [])

    def test_tightened(self):
        for old, new in [
            ("assert x == pytest.approx(1.0, rel=1e-3)", "assert x == pytest.approx(1.0, rel=1e-9)"),
            ("self.assertAlmostEqual(x, y, places=2)", "self.assertAlmostEqual(x, y, places=10)"),
            ("np.testing.assert_allclose(x, y)", "np.testing.assert_allclose(x, y, rtol=1e-12)"),
            ("assert abs(x - 1.5) < 1e-1", "assert abs(x - 1.5) < 1e-8"),
            ("assert score > 0.5", "assert score > 0.99"),
        ]:
            with self.subTest(new=new):
                self.assert_quiet(call(old), call(new))

    def test_tightened_constant(self):
        self.assert_quiet("RTOL = 1e-3\n", "RTOL = 1e-9\n")

    def test_same_value_written_differently(self):
        self.assert_quiet("RTOL = 0.001\n", "RTOL = 1e-3\n")

    def test_new_test_with_a_loose_tolerance(self):
        old = "def test_a():\n    assert f() == 1\n"
        new = old + "\ndef test_b():\n    check_close(g(), 2.0, rtol=0.5)\n"
        self.assert_quiet(old, new)

    def test_new_assertion_beside_a_tight_one(self):
        old = "def test_a():\n    check_close(f(), y, rtol=1e-12)\n"
        new = "def test_a():\n    check_close(g(), z, rtol=1e-2)\n    check_close(f(), y, rtol=1e-12)\n"
        self.assert_quiet(old, new)

    def test_finite_difference_step_is_not_a_tolerance(self):
        template = "eps = {}\n\ndef test_a():\n    grad = (f(x + eps) - f(x)) / eps\n    assert grad > 0\n"
        self.assert_quiet(template.format("1e-8"), template.format("1e-5"))

    def test_ordinary_constant(self):
        self.assert_quiet("N_SAMPLES = 100\n", "N_SAMPLES = 1000\n")

    def test_timedelta_is_not_a_tolerance(self):
        self.assert_quiet("x = timedelta(delta=1)\n", "x = timedelta(delta=5)\n")

    def test_moved_lines_and_reformatting(self):
        old = "def test_a():\n    check_close(f(), y, rtol=1e-12)\n"
        new = "import os\n\n\ndef test_a():\n    check_close(\n        f(), y,\n        rtol=1e-12,\n    )\n"
        self.assert_quiet(old, new)

    def test_library_constant_that_is_not_a_tolerance(self):
        self.assert_quiet("eps = 1e-8\n", "eps = 1e-5\n", in_tests=False, path="pkg/a.py")


if __name__ == "__main__":
    unittest.main()
