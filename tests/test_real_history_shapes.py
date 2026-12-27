"""Shapes of ordinary maintenance commits, which must stay quiet or keep firing."""

import unittest

from tests.support import compare, summary


def module(*blocks):
    return "\n".join(blocks) + "\n"


def function(name, *lines):
    return f"def {name}():\n" + "".join(f"    {line}\n" for line in lines)


class ArrayLibraryPorts(unittest.TestCase):
    """Moving a test from ``np`` to ``xp`` changes spelling and no answer."""

    def assert_quiet(self, old, new):
        self.assertEqual(compare(old, new), [])

    def test_same_name_in_another_function_is_not_a_tolerance(self):
        judge = function("test_a", "x = 1.0", "assert error(f()) < x")
        self.assert_quiet(
            module(judge, function("test_b", "x = np.zeros(16)", "f(x)")),
            module(judge, function("test_b", "x = xp.zeros(8)", "f(x)")),
        )

    def test_data_that_scales_a_tolerance_is_not_one(self):
        check = "assert_allclose(f(c), g(), atol=1e-12 * norm(c))"
        self.assert_quiet(
            function("test_a", "c = np.array([1, 2, 3])", check),
            function("test_a", "c = xp.asarray([4, 5, 6])", check),
        )

    def test_input_is_not_an_expected_answer(self):
        self.assert_quiet(
            function("test_a", "z = np.array([0, 1])", "assert_allclose(f(z), z)"),
            function("test_a", "z = xp.asarray([0, 2])", "assert_allclose(f(z), z)"),
        )

    def test_epsilon_through_another_array_module(self):
        self.assert_quiet(
            function("test_a", "rtol = np.finfo(dtype).eps**0.75", "assert_allclose(f(), g(), rtol=rtol)"),
            function("test_a", "rtol = xp.finfo(dtype).eps**0.75", "assert_allclose(f(), g(), rtol=rtol)"),
        )

    def test_infinity_through_another_array_module(self):
        self.assert_quiet(
            function("test_a", "assert_allclose(f(), g(), atol=np.inf)"),
            function("test_a", "assert_allclose(f(), g(), atol=xp.inf)"),
        )

    def test_added_flag_in_a_computed_tolerance(self):
        self.assert_quiet(
            function("test_a", "tol = max(tol, tol * norm(m, 1))", "assert_allclose(f(), g(), atol=tol)"),
            function("test_a", "tol = max(tol, tol * norm(m, 1, check=False))",
                     "assert_allclose(f(), g(), atol=tol)"),
        )

    def test_zeros_written_another_way(self):
        self.assert_quiet(
            function("test_a", "assert_almost_equal(f(), [0.0, 0.0])"),
            function("test_a", "assert_almost_equal(f(), xp.zeros_like(x0))"),
        )

    def test_literal_wrapped_through_a_name(self):
        self.assert_quiet(
            function("test_a", "assert_allclose(f(), [0.1, 1.0])"),
            function("test_a", "maxes = [0.1, 1.0]", "assert_allclose(f(), xp.asarray(maxes, dtype=d))"),
        )

    def test_value_that_cannot_be_seen(self):
        self.assert_quiet(
            function("test_a", "assert_allclose(f(), [0.1, 1.0])"),
            "def test_a(maxes):\n    assert_allclose(f(), xp.asarray(maxes))\n",
        )

    def test_answer_held_in_a_conditional(self):
        self.assert_quiet(
            function("test_a", "assert_equal(f(), [0.1, 1])"),
            function("test_a", "maxes = [0.1, 1] if d == 0 else [1, 0.1]",
                     "assert_equal(f(), xp.asarray(maxes))"),
        )

    def test_answer_written_as_a_fill(self):
        self.assert_quiet(
            function("test_a", "assert_allclose(f(), [0.5, 0.5])"),
            function("test_a", "weight = 0.5", "assert_allclose(f(), xp.full_like(z, weight))"),
        )

    def test_count_used_as_a_limit_and_indexed_another_way(self):
        check = "assert count(abs(g())) < n"
        self.assert_quiet(
            function("test_a", "n = np.sum(np.abs(r) < 1e-14)", check),
            function("test_a", "n = xp.nonzero(xp.abs(r) < 1e-14)[0].shape[0]", check),
        )

    def test_computed_from_a_variable_was_never_written_out(self):
        self.assert_quiet(
            function("test_a", "assert_equal(f(), peaks - 1)"),
            function("test_a", "assert_equal(f(), other - 1)"),
        )


class Rewrites(unittest.TestCase):
    def test_new_inputs_with_a_different_shape_of_answer(self):
        self.assertEqual(
            compare(
                function("test_a", "r = f(3)", "assert_equal(r, [1, 2, 3])"),
                function("test_a", "r = f(5)", "assert_equal(r, [1, 2, 3, 4, 5])"),
            ),
            [],
        )

    def test_same_inputs_with_a_different_shape_of_answer(self):
        found = compare(
            function("test_a", "r = f(3)", "assert_equal(r, [1, 2, 3])"),
            function("test_a", "r = f(3)", "assert_equal(r, [1, 2])"),
        )
        self.assertEqual(summary(found), [("expected-value", "changed")])


class SkipMessages(unittest.TestCase):
    def test_reason_moved_to_a_keyword(self):
        self.assertEqual(
            compare(
                "@pytest.mark.skip('N/A')\ndef test_a():\n    pass\n",
                "@pytest.mark.skip(reason='N/A')\ndef test_a():\n    pass\n",
            ),
            [],
        )

    def test_one_word_skipif_message(self):
        self.assertEqual(
            compare(
                "@unittest.skipIf(WINDOWS, 'flaky')\ndef test_a():\n    pass\n",
                "@unittest.skipIf(WINDOWS, 'slow')\ndef test_a():\n    pass\n",
            ),
            [],
        )


class FoundByHandCheck(unittest.TestCase):
    """Shapes a hand check of real commits showed to be judged wrongly."""

    def found(self, old, new):
        return summary(compare(old, new))

    def test_skip_added_beside_others_reports_only_the_new_one(self):
        def body(*extra):
            return module("def helper(f):", *extra,
                          "    if f == 'a':", "        pytest.skip('one')",
                          "    if f == 'b':", "        pytest.skip('two')")

        found = compare(body(), body("    if f == 'c':", "        pytest.skip('three')"))
        self.assertEqual([f.new for f in found], ["pytest.skip('three')"])

    def test_decorator_replaced_by_a_call_is_not_newly_skipped(self):
        old = module("@pytest.mark.skipif(not HAS, reason='needs mpl')", function("test_a", "f()"))
        new = module(function("test_a", "pytest.importorskip('matplotlib')", "f()"))
        self.assertEqual(self.found(old, new), [("skip", "unknown")])

    def test_window_that_moves_is_changed_not_looser(self):
        old = module(function("test_a", "assert 10 < size() < 20"))
        new = module(function("test_a", "assert 15 < size() < 25"))
        self.assertEqual(self.found(old, new), [("bound", "changed")])

    def test_answer_moved_into_a_name_that_is_then_converted(self):
        old = module(function("test_a", "assert f() == (1.0, 0.0)"))
        new = module(function("test_a", "expected = (1.0, 0.0)", "if unit:",
                              "    expected = tuple(expected)", "assert f() == expected"))
        self.assertEqual(self.found(old, new), [])

    def test_square_root_written_as_a_power(self):
        old = module(function("test_a", "tol = np.sqrt(eps)", "assert_allclose(a, b, rtol=tol)"))
        new = module(function("test_a", "tol = eps ** 0.5", "assert_allclose(a, b, rtol=tol)"))
        self.assertEqual(self.found(old, new), [])

    def test_local_name_for_the_same_tolerance(self):
        old = module(function("test_a", "assert_allclose(a, b, rtol=opts['rtol'])"))
        new = module(function("test_a", "rtol = opts['rtol']", "assert_allclose(a, b, rtol=rtol)"))
        self.assertEqual(self.found(old, new), [])

    def test_absolute_tolerance_dropped_to_zero(self):
        old = module(function("test_a", "assert_allclose(a, b, atol=1e-12 * max(1.0, lam))"))
        new = module(function("test_a", "assert_allclose(a, b, atol=0)"))
        self.assertEqual(self.found(old, new), [])

    def test_tighter_default_written_as_a_fallback(self):
        old = module(function("test_a", "tol_override = {'atol': 1e-15}", "g(**tol_override)"))
        new = module(function("test_a",
                              "tol_override = {'atol': 0} if tol_override is None else tol_override",
                              "g(**tol_override)"))
        self.assertEqual(self.found(old, new), [])

    def test_changed_text_is_not_called_computed(self):
        old = module(function("test_a", "assert str(d) == 'G(a=2.0)'"))
        new = module(function("test_a", "assert str(d) == 'G(a=2)'"))
        found = compare(old, new)
        self.assertEqual(summary(found), [("expected-value", "changed")])
        self.assertIn("text", found[0].note)

    def test_cases_of_one_variable_pair_by_their_answer(self):
        old = """
        def test_a(x):
            s = run(x, "omit")
            assert_allclose(s, 0.3125)
        """
        new = """
        def test_a(x):
            s = run(x, "propagate")
            xp_assert_equal(s, 7.0)
            s = run(x, "omit")
            xp_assert_close(s, np.asarray(0.3125))
        """
        self.assertEqual(compare(old, new), [])

    def test_a_dropped_case_does_not_shift_the_other_answers(self):
        old = """
        def test_a():
            expected = [[123.0, 101.0]]
            check(f(1), expected)
            expected = [[22.0, 35.0]]
            expected = np.asarray(expected)
            check(f(2), expected)
        """
        new = """
        def test_a():
            expected = np.asarray([[22.0, 35.0]], dtype=dt)
            check(f(2), expected)
        """
        self.assertEqual(compare(old, new), [])

    def test_a_scalar_answer_written_out_with_full(self):
        old = "def test_a():\n    assert_allclose(f(), 5.4)\n"
        new = "def test_a():\n    assert_allclose(f(), np.full((3, 3), fill_value=5.4))\n"
        self.assertEqual(compare(old, new), [])

    def test_nose_skip_becoming_pytest_skip(self):
        old = "def check_it():\n    raise nose.SkipTest('no inputs')\n"
        new = "def check_it():\n    raise pytest.skip('no inputs')\n"
        self.assertEqual(compare(old, new), [])

    def test_order_of_one_replaced_by_machine_epsilon_is_tighter(self):
        old = "def test_a(dtype):\n    assert_allclose(a, b, rtol=1)\n"
        new = "def test_a(dtype):\n    assert_allclose(a, b, rtol=100 * np.finfo(dtype).eps)\n"
        self.assertEqual(compare(old, new), [])

    def test_if_else_folded_into_min(self):
        old = """
        def solve(glbtol):
            if glbtol < 1e-8:
                local_tol = glbtol
            else:
                local_tol = 1e-8
        """
        new = """
        def solve(glbtol):
            local_tol = min(1e-8, glbtol)
        """
        self.assertEqual(compare(old, new, in_tests=False, path="pkg/solve.py"), [])

if __name__ == "__main__":
    unittest.main()
