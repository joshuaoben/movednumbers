"""Changes that make a test stricter, or say the same thing another way, stay quiet."""

import unittest

from tests.support import compare, summary


def test_with(body, decorator=""):
    return f"{decorator}\ndef test_a():\n    {body}\n"


class MoreDigits(unittest.TestCase):
    def test_same_answer_with_more_digits(self):
        old = test_with("assert_allclose(1383.28, f(), atol=1e-2)")
        new = test_with("assert_allclose(1383.2828269179892, f(), atol=1e-6)")
        self.assertEqual(compare(old, new), [])

    def test_a_short_answer_that_moves_is_reported(self):
        old = test_with("assert_allclose(f(), 3.14, rtol=1e-3)")
        new = test_with("assert_allclose(f(), 3.1449, rtol=1e-3)")
        self.assertEqual(summary(compare(old, new)), [("expected-value", "changed")])

    def test_a_flipped_sign_is_reported(self):
        old = test_with("assert_allclose(f(), 1383.28)")
        new = test_with("assert_allclose(f(), -1383.2828)")
        self.assertEqual(summary(compare(old, new)), [("expected-value", "changed")])


class SelfComparison(unittest.TestCase):
    def test_check_of_a_value_against_itself_becomes_real(self):
        old = test_with("assert_allclose(sim.state, sim.state)")
        new = test_with("assert_allclose(sim.state, res.smoothed, atol=1e-10)")
        self.assertEqual(compare(old, new), [])


class NarrowerSkips(unittest.TestCase):
    def pair(self, old, new):
        return summary(compare(test_with("f()", old), test_with("f()", new)))

    def test_an_added_condition_switches_the_test_back_on(self):
        self.assertEqual(self.pair("@pytest.mark.xfail(reason='broken here')",
                                   "@pytest.mark.xfail(not NEW, reason='broken here')"), [])
        self.assertEqual(self.pair("@pytest.mark.skipif(ARM, reason='broken here')",
                                   "@pytest.mark.skipif(ARM and OLD, reason='broken here')"), [])

    def test_a_wider_condition_is_reported(self):
        for old, new in (
            ("@pytest.mark.skipif(ARM, reason='broken here')",
             "@pytest.mark.skipif(ARM or OLD, reason='broken here')"),
            ("@pytest.mark.xfail(ARM, reason='broken here')",
             "@pytest.mark.xfail(reason='broken here')"),
        ):
            with self.subTest(new=new):
                self.assertEqual(self.pair(old, new), [("skip", "unknown")])

    def test_expected_failure_turned_into_a_skip_is_reported(self):
        self.assertEqual(self.pair("@pytest.mark.xfail(reason='broken here')",
                                   "@pytest.mark.skipif(ARM, reason='broken here')"),
                         [("skip", "unknown")])

    def test_only_the_spelling_of_a_skip_changed(self):
        old = test_with("pytest.skip('not for surfaces')")
        new = test_with("pass", "@pytest.mark.skip(reason='not for surfaces')")
        self.assertEqual(compare(old, new), [])

    def test_a_skip_that_came_after_a_check_is_reported(self):
        old = "def test_a():\n    assert f() == 2.5\n    pytest.skip('rest is slow')\n"
        new = test_with("pass", "@pytest.mark.skip(reason='rest is slow')")
        self.assertEqual(summary(compare(old, new)), [("skip", "unknown")])


class OptimizerSettings(unittest.TestCase):
    def test_when_an_optimizer_stops_is_not_a_limit_on_the_result(self):
        old = test_with("kwds = {'method': 'bfgs', 'gtol': 1e-7}\n    f(**kwds)")
        new = test_with("kwds = {'method': 'bfgs', 'gtol': 1e-6}\n    f(**kwds)")
        self.assertEqual(compare(old, new), [])

    def test_the_same_name_used_in_a_check_is_reported(self):
        old = test_with("gtol = 1e-7\n    assert_allclose(f(), 1.5, rtol=gtol)")
        new = test_with("gtol = 1e-6\n    assert_allclose(f(), 1.5, rtol=gtol)")
        self.assertEqual(summary(compare(old, new)), [("tolerance-constant", "looser")])


if __name__ == "__main__":
    unittest.main()
