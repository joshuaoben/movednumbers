import unittest

from tests.support import compare, summary


class SharedSettings(unittest.TestCase):
    def test_a_named_dictionary_is_read(self):
        found = compare(
            """
            def test_fit():
                assert_allclose(fit(), 2.5, rtol=1e-10)
            """,
            """
            def test_fit():
                tol = {"rtol": 1e-5, "atol": 1e-5}
                assert_allclose(fit(), 2.5, **tol)
            """,
        )
        self.assertEqual([f.direction for f in found if f.kind == "tolerance"], ["looser"])
        self.assertIn("rtol=1e-5", found[0].new.replace("1e-05", "1e-5"))
        self.assertNotIn("default", found[0].new)

    def test_dict_call_and_literal_are_read(self):
        for given in ("**dict(rtol=1e-3)", "**{'rtol': 1e-3}"):
            found = compare(
                "def test_a():\n    assert_allclose(f(), 2.5, rtol=1e-6)\n",
                f"def test_a():\n    assert_allclose(f(), 2.5, {given})\n",
            )
            self.assertEqual(summary(found), [("tolerance", "looser")])

    def test_the_same_tolerance_moved_into_a_dictionary_is_quiet(self):
        found = compare(
            "def test_a():\n    assert_allclose(f(), 2.5, rtol=1e-6)\n",
            "def test_a():\n    tol = {'rtol': 1e-6}\n    assert_allclose(f(), 2.5, **tol)\n",
        )
        self.assertEqual(found, [])

    def test_settings_from_elsewhere_are_reported_as_unknown(self):
        found = compare(
            "def test_a():\n    assert_allclose(f(), 2.5, rtol=1e-6)\n",
            "def test_a(opts):\n    assert_allclose(f(), 2.5, **opts)\n",
        )
        self.assertEqual(summary(found), [("tolerance", "unknown")])
        self.assertIn("**opts", found[0].new)

    def test_a_name_is_shown_with_its_number(self):
        found = compare(
            "def test_a():\n    assert_allclose(f(), 2.5, rtol=1e-13)\n",
            "def test_a():\n    rtol = 1e-6\n    assert_allclose(f(), 2.5, rtol=rtol)\n",
        )
        self.assertIn("rtol (1e-06)", " ".join(f.new for f in found))


class ImportGuards(unittest.TestCase):
    def test_a_guard_the_file_already_had_is_quiet(self):
        found = compare(
            """
            tf = pytest.importorskip("skimage.transform")
            def test_a():
                assert f() == 2
            """,
            """
            def test_a():
                tf = pytest.importorskip("skimage.transform")
                assert f() == 2
            """,
        )
        self.assertEqual(found, [])

    def test_a_guard_for_another_module_is_reported(self):
        found = compare(
            """
            tf = pytest.importorskip("skimage.transform")
            def test_a():
                assert f() == 2
            """,
            """
            def test_a():
                tf = pytest.importorskip("scipy")
                assert f() == 2
            """,
        )
        self.assertEqual([f.kind for f in found], ["skip"])


if __name__ == "__main__":
    unittest.main()
