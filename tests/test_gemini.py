import os, unittest
from unittest import mock
from truthguard_ml import gemini_client as gc


class GeminiClientTests(unittest.TestCase):
    def test_missing_key_is_a_clear_error(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            self.assertFalse(gc.is_configured())
            with self.assertRaises(gc.GeminiError) as cm:
                gc.generate("hi")
            self.assertEqual(cm.exception.kind, "missing_key")

    def test_model_is_configurable(self):
        with mock.patch.dict(os.environ, {"GEMINI_MODEL": "my-model"}):
            self.assertEqual(gc.model_name(), "my-model")
        with mock.patch.dict(os.environ, {"GEMINI_MODEL": ""}):
            self.assertEqual(gc.model_name(), gc.DEFAULT_MODEL)

    def test_error_translation_hides_details(self):
        class E(Exception):
            code, message = 429, "quota"
        self.assertEqual(gc._translate(E()).kind, "rate_limited")
        E.code = 503
        self.assertEqual(gc._translate(E()).kind, "unavailable")


if __name__ == "__main__":
    unittest.main()
