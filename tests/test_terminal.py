import unittest
from types import SimpleNamespace

from provider_setup import describe_error


class ProviderErrorTests(unittest.TestCase):
    def test_openai_model_not_found_is_ambiguous(self):
        error = SimpleNamespace(
            status_code=404,
            body={"code": "model_not_found", "message": "It does not exist or you do not have access"},
        )
        self.assertIn("cannot distinguish", describe_error(error)[0])

    def test_google_invalid_key_can_be_http_400(self):
        error = SimpleNamespace(
            code=400,
            details={"error": {"status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}},
        )
        self.assertEqual(describe_error(error)[1], "key")

    def test_provider_reports_wrong_role(self):
        error = SimpleNamespace(
            status_code=400,
            body={"message": "This is not a chat model"},
        )
        self.assertIn("cannot perform", describe_error(error)[0])

    def test_provider_reports_model_access(self):
        error = SimpleNamespace(
            status_code=403,
            body={"message": "You do not have access to the specified model"},
        )
        self.assertIn("lacks access", describe_error(error)[0])

    def test_provider_reports_unknown_model(self):
        error = SimpleNamespace(
            status_code=404,
            body={"message": "Unknown model"},
        )
        self.assertIn("unknown or invalid", describe_error(error)[0])
