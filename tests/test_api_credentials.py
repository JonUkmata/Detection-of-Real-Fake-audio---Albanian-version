from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.api_credentials import CredentialError, require_api_key


class ApiCredentialsTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict("os.environ", clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.env_file = Path(temporary.name) / ".env"

    def gemini_key(self):
        return require_api_key("GEMINI_API_KEY", "GOOGLE_API_KEY", env_file=self.env_file)

    def test_process_values_override_the_file_and_keep_alias_order(self):
        self.env_file.write_text("GEMINI_API_KEY=fixture-local\n", encoding="utf-8")
        with patch.dict("os.environ", {"GOOGLE_API_KEY": "fixture-process-alias"}):
            self.assertEqual(self.gemini_key(), "fixture-process-alias")
            with patch.dict("os.environ", {"GEMINI_API_KEY": "fixture-process-primary"}):
                self.assertEqual(self.gemini_key(), "fixture-process-primary")

    def test_utf8_file_works_with_blanks_aliases_and_quoted_values(self):
        self.env_file.write_text(
            'GEMINI_API_KEY= # optional\nexport GOOGLE_API_KEY="fixture#alias" # keep the hash\n'
            "HF_TOKEN=fixture-hf\n",
            encoding="utf-8-sig",
        )
        with patch.dict("os.environ", {"GEMINI_API_KEY": "  "}):
            self.assertEqual(self.gemini_key(), "fixture#alias")
        self.assertEqual(require_api_key("HF_TOKEN", env_file=self.env_file), "fixture-hf")

    def test_missing_error_identifies_the_preferred_variable(self):
        with self.assertRaisesRegex(CredentialError, r"^Missing environment variable: GEMINI_API_KEY$"):
            self.gemini_key()

    def test_malformed_value_is_omitted_from_the_error(self):
        self.env_file.write_text('GEMINI_API_KEY="fixture-value\n', encoding="utf-8")
        with self.assertRaisesRegex(CredentialError, r"^Invalid \.env value for GEMINI_API_KEY\.$"):
            self.gemini_key()


if __name__ == "__main__":
    unittest.main()
