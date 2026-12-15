import unittest
from scripts.smoke_openai_compat_model import sanitized


class ProbeRedactionTests(unittest.TestCase):
    def test_provider_echoed_key_is_not_logged(self):
        self.assertEqual(sanitized("denied private-example-key", "private-example-key"), "denied [REDACTED]")
        self.assertEqual(sanitized("denied sk-example-only", "private-example-key"), "denied [REDACTED]")


if __name__ == "__main__":
    unittest.main()
