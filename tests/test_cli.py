import unittest

from market_forecast_audit.cli import _runtime_versions


class RuntimeMetadataTests(unittest.TestCase):
    def test_runtime_versions_record_python_and_installed_core_packages(self):
        versions = _runtime_versions()

        self.assertTrue(versions["python"].startswith("3."))
        self.assertIn("numpy", versions)


if __name__ == "__main__":
    unittest.main()
