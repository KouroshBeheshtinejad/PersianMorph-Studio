import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.import_transformer_artifact import safe_extract, validate_artifact


class TransformerImportTests(unittest.TestCase):
    def test_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "unsafe.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../escape.txt", "no")
            with zipfile.ZipFile(archive_path) as archive:
                with self.assertRaisesRegex(ValueError, "Unsafe archive member"):
                    safe_extract(archive, root / "extract")

    def test_rejects_incomplete_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "incomplete.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("config.json", "{}")
            with zipfile.ZipFile(archive_path) as archive:
                with self.assertRaisesRegex(ValueError, "missing required files"):
                    validate_artifact(archive, root)


if __name__ == "__main__":
    unittest.main()
