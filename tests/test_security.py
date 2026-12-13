from __future__ import annotations

import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from verify_archive import verify_archive  # noqa: E402


class ArchiveSecurityTests(unittest.TestCase):
    def _archive_with_name(self, name: str) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "sample.tgz"
        payload = b"safe payload"
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        with tarfile.open(path, "w:gz") as archive:
            archive.addfile(info, io.BytesIO(payload))
        return path

    def test_safe_archive_is_accepted(self) -> None:
        path = self._archive_with_name("flower_photos/daisy/sample.jpg")
        self.assertEqual(verify_archive(path), 1)

    def test_parent_traversal_is_rejected(self) -> None:
        path = self._archive_with_name("../escape.txt")
        with self.assertRaises(ValueError):
            verify_archive(path)

    def test_absolute_path_is_rejected(self) -> None:
        path = self._archive_with_name("/tmp/escape.txt")
        with self.assertRaises(ValueError):
            verify_archive(path)


if __name__ == "__main__":
    unittest.main()
