import json
import tempfile
import unittest
from pathlib import Path

from app import settings
from app.main import describe


class JsonSettingsTest(unittest.TestCase):
    def test_files(self):
        self.assertFalse(Path("settings.ini").exists())
        data = json.loads(Path("settings.json").read_text(encoding="utf-8"))
        self.assertEqual(data, {"server": {"host": "127.0.0.1", "port": 8080}, "debug": False})

    def test_load(self):
        loaded = settings.load()
        self.assertEqual((loaded.host, loaded.port, loaded.debug), ("127.0.0.1", 8080, False))
        self.assertEqual(describe(), "127.0.0.1:8080 (production)")

    def test_types_are_checked(self):
        for bad in (
            {"server": {"host": "h", "port": "80"}, "debug": False},
            {"server": {"host": "h", "port": 80}, "debug": "no"},
        ):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "s.json"
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    settings.load(str(path))

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            settings.load("nope.json")


if __name__ == "__main__":
    unittest.main()
