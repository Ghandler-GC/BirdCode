import io
import tempfile
import unittest
from pathlib import Path

from wordcount import main


class TotalTest(unittest.TestCase):
    def test_total(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.txt"
            path.write_text("The cat and the hat", encoding="utf-8")
            out = io.StringIO()
            main([str(path)], out=out)
            self.assertEqual(out.getvalue(), "5\n")


if __name__ == "__main__":
    unittest.main()
