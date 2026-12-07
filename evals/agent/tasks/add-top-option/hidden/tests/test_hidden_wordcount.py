import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from wordcount import main

TEXT = "the cat sat on the mat a cat a hat the end"


class TopTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "t.txt"
        self.path.write_text(TEXT, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *args):
        out = io.StringIO()
        main([str(self.path), *args], out=out)
        return out.getvalue()

    def test_top_three(self):
        self.assertEqual(self.run_main("--top", "3"), "12\nthe 3\na 2\ncat 2\n")

    def test_top_more_than_words(self):
        lines = self.run_main("--top", "50").splitlines()
        self.assertEqual(lines[0], "12")
        self.assertEqual(len(lines), 1 + 8)

    def test_without_top(self):
        self.assertEqual(self.run_main(), "12\n")

    def test_invalid_top(self):
        for value in ("0", "-1", "x"):
            with self.subTest(value=value):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        self.run_main("--top", value)


if __name__ == "__main__":
    unittest.main()
