"""Count the words in a text file."""

import argparse
import re
import sys
from collections import Counter


def count_words(text):
    return Counter(re.findall(r"[a-z']+", text.lower()))


def main(argv=None, out=None):
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="wordcount")
    parser.add_argument("path")
    args = parser.parse_args(argv)
    with open(args.path, encoding="utf-8") as handle:
        counts = count_words(handle.read())
    print(sum(counts.values()), file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
