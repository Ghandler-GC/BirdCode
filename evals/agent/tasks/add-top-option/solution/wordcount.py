"""Count the words in a text file."""

import argparse
import re
import sys
from collections import Counter


def count_words(text):
    return Counter(re.findall(r"[a-z']+", text.lower()))


def _positive(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {value}") from None
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None, out=None):
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="wordcount")
    parser.add_argument("path")
    parser.add_argument("--top", type=_positive, metavar="N")
    args = parser.parse_args(argv)
    with open(args.path, encoding="utf-8") as handle:
        counts = count_words(handle.read())
    print(sum(counts.values()), file=out)
    if args.top:
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        for word, count in ranked[: args.top]:
            print(f"{word} {count}", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
