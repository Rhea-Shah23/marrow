#!/usr/bin/env python3
"""Diffs marrow's tokenizer against HuggingFace over a large corpus.

A tokenizer that is subtly wrong still produces fluent-looking output, and the
mismatch surfaces much later as a perplexity number that is slightly off for no
visible reason. So this compares whole id sequences, and requires exact
equality rather than a similarity score.

Reuses the corpus generator from compare_pretok.py, and adds prose, since the
random samples are deliberately hostile and real text exercises the common
merges that hostile input never reaches.

    ./tools/compare_tokenizer.py [--samples N]
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_pretok import samples as random_samples

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "marrow")
MODEL = os.path.join(ROOT, "models", "Llama-3.2-1B-Instruct-F16.gguf")
TOKENIZER = os.path.join(ROOT, "models", "tokenizer.json")

PROSE = [
    "The quick brown fox jumps over the lazy dog.",
    "It was the best of times, it was the worst of times.",
    "def tokenize(text: str) -> list[int]:\n    return [ord(c) for c in text]",
    "SELECT * FROM users WHERE id = 42 AND name LIKE '%smith%';",
    "$ git commit -m 'fix: handle empty input'\n[main 1a2b3c4] fix",
    "Meeting at 3:30pm on 2024-01-15, room B-207.",
    "https://example.com/path?query=value&other=1#fragment",
    "He said \"don't\" and she said \"won't\" and they said \"can't\".",
    "1, 10, 100, 1000, 10000, 100000, 1000000",
    "naïve café résumé Zürich",
    "日本語のテキストです。これはテストです。",
    "Здравствуйте, как дела?",
    "مرحبا بالعالم",
    "🙂🙃😀 emoji sequences 👨‍👩‍👧‍👦 with ZWJ",
    "a" * 200,
    "word " * 100,
    "\n\n\n\n",
    "    indented\n        more\n    less",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=20000)
    args = ap.parse_args()

    for path in (BIN, MODEL, TOKENIZER):
        if not os.path.exists(path):
            sys.exit("missing %s" % path)

    texts = PROSE + random_samples(args.samples)
    # marrow reads NUL-separated records, so a text containing NUL cannot be
    # round-tripped through the harness. None of the generators produce one.
    texts = [t for t in texts if "\0" not in t]

    corpus = os.path.join(ROOT, "build", "tokenizer_corpus.bin")
    with open(corpus, "wb") as fp:
        fp.write(b"\0".join(t.encode("utf-8") for t in texts))

    got = subprocess.run([BIN, "tokenize", MODEL, "--file", corpus],
                         capture_output=True, text=True, check=True).stdout.splitlines()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    want = [tok.encode(t, add_special_tokens=False).ids for t in texts]

    if len(got) != len(want):
        sys.exit("record count differs: marrow %d, reference %d" % (len(got), len(want)))

    bad = 0
    for i, (g, w) in enumerate(zip(got, want)):
        mine = [int(x) for x in g.split()] if g else []
        if mine != w:
            if bad < 8:
                print("\nmismatch on %r" % texts[i])
                print("  marrow    %s" % mine[:24])
                print("  reference %s" % w[:24])
            bad += 1

    total = sum(len(w) for w in want)
    print("\n%d samples, %d tokens, %d mismatches" % (len(texts), total, bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
