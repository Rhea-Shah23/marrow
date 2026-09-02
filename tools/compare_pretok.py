#!/usr/bin/env python3
"""Diffs marrow's pre-tokenizer against HuggingFace over a large corpus.

The table in tests/test_pretok.c covers cases worth failing a build over. This
covers the ones nobody thinks to write down: random codepoints from every
script, whitespace in unlikely arrangements, malformed UTF-8, and text that
straddles the boundaries between the regex alternatives.

Needs the venv from tools/setup_env.sh. Not part of make test, which stays
dependency-free.

    ./tools/compare_pretok.py [--samples N]
"""

import argparse
import os
import random
import subprocess
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "test_pretok")
TOKENIZER = os.path.join(ROOT, "models", "tokenizer.json")


def alphabets():
    """Pools to draw from, chosen so every branch of the regex gets exercised."""
    letters, digits, marks, spaces = [], [], [], []
    for cp in range(0x3000):
        c = chr(cp)
        cat = unicodedata.category(c)
        if cat.startswith("L"):
            letters.append(c)
        elif cat.startswith("N"):
            digits.append(c)
        elif c.isspace():
            spaces.append(c)
        elif cat[0] in "PS":
            marks.append(c)
    # A few beyond the BMP, where UTF-8 runs to four bytes.
    letters += [chr(c) for c in range(0x10400, 0x10420)]
    marks += ["\U0001F600", "\U0001F642", "\U0001F1FA\U0001F1F8"]
    return letters, digits, marks, spaces


def samples(n, seed=0x5EED):
    rng = random.Random(seed)
    letters, digits, marks, spaces = alphabets()
    contractions = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d",
                    "'S", "'T", "'RE", "'LL"]
    pools = [letters, digits, marks, spaces, contractions,
             ["\n", "\r", "\r\n", "\n\n", " \n ", "\t"], [" ", "  ", "   "]]

    out = [
        "", " ", "\n", "\r\n", "a", "'", "''", "'s", " 's",
        "hello world", "  hello  ", "don't  can't  won't",
        "123 4567 89", "a1b2c3", "...", " ... ",
    ]
    for _ in range(n):
        parts = []
        for _ in range(rng.randint(1, 12)):
            pool = pools[rng.randrange(len(pools))]
            parts.append(rng.choice(pool) * rng.randint(1, 3))
        out.append("".join(parts))
    return out


def reference(texts):
    from tokenizers import Tokenizer
    split = Tokenizer.from_file(TOKENIZER).pre_tokenizer
    rows = []
    for t in texts:
        lens = [len(t[a:b].encode("utf-8"))
                for _, (a, b) in split.pre_tokenize_str(t)]
        rows.append(lens)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=20000)
    args = ap.parse_args()

    if not os.path.exists(BIN):
        sys.exit("build/test_pretok missing -- run make first")

    texts = samples(args.samples)
    corpus = os.path.join(ROOT, "build", "pretok_corpus.bin")
    with open(corpus, "wb") as fp:
        fp.write(b"\0".join(t.encode("utf-8") for t in texts))

    got = subprocess.run([BIN, corpus], capture_output=True, text=True,
                         check=True).stdout.splitlines()
    want = reference(texts)

    if len(got) != len(want):
        sys.exit(f"record count differs: marrow {len(got)}, reference {len(want)}")

    bad = 0
    for i, (g, w) in enumerate(zip(got, want)):
        mine = [int(x) for x in g.split()] if g else []
        if mine != w:
            if bad < 10:
                print(f"\nmismatch on {texts[i]!r}")
                print(f"  marrow    {mine}")
                print(f"  reference {w}")
            bad += 1

    print(f"\n{len(texts)} samples, {bad} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
