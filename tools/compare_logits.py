#!/usr/bin/env python3
"""Compares marrow's logits against HuggingFace, position by position.

This is the check that catches the errors nothing else does. A transposed
weight, a wrong grouped-query head mapping, a rope convention mismatch, an
off-by-one in the KV cache -- every one of those still produces fluent text,
and only a numerical comparison against a reference says otherwise.

On dtype: the safetensors release is bfloat16 while the GGUF is float16.
float16 carries 10 mantissa bits to bfloat16's 7, so the conversion is exact
for values in range, and loading the reference at float16 gives byte-identical
weights to the ones marrow reads. The reference then runs in float32, as
marrow does, so the only differences left are the order of operations.

    ./tools/compare_logits.py [--prompt TEXT]
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "marrow")
MODELS = os.path.join(ROOT, "models")
GGUF = os.path.join(MODELS, "Llama-3.2-1B-Instruct-F16.gguf")

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a land far away,",
    "1 + 1 = 2, 2 + 2 = 4, 3 + 3 =",
    "Q: What is the speed of light?\nA:",
    "naïve café 日本語 🙂",
]


def reference(prompts):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELS)
    # float16 to match the GGUF exactly, then float32 to match marrow's math.
    net = AutoModelForCausalLM.from_pretrained(
        MODELS, dtype=torch.float16).float().eval()

    out = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids
        with torch.no_grad():
            logits = net(ids).logits[0].numpy()
        out.append((ids[0].tolist(), logits))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", action="append")
    args = ap.parse_args()
    prompts = args.prompt or PROMPTS

    if not os.path.exists(BIN):
        sys.exit("build/marrow missing -- run make first")

    ref = reference(prompts)
    worst_cos, worst_abs, bad = 1.0, 0.0, 0

    for p, (ids, want) in zip(prompts, ref):
        path = os.path.join(ROOT, "build", "logits.f32")
        subprocess.run([BIN, "logits", GGUF, p, path],
                       capture_output=True, check=True)
        got = np.fromfile(path, dtype=np.float32)

        if got.size % want.shape[1]:
            sys.exit("logit file is not a whole number of rows")
        got = got.reshape(-1, want.shape[1])

        if got.shape != want.shape:
            print("shape differs on %r: marrow %s, reference %s"
                  % (p, got.shape, want.shape))
            bad += 1
            continue

        for t in range(got.shape[0]):
            a, b = got[t].astype(np.float64), want[t].astype(np.float64)
            cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            mx = float(np.abs(a - b).max())
            worst_cos = min(worst_cos, cos)
            worst_abs = max(worst_abs, mx)

        same_top = int(got.argmax(1)[-1]) == int(want.argmax(1)[-1])
        cos = float(got[-1].astype(np.float64) @ want[-1].astype(np.float64)
                    / (np.linalg.norm(got[-1]) * np.linalg.norm(want[-1])))
        print("  %-42s %d tok  cos %.8f  top1 %s"
              % (repr(p)[:42], got.shape[0], cos, "same" if same_top else "DIFFERS"))
        if not same_top:
            bad += 1

    print()
    print("worst cosine over all positions : %.8f  (gate > 0.9999)" % worst_cos)
    print("worst absolute difference       : %.6f  (gate < 1e-3)" % worst_abs)

    ok = worst_cos > 0.9999 and worst_abs < 1e-3 and bad == 0
    print("result                          : %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
