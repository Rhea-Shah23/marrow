# marrow

A dependency-free LLM inference engine for Apple Silicon that compiles its own ARM64 kernels at
runtime.

Producing a single token from a 3B-parameter model requires reading every weight in the model out
of RAM and doing two arithmetic operations with each one. At 4-bit precision that is 1.9 GB of
memory traffic per token. The arithmetic is trivial. The traffic is not.

So memory bandwidth, not compute, sets the speed limit:

```
tokens/sec  ≤  memory bandwidth ÷ model size
```

Nothing beats that bound — not a better algorithm, not more threads, not a faster inner loop. The
only honest way to describe an inference engine is by how close it gets to it.

marrow gets close. C11, linking nothing but libc, with the kernels that matter emitted as machine
code at load time and tuned by search on the machine that will run them.

## Goals

Three claims, each falsifiable, each measured on an M4:

**Reach 80% or more of the machine's memory bandwidth during decode.** Bandwidth is measured on the
hardware, not read off a spec sheet — Apple quotes a figure for the whole SoC that is shared with
the GPU, and the CPU cluster alone reaches meaningfully less. A naive implementation lands near
25%. The distance between those two numbers is the project.

**Beat hand-written NEON with generated code.** The kernel gets written twice: once by hand in
intrinsics, benchmarked to fix a number, and then again by a compiler that runs at model load time.
The generated version has to win on the same hardware at identical output.

**Match or beat `llama.cpp` at equal output quality.** Same model file, same quantization, and
perplexity reported alongside every speed figure.

## How results are reported

Committing to this in advance, because it is easy to be rigorous before there are numbers and hard
afterward.

- **Speed is a fraction of measured bandwidth**, never raw tok/s. A throughput figure means nothing
  without the ceiling it is measured against.
- **Every speed claim carries a perplexity number.** Quantization trades accuracy for bandwidth, so
  a speedup at unmeasured quality is not a result. Measured on wikitext-2 with the same file and
  chunk size `llama-perplexity` uses, so the comparison is exact rather than approximate.
- **Prefill and decode are never blended.** They are limited by different things — arithmetic and
  bandwidth respectively — and one averaged number hides the only interesting part.
- **Optimizations that failed are published with their numbers.** The hardware prefetcher likely
  makes software prefetch a no-op here. That belongs in the writeup as much as anything that
  worked.

## Scope

In: GGUF parsing, byte-level BPE, the Llama forward pass, Q8_0 and Q4_0 quantization, a threaded
decode path, an ARM64 JIT with an autotuner, and a prefill path.

Out: no GPU backend, since Metal is a different project with a different bottleneck. No serving
layer — batch size 1 throughout. Llama architecture only. No training or fine-tuning. No x86 and no
portability layer; the point is to fit one machine exactly.

The JIT compiles one narrow family of tensor kernels. It is not a language.

## Timeline

Ten phases. Each has an exit criterion it has to meet before the next begins — the full versions
are in [docs/SPEC.md](docs/SPEC.md).

| # | Phase | Exit criterion | Status |
|---|---|---|---|
| 1 | Loader, tokenizer, fp32 forward pass | Coherent text; logits match PyTorch | done |
| 2 | Measurement harness and roofline | Bandwidth measured; ceiling predicted in writing | done |
| 3 | Quantization, hand-written NEON kernel | Perplexity table; a number for the JIT to beat | done |
| 4 | Threading and memory | 70% of measured bandwidth | done |
| 5 | ARM64 assembler | Generated code runs; encoder verified instruction by instruction | done |
| 6 | JIT the decode kernel | Beats the hand-written baseline | ties (see report) |
| 7 | Kernel IR, schedules, autotuner | Search beats the hand-picked schedule | done |
| 8 | Prefill | Within 2× of llama.cpp; TTFT reported separately | done, llama.cpp unmeasured |
| 9 | Fusion pass and final optimization | 80% of measured bandwidth | partial: 72% Q4_0, 79–85% Q8_0/f16 |
| 10 | The writeup | Every number reproducible from a clean checkout | [docs/report.md](docs/report.md) |

## Progress

*Updated at each phase boundary.*

**Phase 1 — loader, tokenizer, fp32 forward pass.** Done.

marrow loads a GGUF file, tokenizes, runs the Llama forward pass in fp32 and generates text.

```
$ marrow run models/Llama-3.2-1B-Instruct-F16.gguf "The capital of France is" 12
The capital of France is Paris. The Eiffel Tower is located in Paris.
```

Everything is checked against a reference rather than inspected:

| What | Against | Result |
|---|---|---|
| Vocabulary | `tokenizer.json` | digest matches over all 128,256 tokens |
| Tokenizer | HuggingFace | 2,019,206 tokens, 0 mismatches |
| Detokenizer | itself | 100,034 records round-trip byte for byte |
| Pre-tokenizer | HuggingFace | 100,016 random samples, 0 mismatches |
| Unicode classes | Python `unicodedata` | digest matches over all 1,114,112 codepoints |
| Kernels | PyTorch | 5 of 5 within 1e-5 |
| **Logits** | **PyTorch** | **cosine 1.00000000, worst abs diff 8.7e-5** |

Two findings from this phase are worth recording, both of which produce fluent text and wrong
numbers when missed:

- Llama 3.2 scales its RoPE frequencies, but no GGUF publisher writes the scaling parameters as
  metadata. They precompute a per-dimension divisor and ship it as a tensor, `rope_freqs.weight`.
  Dividing by it reproduces HuggingFace's scaled frequencies to within float32 precision.
- The GGUF converter permutes `attn_q` and `attn_k` so that rotating *adjacent* pairs is
  equivalent to HuggingFace rotating *halves*. Within each head, `gguf_row[2k] = torch_row[k]` and
  `gguf_row[2k+1] = torch_row[k + head_dim/2]`, exact to zero differing elements. Using
  HuggingFace's convention on these weights gives plausible output and wrong logits.

The forward pass runs at about 0.6 s/token, which is expected and not yet interesting: it converts
an fp16 weight to float for every multiply-accumulate. Making it fast is the rest of the project,
and this implementation stays as the oracle those faster paths are checked against.

Next: the measurement harness. Phase 2 establishes the bandwidth ceiling every later number is
reported against, and writes down a predicted tok/s before any optimisation begins.

**Phases 2–10.** See [docs/report.md](docs/report.md) for all measurements. Headline: the CPU
reads 111 GB/s of the advertised ~120; Llama-3.2-3B-Q4_0 decodes at 40.5 tok/s (70% of that
ceiling), 1B Q4_0 at 104.5 tok/s, with generated kernels that tie (not beat) well-laid-out
hand-written NEON. Deliberately skipped: the llama.cpp comparison (`bench/run.sh llama` is
there if you want to run it) and perplexity on the full split (40-chunk subset reported). `make test` runs the correctness suite; `bench/run.sh full`
reproduces the numbers.

## Running

```sh
./tools/machine.sh          # hardware facts every performance target is a ratio against
./tools/fetch_model.sh      # weights, into models/ -- resumable, ~5 GB
./tools/setup_env.sh        # torch + transformers, used only by the differential tests
```

The Python environment is not a dependency of the engine. It exists so the C has a second opinion
to be checked against — logits against PyTorch, tokenizer output against HuggingFace — and never
appears on a build or benchmark path.

## Layout

```
src/            the engine
  kernels_ref.c   scalar reference. Slow, obvious, never optimized, always correct
  jit/            ARM64 assembler, kernel IR, autotuner
bench/          bandwidth measurement and the latency harness
tools/          setup, and the differential tests against PyTorch
docs/           SPEC.md, the plan. NOTES.md, the background needed to read the code
```

## License

MIT.
