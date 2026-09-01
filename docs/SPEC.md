# marrow — project specification

**A dependency-free LLM inference engine for Apple Silicon, with a JIT compiler that writes its own ARM64 kernels.**

Status: not started. This document is the complete build plan. Anyone — human or agent — should be able to read this top to bottom and start work at Week 1 without asking questions.

---

## 1. What we are building, in plain English

A single program, written in C with no libraries, that loads an open-weights language model (Llama 3.2, Qwen 2.5) off disk and generates text with it. That part alone is a known quantity — `llama.cpp` does it, and so do a hundred weekend projects.

The two things that make this project worth doing:

**1. It is a physics experiment, not a port.** Before writing an optimization, we calculate how fast the machine *could possibly* go, then measure how close we actually get, then explain the gap. Every performance claim is a percentage of a measured hardware ceiling, not a number floating in space.

**2. It writes its own kernels.** Instead of hand-writing the hot inner loops in NEON intrinsics and hoping the compiler does something sensible, we build a small compiler that emits raw ARM64 machine code at runtime — specialized to the exact model dimensions, tuned by search, executed from a page we mapped ourselves. Then we prove the generated code beats what we wrote by hand.

The finished artifact is a repo plus a written report. The report is the deliverable that matters most.

---

## 2. Why it is fast or slow: the one idea to understand first

Generating text with an LLM has two phases with completely different bottlenecks. Confusing them is the single most common mistake in this space, so internalize this before writing code.

### Phase 1 — Prefill (reading the prompt)

All prompt tokens go through the model at once. Every weight loaded from RAM gets used for many tokens' worth of arithmetic. These are matrix × matrix products. Lots of math per byte loaded.

**Bottleneck: arithmetic. The CPU's floating-point/integer throughput.**

### Phase 2 — Decode (writing each new token)

One token at a time. To produce a single token, the program must read **every weight in the model** out of RAM and do just two arithmetic operations with each one. These are matrix × vector products. Almost no math per byte loaded.

**Bottleneck: memory bandwidth. How fast RAM can feed the CPU.**

Which gives the equation this entire project orbits:

```
                       memory bandwidth the CPU can actually achieve (bytes/sec)
max tokens per second ≈ --------------------------------------------------------
                              size of the model in memory (bytes)
```

A concrete example: a model that occupies 4.6 GB, on a machine whose CPU can pull 130 GB/s from RAM, cannot exceed **~28 tokens/sec**. Not with better code, not with more threads, not with a smarter algorithm. The only ways past it are to shrink the model (quantization), get more bandwidth (different hardware), or do more work per byte loaded (batching, speculative decoding).

**Everything we do in decode is an attempt to reach that ceiling, not to beat it.** A naive implementation lands around 20–30% of it. Good implementations reach 80–90%. Closing that gap is the project.

---

## 3. Definition of done

The project succeeds when the README opens with a plot and a claim of this shape, and a script that reproduces both:

> **marrow** runs Llama-3.2-3B-Q4 at **N tok/s** on an [chip] — **P%** of the machine's measured CPU memory bandwidth. Autotuned JIT-generated kernels are **X% faster** than our hand-written NEON intrinsics and **Y% faster** than `llama.cpp` at matched output quality (perplexity A vs B on wikitext-2).

Three numbers, each meaningful:

- **P% of measured bandwidth** — proves we understand the hardware limit. Target ≥ 80%.
- **X% over hand-written** — proves the compiler earned its place. Target ≥ 5%; be honest if it's negative.
- **Y% over llama.cpp at matched perplexity** — proves it against a real baseline. Parity is a fine result; *matched perplexity* is non-negotiable.

A speed comparison at unequal output quality is not a comparison. Every reviewer who matters knows this.

---

## 4. Step 0 — characterize the machine before anything else

**Do this first. Fill in this table. Every target in this document depends on it.**

Run `tools/machine.sh`. On the development machine this gives:

| Quantity | Value |
|---|---|
| Chip | Apple M4 (base) |
| Performance cores | 4 |
| Efficiency cores | 6 |
| RAM | 16 GB |
| L1d per P-core / L2 per cluster | 128 KB / 16 MB |
| Cache line | 128 bytes |
| Page size | 16 KB |
| Advertised SoC bandwidth | ~120 GB/s |
| **Achievable CPU read bandwidth** | **measured in Week 2 by `bench/stream`** |
| `SDOT` (`FEAT_DotProd`) | yes |
| `SMMLA` (`FEAT_I8MM`) | yes |
| `SME` (`FEAT_SME`) | yes — M4 is the first Apple chip to expose it |

**The advertised number is not our ceiling.** Apple quotes total SoC bandwidth, shared between CPU, GPU, and Neural Engine. The CPU cluster on its own typically reaches only **55–70%** of it, and only with most performance cores active. The measured number from `bench/stream` is the real ceiling and the denominator in every percentage we report. Establishing this gap is itself a finding worth a paragraph in the report.

### Choosing a model to fit the machine

| RAM | Model | Approx. size at Q4 |
|---|---|---|
| 8 GB | Llama-3.2-1B | ~0.8 GB |
| 16 GB | Llama-3.2-3B | ~1.9 GB |
| 16 GB | Llama-3.1-8B | ~4.6 GB (works, tight) |
| 24 GB+ | Llama-3.1-8B at Q8 | ~8.5 GB |

On this machine: develop against **Llama-3.2-1B**, benchmark and report on **Llama-3.2-3B-Q4**. The 8B fits in 16 GB but leaves little room for page cache, which makes measurements noisy — a bad trade for a project whose whole point is clean numbers.

Against an advertised 120 GB/s, expect the CPU cluster to measure somewhere in the 60–90 GB/s range, putting the 3B ceiling near 30–45 tok/s. That is a guess and it gets replaced by a measurement in Week 2.

---

## 5. Non-goals

State these in the README. Crisp non-goals read as engineering judgment; sprawling half-features read as inexperience.

- **No GPU backend.** Metal/MPS is a different project with a different bottleneck.
- **No serving layer.** Batch size 1. No HTTP, no continuous batching, no paged scheduler.
- **One model family.** Llama-architecture only (Qwen 2.5 is close enough to support cheaply if desired).
- **No training, fine-tuning, or LoRA.**
- **No MoE, no vision, no multimodal.**
- **No Windows, no x86.** Apple Silicon, macOS, ARM64. Portability is not a goal and would dilute the kernel work.
- **No general-purpose compiler.** The JIT compiles one narrow family of tensor kernels. It is not a language.

---

## 6. Architecture

### 6.1 Language, build, conventions

- **C11**, compiled with Apple clang. `-O3 -mcpu=native` (fall back to `-mcpu=apple-m1` if unsupported).
- **A plain Makefile.** No CMake, no package manager, no submodules. `make` builds; `make test` tests; `make bench` benchmarks.
- The only external artifacts are the model file and the eval corpus, both downloaded by a script into `models/` (gitignored).
- Every allocation of consequence goes through an arena. After model load and warmup, the steady-state decode loop performs **zero heap allocations**. This is checkable and worth checking.
- Style: lowercase snake_case, no typedef'd pointer types, structs passed by pointer, errors returned as `int` with an out-param. Match the existing file when editing.

### 6.2 Repository layout

```
marrow/
  README.md              headline plot + claim + how to reproduce
  SPEC.md                this document
  Makefile
  src/
    main.c               CLI entry
    gguf.c/.h            model file parsing, mmap
    tokenizer.c/.h       byte-level BPE
    model.c/.h           forward pass orchestration
    quant.c/.h           quant formats, repacking
    kernels_ref.c        scalar reference kernels — always correct, always slow
    kernels_neon.c       hand-written intrinsics — the baseline the JIT must beat
    thread.c/.h          thread pool, barrier, QoS class control
    kvcache.c/.h
    sample.c/.h
    jit/
      arm64.c/.h         instruction encoder
      emit.c/.h          MAP_JIT code buffer, W^X toggling, icache invalidation
      ir.c/.h            kernel IR + schedule representation
      lower.c            IR + schedule -> machine code
      tune.c/.h          autotuner and schedule cache
  tests/
  bench/
    stream.c             memory bandwidth measurement
    bench.c              tok/s and latency harness
    run.sh
  tools/
    fetch_model.sh
    compare_logits.py    differential test against HuggingFace
    perplexity.sh
  docs/
    report.md            the writeup
    plots/
```

### 6.3 Model loading

Parse **GGUF** directly. It is well-documented, and every quantized model on HuggingFace is available in it — which also means we can load *the exact same file* llama.cpp loads, making the comparison honest.

Format: magic `GGUF`, version, tensor count, metadata KV count, a metadata key-value block, an array of tensor descriptors (name, dimensions, type, byte offset), then aligned tensor data.

- **`mmap` the file. Never `read()` it into a buffer.** We want the page cache doing the work, and we want to be able to reason about page faults.
- **Read all hyperparameters from the metadata block.** Never hardcode layer counts, dimensions, head counts, RoPE theta, or vocabulary size. Different models differ, and hardcoding produces silent wrongness.

### 6.4 The forward pass

Standard Llama architecture. Per layer:

```
h      = rmsnorm(x) * attn_norm_weight
q,k,v  = Wq@h, Wk@h, Wv@h
q,k    = rope(q), rope(k)
append k,v to KV cache
attn   = softmax(q · kᵀ / sqrt(head_dim) + causal_mask) · v     # grouped-query
x      = x + Wo@attn
h2     = rmsnorm(x) * ffn_norm_weight
x      = x + Wdown @ ( silu(Wgate@h2) * Wup@h2 )
```

Then a final rmsnorm and the output projection (often weight-tied to the embedding table — check the metadata).

Note **grouped-query attention**: `n_kv_heads < n_heads`, so several query heads share one key/value head. This shrinks the KV cache substantially and is easy to get subtly wrong. Test it explicitly.

Attention must be **fused** — never materialize the full N×N score matrix. Process it in tiles, carrying a running maximum and running sum for a numerically-stable online softmax.

### 6.5 Quantization

Implement the **standard GGUF formats** first, so we can load off-the-shelf files:

- **Q8_0** — blocks of 32 weights: one fp16 scale + 32 int8 values = 34 bytes (8.5 bits/weight).
- **Q4_0** — blocks of 32 weights: one fp16 scale + 16 bytes of packed nibbles = 18 bytes (4.5 bits/weight).

**Then repack at load time.** We are free to rearrange weights in memory however we like once loaded — interleaving nibbles, grouping blocks by output row, laying scales out separately — as long as the arithmetic is unchanged. This gives full layout freedom while keeping file compatibility. Repacking cost is paid once at startup and is invisible in benchmarks.

The dot product used everywhere in decode is int8 × int4:

1. Quantize the activation vector to Q8_0 on the fly (cheap — it's tiny).
2. Unpack weight nibbles to int8.
3. Accumulate with `SDOT`, which does 16 int8 multiply-accumulates in one instruction.
4. Multiply block sums by `weight_scale × activation_scale` in fp32.

Every format needs a perplexity measurement. Speed without a quality number is meaningless.

### 6.6 Threading

Hand-rolled thread pool with a spin-then-sleep barrier. No OpenMP, no GCD.

**macOS has no thread affinity API.** `pthread_setaffinity_np` does not exist. What we get instead is quality-of-service:

```c
pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);  // performance cores
pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);        // efficiency cores
```

So the thread-count sweep is really a *performance-core-count* sweep. Test explicitly whether adding efficiency cores helps — on a bandwidth-bound workload it usually **hurts**, because they add memory contention while contributing little throughput. That result is counterintuitive, easy to demonstrate, and belongs in the report as a plot.

Work splitting for decode GEMV: partition output rows across threads. Each thread streams a contiguous slab of weights. Sequential access is everything.

---

## 7. The JIT compiler

This is the distinguishing half of the project. Build it *after* a working hand-written kernel exists, because the hand-written kernel is the baseline it has to beat.

### 7.1 Why generate code at all

When the model is loaded, every dimension becomes a known constant. A JIT can then do what clang cannot when trip counts are dynamic:

- Fully unroll the inner loop — no loop counter, no bounds check, no branch.
- Bake the quantization block layout into the instruction stream as immediate offsets.
- Hold 8+ accumulator registers live across the whole loop body. **This is usually where the win comes from.** A single accumulator serializes on instruction latency and reaches maybe a quarter of peak; independent chains fill the pipeline.
- Choose tile sizes and prefetch distances per-machine by measurement rather than by guess.

The expected story arc for the report: *hand-write it, then automate it, then have the automation win, then explain exactly which decision the compiler made that we didn't.*

### 7.2 The ARM64 assembler

Roughly 500 lines. Far easier than x86 — ARM64 instructions are **fixed 32-bit words**, so encoding is bit-packing rather than parsing a prefix maze.

The instruction set we need is small (~30 encodings): `LDR`/`STR` with immediate offsets, `LD1`/`ST1` for vector loads, `SDOT`, `FMLA`, `FADD`/`FMUL`, `ADD`/`SUB`/`CMP`, `B.cond`, `MOVZ`/`MOVK` for constants, `RET`.

**Test the encoder from day one.** Emit bytes, disassemble them with `llvm-objdump` or `llvm-mc`, diff against the expected mnemonic text. This test harness makes the assembler trustworthy and takes an hour to write. Without it, debugging is miserable.

### 7.3 Executable memory on Apple Silicon

Apple enforces W^X — a page is writable or executable, never both. The dance:

```c
void *code = mmap(NULL, size,
                  PROT_READ | PROT_WRITE | PROT_EXEC,
                  MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);

pthread_jit_write_protect_np(0);   // this thread: page becomes writable
/* ... emit instructions ... */
pthread_jit_write_protect_np(1);   // this thread: page becomes executable
sys_icache_invalidate(code, size); // MANDATORY
```

Three things that will cost a day each if not known in advance:

1. The binary needs the **`com.apple.security.cs.allow-jit` entitlement**, applied with a local ad-hoc codesign. Without it, `mmap` with `MAP_JIT` fails. Put the codesign step in the Makefile.
2. `pthread_jit_write_protect_np` is **per-thread**. A pool thread executing code another thread wrote needs no toggle, but a thread that writes must toggle itself.
3. **`sys_icache_invalidate` is not optional.** ARM has separate instruction and data caches with no coherence guarantee. Skipping it produces a bug that is intermittent, terrifying, and appears to violate causality.

### 7.4 Kernel IR and schedules

Borrow the Halide/TVM separation: **what** to compute, kept apart from **how** to compute it.

- **Algorithm**: "quantized GEMV — output rows R, reduction length K, weight format Q4_0, activation format Q8_0."
- **Schedule**: rows per tile, unroll factor, number of accumulators, prefetch distance, vector register allocation, whether to interleave two reduction streams.

`lower.c` takes (algorithm, schedule) and emits machine code. Being able to speak fluently about this separation is directly on-target for compiler roles; it is also just the right design.

### 7.5 The autotuner

Enumerate a few hundred schedules, JIT each, time each on real data, keep the winner. Cache the result to disk keyed by (chip, model shape) so startup stays fast.

Random search or coordinate descent is entirely sufficient — do not build a cost model. Each candidate takes milliseconds to compile and milliseconds to measure, so the whole search runs in seconds.

**Save every measurement.** The plot of performance across the schedule space is one of the best figures in the report: it shows the landscape is not smooth, that the optimum is not where intuition puts it, and that we searched rather than guessed.

### 7.6 Optional: one graph-level pass

If Week 9 survives: a fusion pass (rmsnorm folded into the following matmul, silu folded into the elementwise multiply) plus a memory planner that does liveness analysis over activation buffers and reuses them.

Operator fusion and buffer reuse are what every production inference compiler does. One well-executed pass demonstrates the competency as well as ten.

---

## 8. Rules of measurement

These are not suggestions. They are what separates this project from a benchmark blog post.

1. **Measure the ceiling before optimizing.** `bench/stream` — a multi-threaded pure-read streaming benchmark over an array far larger than L2 — establishes achievable read bandwidth. Pure-read, not STREAM triad, because decode only reads weights.
2. **Report achieved bandwidth as a percentage.** `(weight_bytes_per_token × tok/s) / measured_bandwidth`. This single number is the project's headline.
3. **Write the prediction down before the measurement.** In `docs/report.md`, before each optimization. Being wrong on the record and explaining why is more valuable than being right silently.
4. **Never report a blended tok/s.** Time-to-first-token (prefill) and inter-token latency (decode) are different metrics with different bottlenecks.
5. **Distributions, not means.** Inter-token latency as p50 / p99, plus a histogram.
6. **Run on AC power, with a cooled machine.** Apple Silicon throttles hard on battery and when warm. Record thermal state and power source with every benchmark. Discard the first run as warmup.
7. **Log negative results.** Optimizations that did nothing (hardware prefetchers often make software prefetch a no-op) go in the report. A list of things that didn't work is a strong credibility signal.
8. **Never accept a speedup without a correctness run.** Fast and wrong is the default failure mode of this entire domain.

### Getting hardware counters on macOS

`perf` does not exist here. Options, in order of effort:

- `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)` for wall-clock. Reliable, monotonic, cheap.
- **Instruments**, CPU Counters template, for cycles / instructions / cache misses.
- The private **`kperf`/`kpc`** API for in-process counter reads — open-source wrappers exist. Budget half a day.
- `powermetrics` for coarse bandwidth and thermal state.

### One platform limitation to document rather than fight

macOS has **no transparent hugepages** and no `MADV_HUGEPAGE`. 2MB superpages exist via mach `vm_allocate` with `VM_FLAGS_SUPERPAGE_SIZE_2MB`, but they don't compose with mmap-ing a file. So one classic optimization is closed to us.

Do not spend a week fighting this. Measure the TLB miss rate during a decode pass, quantify what hugepages *would* be worth, and write that up as a platform limitation with data behind it. That's a better report section than the optimization would have been.

---

## 9. Correctness gates

Build all of these in Week 1–2. Every one of them will catch a real bug later.

| Gate | Method | Threshold |
|---|---|---|
| Tokenizer | Diff against HuggingFace tokenizer over a few thousand strings | Exact match, 100% |
| fp32 forward pass | `tools/compare_logits.py` vs. HF transformers, fixed prompts | cosine > 0.9999, max abs diff < 1e-3 |
| Assembler | Emitted bytes disassembled by `llvm-objdump`, diffed vs. expected | Exact match |
| Quantized kernels | Every JIT kernel vs. `kernels_ref.c` scalar output | relative error < 1e-4 |
| End-to-end | Greedy decode, fixed prompt, vs. reference implementation | Identical token sequence |
| Quality | Perplexity on wikitext-2 vs. `llama-perplexity`, same file, same chunk size | Within 0.05 |

`kernels_ref.c` is sacred: obvious, scalar, slow, never optimized. It is the oracle every fast path is checked against.

---

## 10. Timeline — 10 weeks

Each week has an exit criterion. Do not advance until it is met. If a week runs long, cut scope from Week 9 first, then Week 8.

### Week 1 — Make it work, slowly
Build GGUF parsing with mmap, the BPE tokenizer, and a complete fp32 forward pass. Single-threaded, scalar, no quantization. Speed is irrelevant.
**Exit:** generates coherent text with the 1B model; tokenizer matches HuggingFace exactly; logits match PyTorch within tolerance.

### Week 2 — Build the instruments
Write `bench/stream` and fill in Step 0's table. Write the tok/s and latency harness. Wire up perplexity evaluation. Set up hardware counters. Then compute the roofline model and **write down the predicted tok/s ceiling in `docs/report.md` before optimizing anything.**
**Exit:** measured bandwidth number exists; a predicted ceiling is written down and dated; `make bench` runs and emits a CSV row.

### Week 3 — Quantization and the hand-written baseline
Implement Q8_0 and Q4_0 load paths plus load-time repacking. Write one GEMV kernel in NEON intrinsics using `SDOT`, with multiple accumulators. Measure the perplexity cost of each format.
**Exit:** quantized decode runs correctly; perplexity table exists; the hand-written kernel's tok/s is recorded as **the number the JIT must beat**.

### Week 4 — Threads and memory
Thread pool, QoS-based core selection, work partitioning. Sweep thread counts and produce the plot. Test efficiency cores in and out. Implement the paged KV cache.
**Exit:** ~70% of measured bandwidth on decode; thread sweep plot in `docs/plots/`.

### Week 5 — The assembler
The ARM64 instruction encoder and its `llvm-objdump` differential test harness. The `MAP_JIT` code buffer with W^X toggling, icache invalidation, and the entitlement/codesign step in the Makefile.
**Exit:** a JIT-emitted function that adds two integers is called from C and returns the right answer; encoder tests pass for all ~30 instructions.

### Week 6 — JIT the decode kernel
Generate the quantized GEMV as machine code. Fully unrolled, constants baked in, 8+ live accumulators.
**Exit:** JIT'd kernel is bit-identical in output to `kernels_ref.c` and **faster than the hand-written NEON baseline**. If it isn't, find out why before moving on — that investigation is the most valuable thing in the project.

### Week 7 — IR, schedules, autotuner
Factor the generator into algorithm + schedule. Build the search, the timing loop, and the on-disk schedule cache. Produce the search landscape plot.
**Exit:** autotuner beats the hand-picked schedule; landscape plot exists; schedule cache makes second startup fast.

### Week 8 — Prefill
JIT'd, autotuned, register-blocked GEMM. Fused attention with online softmax. Use Accelerate's `cblas_sgemm` as a *reference point* — it reaches Apple's undocumented AMX coprocessor, which we cannot, so matching it is a win, not a requirement.
**Exit:** prefill within 2× of llama.cpp; time-to-first-token reported separately from decode.

### Week 9 — Fusion pass, and the last 10%
Graph-level fusion and the memory planner. Then profile-driven optimization only — every change justified by a counter measurement, every result logged including failures.
**Exit:** ≥80% of measured bandwidth; a written list of attempted-and-rejected optimizations.

### Week 10 — The report
This week is not padding. The report is what a reader actually evaluates.
**Exit:** `docs/report.md` complete; README opens with the headline plot and claim; `bench/run.sh` reproduces every number from a clean checkout; one substantive issue or PR filed upstream against `llama.cpp` or `ggml`.

**If compressing to 8 weeks:** cut Week 9 entirely and simplify Week 8 to a correct-but-unoptimized prefill. The decode path + the JIT + the autotuner is the whole story; everything else is garnish.

---

## 11. The report

Structure `docs/report.md` like a short paper, not a blog post.

1. **Abstract** — the headline claim with its three numbers.
2. **The roofline** — the bandwidth equation, the measured ceiling, the gap between Apple's advertised number and the CPU-achievable one.
3. **Implementation** — engine, then quantization, then the compiler.
4. **Results** — an ablation table where each row is one optimization and its measured delta. This table is the spine of the document.
5. **The compiler vs. the human** — the specific code-generation decision that beat the hand-written kernel, with disassembly of both.
6. **Negative results** — what didn't work and the measurement that showed it.
7. **Limitations** — no hugepages on macOS, no AMX access, batch-1 only, single architecture.
8. **Reproduction** — exact commands, machine spec, thermal conditions.

Put the ablation table and the bandwidth-utilization plot at the top of the README. Most readers see nothing else.

---

## 12. Notes for whoever builds this

- **The reference implementation is never deleted and never optimized.** Every fast path is validated against it forever.
- **One change at a time, measured before and after.** Put the tok/s delta in the commit message. The commit log becomes the ablation table for free.
- **When something gets faster, verify correctness before celebrating.** In this domain, "fast" and "wrong" arrive together by default.
- **When something gets slower, find out why before reverting.** The explanation is the valuable part; the code is replaceable.
- **Develop on the 1B model.** Benchmark on the big one. Do not wait 40 seconds per iteration for no reason.
- **Do not add a dependency.** Not for JSON, not for logging, not for testing. The absence of dependencies is a feature of this project and part of what it demonstrates.
- **Do not generalize early.** No portability layers, no abstraction over ISAs, no plugin system. Every abstraction added before the second use case is a cost with no benefit.
- **If blocked more than a day on the Apple JIT entitlement, isolate it** — get a hello-world JIT compiling and signing in its own tiny directory before integrating.

## 13. Glossary

- **GEMV / GEMM** — matrix×vector / matrix×matrix multiply. Decode is GEMV; prefill is GEMM.
- **Roofline** — a performance model plotting attainable speed against arithmetic intensity, with a bandwidth-limited slope and a compute-limited ceiling.
- **Arithmetic intensity** — FLOPs performed per byte loaded from memory. Decode's is ~2; that's why it's bandwidth-bound.
- **Quantization** — storing weights in 4 or 8 bits instead of 16 or 32. Shrinks the model, which directly raises the tok/s ceiling.
- **KV cache** — saved key/value tensors from previous tokens, so attention doesn't recompute the whole prefix each step.
- **SDOT** — ARM instruction computing four 4-way int8 dot products at once: 16 multiply-accumulates per instruction.
- **W^X** — "write XOR execute", the security policy that a memory page is never simultaneously writable and executable.
- **Perplexity** — how surprised the model is by held-out text. Lower is better. Our quality metric.
- **TTFT** — time to first token; the prefill latency.
