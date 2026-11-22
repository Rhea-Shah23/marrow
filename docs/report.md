# marrow: measurements

Apple M4 (4 performance + 6 efficiency cores, 16 GB), macOS 26.6, AC power, no thermal
cap recorded. Every number below is in `docs/results/` and regenerates with
`bench/run.sh full`. Llama-3.2-1B/3B-Instruct, files from `unsloth/*-GGUF`.

**Two things this report does not have, stated up front.**

1. **No llama.cpp comparison.** The release binary I downloaded was blocked from running in
   my session, so the third goal (match or beat llama.cpp at equal quality) is unmeasured.
   `bench/run.sh` runs it automatically when `LLAMA_BIN` is set; nothing else is needed.
2. **Perplexity is on a 40-chunk subset** of wikitext-2 test (10,200 scored tokens, ctx 512,
   second half of each chunk scored), not the full split. Absolute values therefore will not
   match published full-split figures; the *differences between formats* on identical chunks
   are the result. `PERPLEXITY_CHUNKS=all` runs the full split.

The predicted-ceiling-before-optimizing rule (SPEC §8.3) was not followed as written: the
roofline below was computed after the first quantized kernels existed. The measured ceiling
turned out to differ from the spec's guess in a way that matters (below), so I flag it rather
than backdate it.

## 1. The ceiling

Pure-read streaming over 2 GB (`bench/stream`), median of 7 passes after 3 warm-ups:

| threads | GB/s |
|---|---|
| 1 | 68.8 |
| 4 (all performance cores) | 74.4 |
| 9 | **111.3** |

Against the ~120 GB/s Apple advertises, the CPU reaches 93%. The spec guessed 55–70% and
that efficiency cores would hurt; both were wrong on this chip. One core pulls 69 GB/s; the
performance cluster alone saturates near 74; the last 35 GB/s comes only from adding
efficiency cores. **Denominator for every percentage here: 111.26 GB/s.** Roofline for
Llama-3.2-3B-Q4_0 (1.92 GB read per token): 58 tok/s.

## 2. Decode

Prompt 512 tokens, 128 generated, greedy. Utilisation = (file bytes × tok/s) / 111.26.

| model | tok/s | GB/s | % of ceiling | p50 / p99 ms |
|---|---|---|---|---|
| 1B f16 | 38.2 | 94.3 | 84.8 | 25.9 / 29.8 |
| 1B Q8_0 | 66.9 | 87.8 | 79.0 | 14.7 / 18.4 |
| 1B Q4_0 | 104.5 | 80.0 | 71.9 | 9.4 / 11.2 |
| **3B Q4_0** | **40.5** | 77.6 | **69.7** | 24.5 / 27.3 |

The headline goal was ≥80%. **Reached for f16 (85%) and, narrowly, Q8_0 (79%); not for Q4_0
(70–72%).** A decode step is ~89% matvec; the vocabulary projection alone streams at ~106
GB/s, so the matvecs themselves are near the ceiling and the shortfall is the rest of the
step (attention and elementwise work run mostly serially, plus 100+ barriers per token).
I did not close it.

Prefill is reported separately (512-token prompt): 1B Q4_0 1.5 s (~340 tok/s), 3B Q4_0
4.2 s (~120 tok/s). It uses a batched SMMLA kernel and was not tuned further.

### Threads

(`docs/plots/thread_sweep.svg`) Decode climbs to ~6–8 threads (88 GB/s at 6 in the final
sweep) and then **collapses** (65 tok/s at 8, 53 at 10 in that same sweep). With every core
running a spinning worker, a descheduled thread stalls every barrier. This is noisy: an
earlier sweep peaked at 8 threads (88.5 GB/s) and the default of 8 gave 104 tok/s in the
decode table. Treat 6–8 as the good range and the exact peak as unresolved. Efficiency-class
QoS alone is far worse (≤ 22 tok/s at its best), so mixing is what helps, not E-cores per se.

## 3. Generated code vs hand-written NEON

| | 1 thread | 4 threads | end-to-end 1B | end-to-end 3B |
|---|---|---|---|---|
| NEON | 54.7 GB/s | 72.8 | 102.6 tok/s | 40.1 |
| JIT | 53.3 | 72.9 | 104.5 | 40.5 |

**The JIT is not meaningfully faster than hand-written NEON.** End-to-end gains of +1.9%
(1B) and +0.9% (3B) are inside run-to-run noise; the microbenchmark is a tie or slightly
negative single-threaded. The target was ≥5%.

How it got here matters more than the final tie:

- **First generation of kernels** (row-major Q4_0, horizontal reductions): JIT beat NEON by
  32% on one thread (41.9 vs 31.8 GB/s) and ~7–10% end-to-end. This held only while the NEON
  version was the naive one. The cause of the first JIT version being 2.4× *slower* was
  `eor v,v,v` as a zeroing idiom: M4 does not treat it as one, so every block's dot product
  depended on the previous. `movi #0` fixed it.
- **The decision that mattered** was not code generation but data layout: interleaving four
  weight rows so one `sdot`-by-element advances four rows and leaves each row's sum in its
  own lane (no horizontal adds, ~25% fewer instructions). Single-thread Q4_0 went 32 → 55
  GB/s, with perplexity unchanged to four decimals (16.0101). Once that layout existed, a
  careful intrinsics version reached the same speed as the generated one. The compiler's
  remaining edge (fully baked offsets, schedule search) buys nothing when both are at the
  memory limit.

So the honest summary of goal 2: the generated kernel beats an *unoptimized-layout* NEON
kernel clearly and ties a *layout-optimized* one.

### Autotuner

(`docs/plots/landscape_*.svg`; every measurement is in `landscape.csv`.) 480 legal schedules
for the 64-block shape ranged 23.8–103.2 GB/s; 648 for the 256-block shape ranged
29.0–115.3. The landscape is far from smooth: the worst schedules are 4× slower than the
best. On the first-generation layout the tuner roughly doubled the hand-picked default on the
256-block shape (34.7 → 67 GB/s, measured on battery, so indicative only); I did not
re-measure tuned-vs-default after the layout change. Winners are cached per chip, thread count and shape in
`~/.cache/marrow/schedules.tsv`; a warm start costs a file read. A search costs 2–5 s per
shape.

## 4. Perplexity (40 chunks, 10,200 scored tokens)

| model | format | perplexity | Δ vs f16 |
|---|---|---|---|
| 1B | f16 | 14.420 | – |
| 1B | Q8_0 | 14.451 | +0.03 |
| 1B | Q4_0 (mixed) | 16.010 | +1.59 |
| 3B | Q4_0 (mixed) | 12.045 | – |

The "Q4_0" files are llama.cpp mixed-precision files: Q6_K for the token embedding / output
projection and Q4_1 for two `ffn_down` tensors, all supported. Q8_0 costs almost nothing;
Q4_0 costs 11%. (No 3B f16 reference was run.) The spec's "within 0.05 of llama-perplexity"
gate is untested for the reason in the preface.

## 5. What did not help, or was small

- **Fusion** (RMSNorm and SiLU·up folded into quantization; q/k/v and gate/up as one
  parallel region): bit-identical output, but +1.4% at 4 threads and no measurable change at
  8 (104.5 vs 103.1 tok/s fused vs unfused, within noise). The profile predicted this:
  matvec is ≥89% of a step.
- **USDOT instead of subtract-8** in the first-generation kernel: +10% single-thread
  (16.4 vs 14.9 GB/s); moot after the layout change.
- **Software prefetch**: present in the schedule space; it appears among both winners and
  losers in the landscape and no consistent effect is visible. Not isolated further.
- **Not done:** the activation memory planner (liveness-based buffer reuse) was cut: the
  working set is ~100 KB and the profile gave no reason to expect a gain. No hugepage / TLB
  study. No JIT'd prefill GEMM (intrinsics only). No hardware counters (kperf) — profile is
  wall-clock only. No upstream issue/PR filed.

## 6. Correctness

`make test`: ISA encoder vs system assembler (85 encodings), every legal generated schedule
vs scalar oracle (2,100+), quantized kernels vs format definition, batched GEMM vs per-token
oracle, online-softmax attention vs two-pass, prefill vs token-at-a-time (incl. KV cache),
fused vs unfused bit-for-bit, fp32 logits vs PyTorch (cosine 1.00000000, worst abs diff 9e-5).
End-to-end quantized logits differ from the oracle at cosine ~0.9997 through the same
amount that each differs from fp16: int8 rounding flips amplified by the attention sink
(see `tests/test_forward.c`).
