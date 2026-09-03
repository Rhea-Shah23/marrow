# Technical notes

Background reading for marrow. The spec (`docs/SPEC.md`) says what we're building and in what
order; this file explains the things you need to already understand for any of that to make sense.

Written for someone who knows C and has seen a transformer diagram, but hasn't implemented
inference, hasn't written ARM assembly, and hasn't thought hard about memory bandwidth. If you
have, skip to §7.

Everything here is specific to this project's target: Apple M4, macOS, batch size 1. Where a
detail generalizes I've said so; where it doesn't, I haven't.

---

## Contents

1. [The machine](#1-the-machine)
2. [Why decode is slow](#2-why-decode-is-slow)
3. [What the model actually computes](#3-what-the-model-actually-computes)
4. [The GGUF file format](#4-the-gguf-file-format)
5. [Tokenization](#5-tokenization)
6. [Quantization](#6-quantization)
7. [ARM64 and NEON](#7-arm64-and-neon)
8. [Writing machine code at runtime](#8-writing-machine-code-at-runtime)
9. [The compiler layer](#9-the-compiler-layer)
10. [Measurement](#10-measurement)
11. [Numerical pitfalls](#11-numerical-pitfalls)
12. [References](#12-references)

---

## 1. The machine

Everything below assumes this hardware. Re-run `tools/machine.sh` if you move to a different Mac,
because most of the numbers change.

```
Apple M4 (base)
  4 performance cores, 6 efficiency cores
  16 GB unified LPDDR5X
  ~120 GB/s advertised SoC bandwidth
  128 KB L1d per performance core, 16 MB L2 shared across the cluster
  128-byte cache lines
  16 KB page size
  FEAT_DotProd, FEAT_I8MM, FEAT_BF16, FEAT_SME all present
```

Four things about this configuration matter more than the rest.

**Unified memory.** CPU, GPU and Neural Engine sit behind one memory controller and share the
same physical DRAM and the same bandwidth budget. There is no host-to-device copy, which is
convenient, but it also means the 120 GB/s figure is the whole chip's, not ours. A CPU-only
workload never sees all of it. Expect the performance cluster alone to measure somewhere in the
60-90 GB/s range. We measure it in Week 2 rather than guessing, and that measured number is the
denominator in every percentage this project reports.

**Only four performance cores.** On a Max-tier chip you have eight or twelve and the interesting
question is how many you need to saturate memory. Here you may saturate with all four, or you may
not reach saturation at all, in which case decode is partly core-limited rather than purely
bandwidth-limited. Either result is worth writing up. The six efficiency cores are the open
question: they can issue loads, so they consume bandwidth, but they're much slower at the
arithmetic. My prior is they hurt on decode and I'd like to be wrong.

**16 KB pages.** This is four times the x86 page size and it changes the TLB story substantially.
A lot of published wisdom about hugepages comes from x86, where walking a multi-gigabyte weight
array with 4 KB pages generates enormous TLB pressure. With 16 KB pages we start from a much
better place, and macOS gives us no `MADV_HUGEPAGE` anyway. Do not import the x86 assumption.
Measure the TLB miss rate during a decode pass and let the counter decide whether this is a
problem at all.

**SME is present.** The M4 is the first Apple chip to expose the ARM Scalable Matrix Extension,
which is a documented ARM standard, unlike AMX on earlier chips. AMX was reachable only through
Accelerate; SME is in principle reachable from our own code via streaming SVE mode. This is a
stretch goal for prefill and probably the most novel thing available in this project, but it is
also a rabbit hole. Not before Week 8.

---

## 2. Why decode is slow

If you understand nothing else in this file, understand this section.

### Two phases, two bottlenecks

Generating text has two phases and they are limited by completely different things.

**Prefill** processes the whole prompt at once. Say the prompt is 512 tokens. Every weight matrix
gets loaded from memory once and used against all 512 token vectors. These are matrix-matrix
products. The chip does a great deal of arithmetic per byte it loads, so the limit is how fast
the cores can multiply and add.

**Decode** produces one token at a time, and each token depends on the one before it, so there is
no way to batch them. To emit a single token, the program must read every weight in the model out
of DRAM and perform exactly two floating point operations with each one (a multiply and an add).
These are matrix-vector products. The limit is how fast memory can deliver bytes.

### Arithmetic intensity

The standard way to talk about this is arithmetic intensity: floating point operations performed
per byte loaded from memory.

For a matrix-vector product with an `n x m` weight matrix, you load `n*m` weights and do `2*n*m`
operations, so the intensity is 2 FLOP per weight. If weights are 4-bit that's about 3.6 FLOP per
byte; if they're fp16 it's 1 FLOP per byte. Either way it's tiny.

For context: the M4's performance cluster can do on the order of hundreds of GFLOP/s and can pull
maybe 70 GB/s. The ratio says we'd need an intensity of roughly 10 or more before arithmetic
becomes the limit. Decode is nowhere near. **Decode is a memory streaming problem wearing a linear
algebra costume.**

### The ceiling

Which gives the equation the whole project orbits:

```
                          achievable bandwidth (bytes/sec)
   max tokens per second ≈ --------------------------------
                             model size in memory (bytes)
```

Llama-3.2-3B at Q4 occupies about 1.9 GB. At a measured 70 GB/s that's a ceiling of roughly
37 tok/s. No amount of clever code beats it. There are exactly three ways past it:

- **Shrink the model.** This is what quantization buys us, and it's why 4-bit matters so much more
  for decode than the naive "it saves RAM" framing suggests. Halving the weight size doubles the
  ceiling.
- **Get more bandwidth.** Different hardware. Not available to us.
- **Do more work per byte loaded.** Batching (not our use case), or speculative decoding, which
  verifies several candidate tokens per weight sweep and is the one form of this we could actually
  use.

So our entire job in decode is to get as close to the ceiling as possible. A naive implementation
lands around 20-30% of it. Good implementations reach 80-90%. That gap is where the work is, and
it is almost entirely about memory access patterns, not about arithmetic.

### Where the gap comes from

The usual culprits, roughly in order of how much they cost:

- **Non-sequential access.** The hardware prefetcher is very good at sequential streams and useless
  at random ones. If a thread's weight reads jump around, effective bandwidth collapses. This is
  why weight layout gets so much attention in §6.
- **Not enough memory-level parallelism.** A core can only have so many loads outstanding. If the
  code stalls waiting for each load before issuing the next, the memory system sits idle. Multiple
  independent accumulator chains fix this, which is why §7 makes such a fuss about accumulator
  count.
- **Redundant traffic.** Writing dequantized weights to a scratch buffer and reading them back
  doubles the bytes moved. Fuse the dequantization into the dot product instead.
- **Thread contention.** Too many threads hammering the same memory controller, or threads on
  efficiency cores competing with performance cores for bandwidth.

### A number to keep in your head

The right way to report decode performance in this project is not tok/s, it's:

```
   achieved bandwidth   =  (weight bytes touched per token) * (tokens per second)
   utilization          =  achieved bandwidth / measured peak
```

Utilization is the honest metric because it's comparable across models and machines. tok/s alone
tells you almost nothing.

---

## 3. What the model actually computes

Llama 3.2 is a decoder-only transformer. Nothing exotic, but several details differ from the
2017 paper and from BERT-style encoders, and getting them wrong produces output that is subtly
bad rather than obviously broken, which is much harder to debug.

### Per-token flow

The model holds one vector of size `d_model` (2048 for the 1B, 3072 for the 3B) as it moves
through the layers. For each of `n_layers` blocks:

```
    h        = rmsnorm(x) * attn_norm_weight
    q, k, v  = Wq @ h, Wk @ h, Wv @ h
    q, k     = rope(q, pos), rope(k, pos)
               append k, v to the KV cache at position pos
    attn     = softmax(q · Kᵀ / sqrt(head_dim) + causal_mask) · V
    x        = x + Wo @ attn

    h2       = rmsnorm(x) * ffn_norm_weight
    x        = x + Wdown @ ( silu(Wgate @ h2) * Wup @ h2 )
```

Then a final `rmsnorm` and a projection to vocabulary size to get logits.

Note the residual structure: `x = x + f(norm(x))`. This is *pre-norm* — the normalization happens
on the way into the sublayer, not on the way out. The original transformer was post-norm. Getting
this backwards trains fine but breaks inference against pretrained weights.

### The pieces

**RMSNorm**, not LayerNorm. There is no mean subtraction and no bias term:

```
    rmsnorm(x)[i] = x[i] / sqrt( mean(x[j]^2 for all j) + eps )
```

then multiplied elementwise by a learned gain vector. `eps` comes from the file metadata, usually
1e-5. Compute the sum of squares in fp32 even when everything else is quantized; it's cheap and
the precision matters.

**SwiGLU** feed-forward, not the classic two-matrix MLP. Three weight matrices, not two: a gate
projection, an up projection, and a down projection. `silu(x) = x * sigmoid(x)`, sometimes called
swish. The gate and up projections both run on the same input and their outputs are multiplied
elementwise before the down projection. This means the FFN is 3 matmuls, and since the FFN
matrices are the biggest in the model, the FFN dominates the bandwidth budget. Roughly two thirds
of decode time will be here.

**RoPE** (rotary position embedding) encodes position by rotating pairs of dimensions in q and k.
For dimension pair `i` at position `m`, the rotation angle is `m * base^(-2i/head_dim)`. The base
is 500000 for Llama 3, not the 10000 used by earlier models — read it from metadata.

RoPE applies to q and k only, never to v, and it applies per-head across `head_dim`, not across
the full `d_model`.

Llama 3.1 and 3.2 also apply *frequency scaling* to RoPE to reach context beyond the original
8192. This is worth understanding properly, because the obvious assumption about where it lives is
wrong.

HuggingFace describes it in `config.json` as `rope_scaling: {rope_type: llama3, factor: 32,
low_freq_factor: 1, high_freq_factor: 4, original_max_position_embeddings: 8192}` and applies a
piecewise rule: leave short-wavelength dimensions alone, divide long-wavelength ones by the factor,
interpolate across the band between. For head_dim 64 at base 500000 that leaves 15 of the 32
dimension pairs untouched and scales the other 17.

**GGUF stores none of those parameters.** No `llama.rope.scaling.*` key appears in files from any
publisher — checked across two independent conversions. Instead the converter evaluates the rule
ahead of time and ships the result as a tensor, `rope_freqs.weight`, holding head_dim/2 floats. It
is a per-dimension *divisor*, not a frequency:

```
    inv_freq[i] = (1 / freq_base^(2i/head_dim)) / rope_freqs.weight[i]
```

Its values for the 1B are 1.0 across the first 15 pairs, then 1.65, 3.29, 9.67, then 32.0 for the
rest. Applying it reproduces HuggingFace's scaled frequencies to a relative error of 2e-7, which is
float32 round-tripping and nothing more.

So there is no scaling algorithm to port — read the tensor and divide. The reason to understand it
anyway is that ignoring the tensor gives correct output at short context and silently degrades at
long context. At position 1 the angle error is 0.0006 radians and no test would catch it; by
position 512 it is 4.9% of a full rotation.

**Which pairs RoPE rotates, and why the weights are permuted.** There are two conventions for
choosing the pairs, and they are not interchangeable.

HuggingFace rotates *halves*: element `i` pairs with element `i + head_dim/2`, which is what its
`rotate_half` does. llama.cpp rotates *adjacent* elements: `2i` with `2i+1`.

The GGUF converter reconciles them by permuting the `attn_q` and `attn_k` weights as it writes
them. Within each head, `gguf_row[2k] = torch_row[k]` and `gguf_row[2k+1] = torch_row[k +
head_dim/2]`. Verified on this model: with torch's weights round-tripped through fp16 first, the
match is exact, zero differing elements. `attn_v` and `attn_output` are untouched, since neither is
rotated.

**So marrow rotates adjacent pairs.** Applying HuggingFace's convention to GGUF weights produces
fluent text and wrong logits, with nothing in the output to suggest where the problem is. The
kernel test covers this directly: it rotates gguf-ordered input with the interleaved kernel and
compares against `rotate_half` applied to the same values in HuggingFace order.

**Grouped-query attention.** There are `n_heads` query heads but only `n_kv_heads` key/value heads,
and each KV head is shared by `n_heads / n_kv_heads` query heads. For the 1B that's 32 query heads
over 8 KV heads, so groups of 4.

The point is the KV cache: it's sized by KV heads, not query heads, so GQA shrinks it by 4x here.
That matters because at long context the KV cache starts competing with the weights for bandwidth.

The indexing is easy to get subtly wrong, and a wrong mapping still produces fluent-looking text.
Test it directly against the reference implementation rather than eyeballing output.

**Attention itself** must be computed in tiles without ever materializing the full score matrix.
See §11 for the online softmax that makes this possible.

### Shapes, for sanity checking

Read these from the file metadata, always. Never hardcode them. They're listed here so you can
tell at a glance whether your parser is working.

| | Llama-3.2-1B | Llama-3.2-3B |
|---|---|---|
| layers | 16 | 28 |
| d_model | 2048 | 3072 |
| query heads | 32 | 24 |
| KV heads | 8 | 8 |
| head_dim | 64 | 128 |
| FFN hidden | 8192 | 8192 |
| vocab | 128256 | 128256 |
| RoPE base | 500000 | 500000 |
| tied embeddings | yes | yes |

"Tied embeddings" means the output projection reuses the token embedding matrix rather than
storing a separate one. If you look for an `output.weight` tensor and don't find it, that's why —
fall back to `token_embd.weight`.

---

## 4. The GGUF file format

We parse GGUF directly rather than converting from safetensors. Two reasons: every quantized model
on HuggingFace ships in it, and it means we load the byte-identical file llama.cpp loads, which
makes the benchmark comparison honest rather than approximate.

The format is straightforward. Little-endian throughout.

```
    magic          u32     0x46554747, the ASCII "GGUF"
    version        u32     currently 3
    tensor_count   u64
    metadata_count u64

    metadata_count x {
        key         string      (u64 length, then bytes, not NUL-terminated)
        value_type  u32         type enum
        value       ...         depends on type
    }

    tensor_count x {
        name        string
        n_dims      u32
        dims        u64[n_dims]
        type        u32         ggml type enum
        offset      u64         relative to the start of the tensor data section
    }

    padding to general.alignment (default 32)

    tensor data
}
```

Metadata value types are a small enum: uint8=0, int8=1, uint16=2, int16=3, uint32=4, int32=5,
float32=6, bool=7, string=8, array=9, uint64=10, int64=11, float64=12. Arrays carry an inner type
and a u64 count, and can nest.

### Keys we need

```
general.architecture                          expect "llama"
general.alignment                             optional, default 32
llama.block_count                             layer count
llama.embedding_length                        d_model
llama.attention.head_count                    query heads
llama.attention.head_count_kv                 KV heads
llama.feed_forward_length                     FFN hidden dim
llama.context_length
llama.rope.freq_base
llama.attention.layer_norm_rms_epsilon
tokenizer.ggml.tokens                         array of strings, the vocabulary
tokenizer.ggml.merges                         array of strings, BPE merge rules in rank order
tokenizer.ggml.token_type                     array of ints, marks special tokens
tokenizer.ggml.bos_token_id
tokenizer.ggml.eos_token_id
```

### Tensor names

Predictable, once you know the scheme:

```
    token_embd.weight
    rope_freqs.weight          (rope scaling divisors, see section 3)
    blk.{i}.attn_norm.weight
    blk.{i}.attn_q.weight
    blk.{i}.attn_k.weight
    blk.{i}.attn_v.weight
    blk.{i}.attn_output.weight
    blk.{i}.ffn_norm.weight
    blk.{i}.ffn_gate.weight
    blk.{i}.ffn_up.weight
    blk.{i}.ffn_down.weight
    output_norm.weight
    output.weight              (absent when embeddings are tied, which is the
                                case for Llama-3.2 1B and 3B: fall back to
                                token_embd.weight for the output projection)
```

### The dimension-order trap

ggml stores dimensions in the opposite order from PyTorch, and this catches everyone once.

A linear layer that PyTorch calls `[out_features, in_features]` appears in GGUF with
`ne[0] = in_features` and `ne[1] = out_features`. `ne[0]` is the fastest-varying dimension.

This is good news for us. It means one output neuron's full set of input weights is contiguous in
memory, which is exactly the layout a matrix-vector product wants: each thread takes a range of
output rows and streams them sequentially. If it were the other way around we'd be fighting the
memory system on every matmul.

### mmap, not read

Map the file, don't read it into a buffer:

```c
    int fd = open(path, O_RDONLY);
    void *base = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
```

The page cache then owns the residency decision, startup is instant, and a second run of the
benchmark reads from cache rather than disk. It also means page faults are visible and
attributable, which we want when we're accounting for where time goes.

One consequence to be aware of: the first decode pass after a cold start pays for faulting in the
whole model. Warm up before benchmarking, and discard the first run.

---

## 5. Tokenization

Llama 3 uses byte-level BPE in the tiktoken style. Not SentencePiece — if you find yourself
reading SentencePiece documentation you have the wrong model or the wrong idea.

Tokenization is not on any hot path and contributes nothing to performance, but it will eat a day
of your life if you underestimate it, and a mismatch here poisons every downstream number
including perplexity. Build the differential test first.

### How it works

Three stages.

**1. Pre-tokenization.** Before any merging, the input text is split into chunks by a regex. Merges
never cross a chunk boundary, so this step decides a lot. Llama 3's pattern:

```
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Read it as an ordered alternation: contractions, then a run of letters with an optional leading
non-letter, then one to three digits, then a run of punctuation with optional leading space, then
newline runs, then trailing whitespace, then any whitespace.

The `\p{L}` and `\p{N}` are Unicode general categories — letter and number. C has no native support
for these, and neither does POSIX regex. You have three options: hand-roll a matcher for this
specific pattern (what I'd do — it's an ordered alternation, not a general regex, and a hand
matcher is maybe 150 lines), embed a small Unicode category table, or restrict to ASCII and accept
that non-ASCII input tokenizes wrongly. The third is fine for Week 1 as long as it's a loud
temporary.

**2. Byte-to-unicode mapping.** GPT-2 established a convention that survives here: raw bytes are
mapped to printable Unicode codepoints so the vocabulary contains no control characters and no
invalid UTF-8. Printable ASCII maps to itself; everything else maps into a high range. The
vocabulary strings in the GGUF file are in this encoded space, so you must apply the same mapping
to input bytes before looking anything up.

**3. Merging.** Within each pre-token chunk, start with individual bytes and repeatedly merge the
adjacent pair with the lowest rank in the merge list, until no pair in the list remains. Rank is
position in `tokenizer.ggml.merges` — earlier means higher priority.

The naive implementation rescans the whole chunk for the best pair on every iteration, which is
O(n²) per chunk. Chunks are short, so this is genuinely fine. Don't build a priority queue until
a profile tells you to, which it won't.

### Getting it right

Write `tools/compare_tokenizer.py` in Week 1: run a few thousand strings through both HuggingFace's
tokenizer and ours, diff the token ID sequences, require exact equality. Feed it hard cases —
non-ASCII, emoji, repeated whitespace, leading spaces, digits adjacent to letters, empty strings,
the special tokens. Every one of those has caught a real bug for someone.

---

## 6. Quantization

Quantization stores weights in 4 or 8 bits instead of 16 or 32. Since decode is bandwidth-bound
and its speed ceiling is bandwidth over model size, halving the bytes per weight roughly doubles
the ceiling. It's not a memory-saving convenience here, it's the single biggest performance lever
in the project.

### Block scaling

You cannot quantize a whole tensor with one scale factor — the dynamic range across millions of
weights is far too wide and small weights round to zero. Instead the tensor is cut into small
blocks, each with its own scale.

Block size is a tradeoff. Smaller blocks track local dynamic range better and cost less accuracy,
but the per-block scale is overhead. At block size 32 with an fp16 scale, the scale adds 0.5 bits
per weight, which is why "4-bit" formats actually cost 4.5 bits.

### The two formats we implement

**Q8_0** — 32 weights per block.

```
    d = max(|x_i|) / 127                 fp16
    q_i = round(x_i / d)                 int8, range -127..127
```

Layout: 2 bytes of scale followed by 32 int8 values. 34 bytes per block, 8.5 bits per weight.
Nearly lossless in practice.

**Q4_0** — 32 weights per block.

```
    let xmax be the element with the largest absolute value
    d = xmax / -8                        fp16
    q_i = clamp(round(x_i / d) + 8, 0, 15)
```

Layout: 2 bytes of scale followed by 16 bytes of packed nibbles. 18 bytes per block, 4.5 bits per
weight.

The nibble packing is not the obvious one. llama.cpp packs weight `j` and weight `j+16` into byte
`j` — low nibble is `j`, high nibble is `j+16`. So one 16-byte vector load yields the first half of
the block in the low nibbles and the second half in the high nibbles, and a single mask-and-shift
splits them into two int8 vectors. Match this exactly on the load path or you'll load real models
incorrectly.

The `-8` in the scale computation looks like a typo and isn't. It maps the largest-magnitude
element to quantized value 0 or 15 depending on sign, giving the asymmetric range -8..7 after the
offset is subtracted back out.

### The dot product

Decode's inner loop multiplies a quantized weight row by a quantized activation vector. Activations
are quantized to Q8_0 on the fly, which is cheap because the activation vector is tiny compared to
the weights.

For a block of 32, with weight scale `dw` and activation scale `da`:

```
    sum = Σ (qw_i - 8) * qa_i          integer accumulate
    result += dw * da * sum            one float multiply per block, not per element
```

The whole block's arithmetic happens in int32 and only the final scaling touches floating point.
That's what makes `SDOT` such a good fit, and it's why int8 quantization is a throughput win as
well as a bandwidth win.

The `- 8` can be hoisted: `Σ(qw_i - 8)*qa_i = Σ qw_i*qa_i - 8*Σ qa_i`, and the activation sum is
computable once per block. Whether that's faster than a vector subtract depends on the pipeline.
Measure both.

### Repacking at load time

Once the file is mapped and parsed, we're free to rearrange weights however we want, as long as the
arithmetic is unchanged. This is important and it's how we get both file compatibility and layout
freedom.

Things worth trying:

- Separating scales from quantized values into two arrays, so the scale stream and the weight
  stream are each sequential rather than interleaved every 16 bytes.
- Pre-splitting nibbles into two int8 arrays, trading 2x the memory for zero unpacking work. On a
  bandwidth-bound loop this is almost certainly a loss, but it's worth measuring so we can say so.
- Grouping several output rows so that one activation load serves them all.
- Padding rows so each thread's slab starts on a cache line. Lines are 128 bytes on the M4,
  not the 64 you may be used to, so the padding waste is correspondingly larger.

Repacking costs a second or two at startup and is invisible in steady-state benchmarks. Say so in
the README so nobody thinks we're hiding work.

### Measuring quality

Every format needs a perplexity number, measured on wikitext-2 against the fp16 reference, using
the same file and chunk size as `llama-perplexity` so the comparison is apples to apples. A
quantization scheme that's fast and lossy is not an achievement.

Expect Q8_0 to be within noise of fp16 and Q4_0 to cost a few hundredths to a tenth of a point of
perplexity. If you see much more than that, there's a bug, not a tradeoff.

---

## 7. ARM64 and NEON

### Registers

31 general purpose 64-bit registers, `x0` through `x30`, addressable as `w0`-`w30` for 32-bit
operations. `x30` is the link register. There's no architectural `x31`: depending on instruction
encoding, that slot means either the zero register or the stack pointer.

32 vector registers, `v0` through `v31`, 128 bits each. Named by how you're viewing them:
`v0.16b` for sixteen bytes, `v0.4s` for four 32-bit lanes, `v0.2d` for two 64-bit lanes.

Calling convention (AAPCS64): `x0`-`x7` carry integer arguments and return values, `x0`-`x18` are
caller-saved, `x19`-`x28` are callee-saved. For vectors, `v0`-`v7` carry arguments, `v8`-`v15` are
callee-saved but only their low 64 bits — a detail that bites when hand-writing assembly. `v16`-
`v31` are caller-saved.

For our JIT this means: 24 vector registers we can use freely without saving anything, which is
comfortably more than the accumulator count we need.

### SDOT

The instruction the decode kernel is built on.

```c
    int32x4_t vdotq_s32(int32x4_t acc, int8x16_t a, int8x16_t b);
```

Treats each 16-byte input as four groups of four int8 values. For each group, computes the 4-way
dot product and adds it into the corresponding int32 lane of the accumulator. Sixteen
multiply-accumulates in one instruction, with the accumulation built in.

Requires `FEAT_DotProd`, present on every M-series chip and on Cortex-A76 and later.

Latency on Apple cores is somewhere around 3 cycles with several issue ports available. I haven't
measured it on M4 and neither has anyone published it, so measure it — a small microbenchmark that
varies the number of independent accumulator chains and finds where throughput plateaus tells you
exactly how many accumulators the kernel needs. That plateau point is a real result worth
including in the report.

The practical consequence: **one accumulator is never enough.** With a single chain, each SDOT
waits on the previous one and you get one instruction every 3 cycles. With enough independent
chains you get several per cycle. Expect the answer to be somewhere between 4 and 8.

### SMMLA

```c
    int32x4_t vmmlaq_s32(int32x4_t acc, int8x16_t a, int8x16_t b);
```

A 2x8 by 8x2 integer matrix multiply accumulating into a 2x2 int32 tile. Thirty-two
multiply-accumulates per instruction, twice SDOT's rate. Requires `FEAT_I8MM`, which the M4 has.

The catch is the shape: it needs two rows of the left operand at once, so it only helps when you're
processing multiple output rows or multiple tokens together. That makes it a prefill instruction
primarily. It can help decode if the kernel processes several output rows per activation load,
which the scheduler may well choose to do anyway.

### SME

The M4 supports the Scalable Matrix Extension: a separate streaming mode with a dedicated tile
register file, capable of outer products at a much higher rate than NEON. Unlike AMX on M1 through
M3, this is a documented ARM extension rather than an Apple secret.

It is also a large, self-contained subproject with its own calling convention rules and its own
ways to crash. Treat it as a Week 8+ stretch goal for prefill only. Accelerate's `cblas_sgemm`
already uses it, which makes Accelerate a useful reference point for what the hardware can do.

### Memory hints

`PRFM` prefetches a cache line. The intrinsic is `__builtin_prefetch(addr, rw, locality)`.

Set expectations low. Apple's hardware prefetchers are good at sequential streams, which is exactly
what our weight reads are, so software prefetch often does nothing measurable. Try it, measure it,
and if it's a wash write that down — negative results with a number attached are worth more in the
report than another marginal win.

`LDNP` and `STNP` are non-temporal load/store pairs that hint the data won't be reused and
shouldn't displace other cache contents. Weights are streamed exactly once per token, so in
principle this is a good fit. In practice its effect on Apple cores is not well documented.
Another thing to measure.

---

## 8. Writing machine code at runtime

### Why bother

When the model file is parsed, every dimension becomes a compile-time constant — but the C compiler
has long since finished. A JIT gets to compile with those constants in hand, which lets it do
several things clang cannot:

- Fully unroll the reduction loop. No counter, no compare, no branch.
- Fold the quantization block layout into instruction immediate offsets.
- Keep eight or more accumulators live in registers across the whole loop body. This is usually
  where the win comes from. clang, facing a dynamic trip count and a pointer it can't prove
  non-aliasing for, tends to spill.
- Pick tile sizes and unroll factors by measurement on the machine that's running, instead of by
  a guess baked in at build time.

### ARM64 encoding

Every instruction is exactly 32 bits. No prefixes, no variable length, no ModRM byte. Compared to
x86 this is a gift — encoding is bit-packing and nothing else.

A worked example. `ADD Xd, Xn, #imm` (64-bit, immediate) has this layout:

```
    bit    31   30  29   28..23    22      21..10       9..5    4..0
           sf   op  S    100010    sh      imm12        Rn      Rd
```

`sf=1` selects 64-bit, `op=0` is add rather than subtract, `S=0` means don't set flags, `sh=0`
means don't shift the immediate left by 12. So the base pattern is `0x91000000` and:

```c
    uint32_t add_imm(int rd, int rn, int imm12) {
        return 0x91000000u | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd;
    }
```

`ADD X0, X1, #16` comes out as `0x91004020`. Verify it by going through the assembler:

```sh
    printf 'add x0, x1, #16\n' > t.s
    clang -c t.s -o t.o -target arm64-apple-macos
    xcrun llvm-objdump -d t.o
```

which prints `91004020  add x0, x1, #0x10`. Note that `llvm-mc` with `-show-encoding` is the more
direct tool for this and is what most write-ups suggest, but it isn't shipped in the Xcode
toolchain — `xcrun -f llvm-mc` comes back empty. The clang round trip is the available substitute.

That loop is the whole methodology. **Do not trust any encoding you haven't round-tripped through
the assembler.** The reference is the ARM Architecture Reference Manual, section C4.1, which is
enormous but well organized once you learn to navigate it.

The instructions we need come to about thirty: `LDR`/`STR` with unsigned immediate offsets, `LD1`/
`ST1` for vector loads and stores, `SDOT`, `SMMLA`, `FMLA`, `FADD`, `FMUL`, `SCVTF`, `ADD`/`SUB`/
`CMP`, `B` and `B.cond`, `MOVZ`/`MOVK` for building constants, `RET`.

Build the differential test harness before the second instruction: emit bytes, disassemble with
`llvm-objdump`, diff against the expected mnemonic text. An hour of work that turns an otherwise
miserable debugging experience into a pleasant one.

### W^X on Apple Silicon

macOS enforces write-xor-execute: a page is writable or executable, never both at once. Three
mechanisms, all mandatory.

**MAP_JIT.** Allocate with the special flag:

```c
    void *code = mmap(NULL, size,
                      PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
```

**Per-thread toggling.** `pthread_jit_write_protect_np(0)` makes JIT pages writable *for the
calling thread*; `(1)` makes them executable again. The per-thread part matters: a worker thread
that only executes generated code never needs to toggle, but the thread doing the writing must.

```c
    pthread_jit_write_protect_np(0);
    memcpy(code, instructions, len);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(code, len);
```

**Instruction cache invalidation.** `sys_icache_invalidate()` is not optional. ARM has separate
instruction and data caches with no coherence guarantee between them. Writing bytes through the
data path leaves the instruction path potentially holding whatever was there before. Skipping this
produces a bug that is intermittent, depends on timing, and appears to violate causality. Nobody
enjoys finding it twice.

**The entitlement.** Without `com.apple.security.cs.allow-jit`, the `MAP_JIT` mmap fails. Create
`jit.entitlements`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>com.apple.security.cs.allow-jit</key>
    <true/>
</dict>
</plist>
```

and sign after every link, from the Makefile so it can't be forgotten:

```
    codesign -s - --entitlements jit.entitlements --force $@
```

`-s -` is an ad-hoc signature, which is all we need locally.

### Getting it working

Do this in isolation before integrating anything. A standalone directory, a function that emits
`MOV X0, #42; RET`, calls it through a function pointer, and prints the result. When that works
you've cleared every platform hazard at once and the rest is just more instructions.

---

## 9. The compiler layer

### Algorithm and schedule

The organizing idea comes from Halide and shows up again in TVM, Triton and most modern ML
compilers: separate *what* is computed from *how* it's computed.

The **algorithm** is the mathematical statement: a quantized matrix-vector product with a given
reduction length, weight format, and activation format. It doesn't change.

The **schedule** is every decision about execution: how many output rows to process per tile, the
unroll factor, how many accumulators, prefetch distance, which registers hold what, whether to
interleave multiple reduction streams. There are many valid schedules for one algorithm and they
differ enormously in speed.

Keeping them separate means the search space is explicit and enumerable, which is what makes
autotuning possible at all. It's also the vocabulary people use in this field, so being fluent in
it is worth something beyond this project.

### Autotuning

The search doesn't need to be clever. A few hundred candidate schedules, each compiled in
microseconds and measured in milliseconds, means the whole search runs in seconds. Random sampling
or coordinate descent finds a good schedule; a cost model is unnecessary and would take longer to
build than it saves.

Cache the winner to disk, keyed by chip model and problem shape, so only the first run pays.

Keep every measurement, not just the winner. The plot of performance across the schedule space
tends to show a landscape that isn't smooth and an optimum that isn't where intuition puts it. That
figure is one of the more compelling things this project will produce, because it demonstrates
searching rather than guessing.

### Graph-level passes

If there's time in Week 9, two classical passes:

**Operator fusion.** Adjacent operations that each read and write memory can often be merged so
intermediates stay in registers. RMSNorm feeding a matmul, or SiLU feeding an elementwise multiply.
On a bandwidth-bound workload, eliminating a round trip to memory is a direct win.

**Memory planning.** Activation buffers have short, overlapping lifetimes. Compute liveness across
the graph and reuse buffers where lifetimes don't overlap. Standard register-allocation reasoning
applied to heap buffers rather than registers.

Every production inference compiler does both. One clean implementation of each demonstrates the
competency as well as a dozen would.

---

## 10. Measurement

The measurement discipline is not overhead on this project. It's the part that makes any claim we
publish worth reading.

### Timing

```c
    uint64_t t = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
```

Monotonic, nanosecond resolution, cheap, doesn't count time asleep. Don't use `mach_absolute_time`
with manual timebase conversion; this wraps it and is simpler.

### Counters

`perf` doesn't exist on macOS. In rough order of effort:

- **Instruments**, CPU Counters template, gives cycles, instructions, cache and TLB misses through
  a GUI. Zero setup, awkward to automate.
- **kperf / kpc**, Apple's private counter API. Lets you read counters from inside your own
  process, which is what you actually want for a benchmark harness. Undocumented; several
  open-source wrappers exist. Budget half a day.
- **powermetrics** for coarse bandwidth and thermal state. Useful mostly for confirming you aren't
  throttling.

### Rules

These exist because each represents a way to accidentally publish a wrong number.

1. **Measure the ceiling before optimizing.** `bench/stream` is a multi-threaded pure-read sweep
   over an array much larger than the 16 MB L2. Read-only, not STREAM triad, because decode only
   reads weights and mixing writes in changes the answer.
2. **Report utilization, not just tok/s.** `(weight bytes per token * tok/s) / measured peak`.
3. **Write the prediction down first.** In `docs/report.md`, before each optimization. Being wrong
   on the record and explaining why is worth more than being right quietly.
4. **Never blend prefill and decode.** Time to first token and inter-token latency are separate
   metrics with separate bottlenecks. A single averaged tok/s hides everything interesting.
5. **Distributions, not means.** p50 and p99 inter-token latency, plus a histogram.
6. **AC power, cool machine, first run discarded.** Apple Silicon throttles hard on battery and
   when warm, and a fanless or lightly-cooled chassis will drift over a long run. Record power
   source and thermal state alongside every measurement. On a 4 P-core part this matters more than
   on a Max, because there's less thermal headroom to hide in.
7. **Log the failures.** Optimizations that did nothing belong in the report with their numbers.
8. **Correctness before celebration.** Fast and wrong is this domain's default failure mode, and
   quantized kernels fail quietly.

---

## 11. Numerical pitfalls

**Online softmax.** Attention scores must be turned into probabilities without materializing the
full score matrix, which would be quadratic in context length. The trick, from the flash attention
line of work, is to process keys in tiles while carrying a running maximum `m` and a running sum
`l`. When a new tile produces a larger maximum, rescale the accumulated output and the running sum
by `exp(m_old - m_new)` before adding the new contribution.

Subtracting the running maximum before exponentiating is what keeps this stable — `exp` of a raw
attention score overflows fp32 readily.

**Accumulate in fp32.** Even with 4-bit weights and int8 activations, the reduction accumulator and
all normalization arithmetic should be fp32. The integer dot products accumulate in int32 and can't
overflow at block size 32 (worst case is 32 * 127 * 127, comfortably inside int32), but the moment
you convert to float, stay in fp32.

**RMSNorm sums.** Summing `d_model` squared values in a single fp32 accumulator loses precision at
3072 elements. Use several partial sums and combine at the end — you want this anyway for
instruction-level parallelism, so it costs nothing.

**Deterministic reduction order.** Floating point addition isn't associative, so changing the
number of threads changes the reduction order and changes the last bits of the output. That makes
"same prompt, same output" fail across thread counts, which makes debugging harder and makes tests
flaky.

Fixing it means a fixed reduction tree independent of thread count. It costs a little performance.
I think it's worth it for testability alone, and it's the kind of property people in latency-
sensitive fields care about a lot. Decide deliberately rather than by accident, and write down
which way you went.

**Tolerances.** Comparing our fp32 forward pass against PyTorch: cosine similarity above 0.9999 and
max absolute difference under 1e-3 on the logits. Comparing a quantized kernel against the scalar
reference implementation of the same quantization: relative error under 1e-4. These are different
comparisons and it's easy to conflate them — the first measures whether we implemented the
architecture correctly, the second whether we implemented the kernel correctly.

---

## 12. References

**Model and format**
- GGUF format specification, in the ggml repository under `docs/gguf.md`
- llama.cpp's `ggml-quants.c` for exact quantization block layouts. Read the code, not the docs
- The Llama 3 paper, for architecture and the RoPE scaling scheme

**Architecture background**
- "Attention Is All You Need" for the base transformer
- "RoFormer" for rotary position embeddings
- "GLU Variants Improve Transformer" for SwiGLU
- "Root Mean Square Layer Normalization" for RMSNorm
- "GQA: Training Generalized Multi-Query Transformer Models" for grouped-query attention
- "FlashAttention" for the online softmax formulation

**ARM**
- ARM Architecture Reference Manual for A-profile, section C4.1 for instruction encodings
- ARM NEON Intrinsics Reference
- ARM Procedure Call Standard for the ARM 64-bit Architecture (AAPCS64)

**Performance**
- Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model"
- Apple's "Porting Just-In-Time Compilers to Apple Silicon" for the W^X mechanics

**Compilers**
- The Halide paper, for the algorithm/schedule separation
- The TVM paper, for autotuning over a schedule space
