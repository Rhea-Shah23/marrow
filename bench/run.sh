#!/bin/sh
# Reproduces every number in docs/report.md from a clean checkout.
#
#   bench/run.sh quick    one decode measurement, one CSV row (what `make bench` runs)
#   bench/run.sh full     everything: bandwidth ceiling, thread sweep, kernels,
#                         autotune landscape, decode and prefill per format,
#                         perplexity, and llama.cpp if LLAMA_BIN points at it
#
# Results land in docs/results/ as CSV, and tools/plot.py turns them into the
# figures in docs/plots/. Nothing is averaged across runs here; the rules for
# what counts as a measurement are in docs/SPEC.md section 8.
#
# Environment:
#   MARROW_ALLOW_BATTERY=1   run on battery anyway (results are labelled)
#   PERPLEXITY_CHUNKS=N      limit perplexity to N chunks (default: all)
#   LLAMA_BIN=dir            directory holding llama-bench and llama-perplexity

set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mode=${1:-quick}
out=docs/results
mkdir -p "$out" docs/plots

# --- the machine's state, recorded with every run -------------------------

power=$(pmset -g batt | head -1 | sed -e "s/Now drawing from '//" -e "s/'.*//")
speed_limit=$(pmset -g therm 2>/dev/null | awk '/CPU_Speed_Limit/ {print $3}')
chip=$(sysctl -n machdep.cpu.brand_string)

if [ "$mode" = full ] && [ "$power" != "AC Power" ] && [ -z "${MARROW_ALLOW_BATTERY:-}" ]; then
    echo "bench/run.sh: running on '$power'." >&2
    echo "Apple Silicon throttles on battery, so numbers taken now are not the" >&2
    echo "machine's. Plug in, or set MARROW_ALLOW_BATTERY=1 to record them anyway." >&2
    exit 1
fi

{
    echo "date           $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "commit         $(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty')"
    echo "chip           $chip"
    echo "os             $(sw_vers -productVersion)"
    echo "power          $power"
    echo "cpu speed cap  ${speed_limit:-100}%"
} > "$out/environment.txt"
cat "$out/environment.txt"
echo

make -s build/marrow build/decode build/stream build/kernel build/perplexity

q4=models/Llama-3.2-1B-Instruct-Q4_0.gguf
q8=models/Llama-3.2-1B-Instruct-Q8_0.gguf
f16=models/Llama-3.2-1B-Instruct-F16.gguf
q4_3b=models/Llama-3.2-3B-Instruct-Q4_0.gguf
text=models/wikitext-2-raw/wiki.test.raw

# One decode measurement as a CSV row, with the environment as extra columns.
decode_row() {   # model label
    model=$1; label=$2
    build/decode "$model" --prefill 512 --tokens 128 --csv --peak "${PEAK:-0}" \
        | tail -1 | sed "s|^|$label,|"
}

if [ "$mode" = quick ]; then
    printf 'power,label,prompt_tokens,ttft_s,decode_tokens,tok_per_s,p50_ms,p99_ms,achieved_gb_per_s,peak_gb_per_s,util_pct\n'
    printf '%s,' "$power"
    decode_row "$q4" "q4_0-1b"
    exit 0
fi

# --- 1. the ceiling ---------------------------------------------------------

echo "== bandwidth ceiling"
build/stream --csv > "$out/stream.csv"
# Measured peak: the best median read bandwidth over every thread count, on
# performance cores. This is the denominator of every utilisation figure.
PEAK=$(awk -F, '$2=="user-interactive" && $4+0>m {m=$4+0} END {print m}' "$out/stream.csv")
echo "measured peak read bandwidth: $PEAK GB/s"
echo "$PEAK" > "$out/peak.txt"

# --- 2. threads and core classes --------------------------------------------

echo "== thread sweep"
printf 'qos,threads,tok_per_s,p50_ms,achieved_gb_per_s\n' > "$out/thread_sweep.csv"
for qos in perf eff; do
    for t in 1 2 3 4 5 6 7 8 9 10; do
        row=$(MARROW_THREADS=$t MARROW_QOS=$qos build/decode "$q4" --tokens 96 --csv | tail -1)
        echo "$qos,$t,$(echo "$row" | awk -F, '{print $4","$5","$7}')" >> "$out/thread_sweep.csv"
    done
done

# --- 3. kernels in isolation ------------------------------------------------

echo "== kernels"
printf 'type,shape,kernel,threads,gb_per_s,ms_per_matrix\n' > "$out/kernels.csv"
for shape in "8192 2048" "2048 8192"; do
    set -- $shape
    for t in 1 4; do
        build/kernel --rows "$1" --cols "$2" --threads "$t" --csv | tail -n +2 \
            | sed "s|^|q4_0,$1x$2,|" >> "$out/kernels.csv"
    done
done

# --- 4. the autotune landscape ----------------------------------------------

echo "== autotune landscape"
cache=$(mktemp)
rm -f "$cache" "$out/landscape.csv"
printf 'type,blocks,rows,unroll,temps,prefetch,gb_per_s,ms\n' > "$out/landscape.csv"
MARROW_CACHE="$cache" MARROW_TUNE_BUDGET=100000 MARROW_TUNE_LOG="$out/landscape.tmp" \
    build/marrow run "$q4" "hello" 1 > /dev/null
grep -v '^#' "$out/landscape.tmp" >> "$out/landscape.csv"
rm -f "$out/landscape.tmp" "$cache"

# --- 5. decode and prefill, per format --------------------------------------

echo "== decode and prefill"
printf 'label,prompt_tokens,ttft_s,decode_tokens,tok_per_s,p50_ms,p99_ms,achieved_gb_per_s,peak_gb_per_s,util_pct\n' \
    > "$out/decode.csv"
for m in "$q8:q8_0-1b" "$q4:q4_0-1b" "$q4_3b:q4_0-3b"; do
    [ -f "${m%%:*}" ] && decode_row "${m%%:*}" "${m##*:}" >> "$out/decode.csv"
done
# The generated kernels against the hand-written ones, end to end.
MARROW_KERNEL=neon decode_row "$q4" "q4_0-1b-neon" >> "$out/decode.csv"
MARROW_FUSE=0 decode_row "$q4" "q4_0-1b-unfused" >> "$out/decode.csv"

# --- 6. perplexity ----------------------------------------------------------

echo "== perplexity"
chunks=${PERPLEXITY_CHUNKS:+--chunks $PERPLEXITY_CHUNKS}
printf 'set,model,ctx,chunks,scored_tokens,perplexity\n' > "$out/perplexity.csv"
for m in "$q8" "$q4" "$q4_3b"; do
    [ -f "$m" ] || continue
    build/perplexity "$m" "$text" --csv ${chunks:-} | tail -1 | sed 's|^|full,|' >> "$out/perplexity.csv"
done
# The unquantized model is far too slow for the full set (no fast kernel for
# fp16 weights), so it is measured on the same first 16 chunks as a reference
# row, and the other formats are repeated on those chunks for a paired figure.
for m in "$f16" "$q8" "$q4"; do
    build/perplexity "$m" "$text" --csv --chunks 16 | tail -1 | sed 's|^|subset16,|' >> "$out/perplexity.csv"
done

# --- 7. llama.cpp, same files, same machine ---------------------------------

if [ -n "${LLAMA_BIN:-}" ]; then
    echo "== llama.cpp"
    for m in "$q8" "$q4"; do
        "$LLAMA_BIN/llama-bench" -m "$m" -p 512 -n 128 -t 4 -o csv > "$out/llama_bench_$(basename "$m" .gguf).csv"
        "$LLAMA_BIN/llama-perplexity" -m "$m" -f "$text" -c 512 -t 4 ${PERPLEXITY_CHUNKS:+--chunks $PERPLEXITY_CHUNKS} \
            > "$out/llama_ppl_$(basename "$m" .gguf).txt" 2>&1
    done
fi

echo "== plots"
python3 tools/plot.py "$out" docs/plots
echo "done: $out"
