#!/bin/sh
# Reproduces every number in docs/report.md from a clean checkout.
#
#   bench/run.sh quick        one decode measurement, one CSV row (`make bench`)
#   bench/run.sh full         every stage below, in order
#   bench/run.sh <stage>      one stage: ceiling sweep kernels landscape decode
#                             perplexity llama plots
#
# Results land in docs/results/ as CSV, and tools/plot.py turns them into the
# figures in docs/plots/. The rules for what counts as a measurement are in
# docs/SPEC.md section 8.
#
# Environment:
#   MARROW_ALLOW_BATTERY=1   measure on battery anyway (recorded in the results)
#   PERPLEXITY_CHUNKS=N      chunks of 512 tokens per model; default 40 (about
#                            20k scored tokens). `all` runs the whole test split,
#                            ~570 chunks, which is hours of sustained CPU load.
#   LLAMA_BIN=dir            directory holding llama-bench and llama-perplexity
#
# Stages after `ceiling` read the measured peak it writes to peak.txt.

set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
mode=${1:-quick}
out=docs/results
mkdir -p "$out" docs/plots

# --- the machine's state, recorded with every run ---------------------------

power=$(pmset -g batt | head -1 | sed -e "s/Now drawing from '//" -e "s/'.*//")
speed_limit=$(pmset -g therm 2>/dev/null | awk '/CPU_Speed_Limit/ {print $3}')
chip=$(sysctl -n machdep.cpu.brand_string)

if [ "$mode" != quick ] && [ "$mode" != plots ] \
   && [ "$power" != "AC Power" ] && [ -z "${MARROW_ALLOW_BATTERY:-}" ]; then
    echo "bench/run.sh: running on '$power'." >&2
    echo "Apple Silicon throttles on battery, so numbers taken now are not the" >&2
    echo "machine's. Plug in, or set MARROW_ALLOW_BATTERY=1 to record them anyway." >&2
    exit 1
fi

record_environment() {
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
}

make -s build/marrow build/decode build/stream build/kernel build/perplexity

q4=models/Llama-3.2-1B-Instruct-Q4_0.gguf
q8=models/Llama-3.2-1B-Instruct-Q8_0.gguf
f16=models/Llama-3.2-1B-Instruct-F16.gguf
q4_3b=models/Llama-3.2-3B-Instruct-Q4_0.gguf
text=models/wikitext-2-raw/wiki.test.raw
peak() { cat "$out/peak.txt" 2>/dev/null || echo 0; }
DECODE_HEADER='label,prompt_tokens,ttft_s,decode_tokens,tok_per_s,p50_ms,p99_ms,achieved_gb_per_s,peak_gb_per_s,util_pct'

# One decode measurement as a CSV row, with its label as the first column.
decode_row() {   # model label
    build/decode "$1" --prefill 512 --tokens 128 --csv --peak "$(peak)" \
        | tail -1 | sed "s|^|$2,|"
}

stage_ceiling() {
    echo "== bandwidth ceiling"
    build/stream --csv > "$out/stream.csv"
    # The measured peak: the best median read bandwidth over every thread
    # count on performance cores. The denominator of every utilisation figure.
    awk -F, '$2=="user-interactive" && $4+0>m {m=$4+0} END {print m}' "$out/stream.csv" > "$out/peak.txt"
    echo "measured peak read bandwidth: $(peak) GB/s"
}

stage_sweep() {
    echo "== thread sweep"
    printf 'qos,threads,tok_per_s,p50_ms,achieved_gb_per_s\n' > "$out/thread_sweep.csv"
    for qos in perf eff; do
        for t in 1 2 3 4 5 6 7 8 9 10; do
            row=$(MARROW_THREADS=$t MARROW_QOS=$qos build/decode "$q4" --tokens 96 --csv | tail -1)
            echo "$qos,$t,$(echo "$row" | awk -F, '{print $4","$5","$7}')" >> "$out/thread_sweep.csv"
        done
    done
}

stage_kernels() {
    echo "== kernels"
    printf 'type,shape,kernel,threads,gb_per_s,ms_per_matrix\n' > "$out/kernels.csv"
    for shape in "8192 2048" "2048 8192"; do
        set -- $shape
        for t in 1 4; do
            build/kernel --rows "$1" --cols "$2" --threads "$t" --csv | tail -n +2 \
                | sed "s|^|q4_0,$1x$2,|" >> "$out/kernels.csv"
        done
    done
}

stage_landscape() {
    echo "== autotune landscape"
    cache=$(mktemp)
    rm -f "$cache"
    printf 'type,blocks,rows,unroll,temps,prefetch,gb_per_s,ms\n' > "$out/landscape.csv"
    MARROW_CACHE="$cache" MARROW_TUNE_BUDGET=100000 MARROW_TUNE_LOG="$out/landscape.tmp" \
        build/marrow run "$q4" "hello" 1 > /dev/null
    grep -v '^#' "$out/landscape.tmp" >> "$out/landscape.csv"
    rm -f "$out/landscape.tmp" "$cache"
}

stage_decode() {
    echo "== decode and prefill"
    echo "$DECODE_HEADER" > "$out/decode.csv"
    for m in "$f16:f16-1b" "$q8:q8_0-1b" "$q4:q4_0-1b" "$q4_3b:q4_0-3b"; do
        [ -f "${m%%:*}" ] && decode_row "${m%%:*}" "${m##*:}" >> "$out/decode.csv"
    done
    # Generated kernels against hand-written, and fused against unfused, end to end.
    MARROW_KERNEL=neon decode_row "$q4" "q4_0-1b-neon" >> "$out/decode.csv"
    MARROW_FUSE=0 decode_row "$q4" "q4_0-1b-unfused" >> "$out/decode.csv"
    MARROW_KERNEL=neon MARROW_FUSE=0 decode_row "$q4_3b" "q4_0-3b-neon-unfused" >> "$out/decode.csv"
    MARROW_KERNEL=neon decode_row "$q4_3b" "q4_0-3b-neon" >> "$out/decode.csv"
}

stage_perplexity() {
    echo "== perplexity"
    n=${PERPLEXITY_CHUNKS:-40}
    flag=; [ "$n" = all ] || flag="--chunks $n"
    printf 'model,ctx,chunks,scored_tokens,perplexity\n' > "$out/perplexity.csv"
    for m in "$f16" "$q8" "$q4" "$q4_3b"; do
        [ -f "$m" ] || continue
        # shellcheck disable=SC2086
        build/perplexity "$m" "$text" --csv $flag | tail -1 >> "$out/perplexity.csv"
    done
}

stage_llama() {
    [ -n "${LLAMA_BIN:-}" ] || { echo "== llama.cpp: skipped (set LLAMA_BIN)"; return; }
    echo "== llama.cpp (CPU only, -ngl 0)"
    n=${PERPLEXITY_CHUNKS:-40}
    for m in "$q8" "$q4" "$q4_3b"; do
        [ -f "$m" ] || continue
        b=$(basename "$m" .gguf)
        "$LLAMA_BIN/llama-bench" -m "$m" -ngl 0 -t 4 -p 512 -n 128 -r 5 -o csv > "$out/llama_bench_$b.csv"
        # shellcheck disable=SC2086
        "$LLAMA_BIN/llama-perplexity" -m "$m" -f "$text" -c 512 -t 4 -ngl 0 \
            ${n:+$( [ "$n" = all ] || echo "--chunks $n")} > "$out/llama_ppl_$b.txt" 2>&1
    done
}

stage_plots() {
    echo "== plots"
    python3 tools/plot.py "$out" docs/plots
}

case "$mode" in
quick)
    printf 'power,%s\n' "$DECODE_HEADER"
    printf '%s,' "$power"
    decode_row "$q4" "q4_0-1b"
    ;;
full)
    record_environment
    stage_ceiling; stage_sweep; stage_kernels; stage_landscape
    stage_decode; stage_perplexity; stage_llama; stage_plots
    echo "done: $out"
    ;;
ceiling|sweep|kernels|landscape|decode|perplexity|llama|plots)
    record_environment
    "stage_$mode"
    ;;
*)
    echo "usage: bench/run.sh quick|full|ceiling|sweep|kernels|landscape|decode|perplexity|llama|plots" >&2
    exit 2
    ;;
esac
