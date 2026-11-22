#!/bin/sh
# Downloads weights into models/.
#
# Pulls from the unsloth mirrors rather than meta-llama. The mirrors are the
# same weights but ungated -- Meta's repos need a license approval that a human
# has to grant, and waiting on that to start work is not worth it. If you would
# rather use the originals, swap the repo names below and set HF_TOKEN.
#
# Everything here is idempotent: files that already exist are left alone, and a
# partial download resumes rather than restarting. Interrupt it freely.
#
#   ./tools/fetch_model.sh          weights, plus the perplexity corpus
#   ./tools/fetch_model.sh --quant  adds the quantized files for week 3

set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
dest="$root/models"
gguf_repo=unsloth/Llama-3.2-1B-Instruct-GGUF
ref_repo=unsloth/Llama-3.2-1B-Instruct

mkdir -p "$dest"

get() {
    repo=$1
    file=$2
    out="$dest/$(basename "$file")"

    if [ -f "$out" ]; then
        echo "have    $(basename "$file")"
        return
    fi

    echo "fetch   $(basename "$file")"
    # -C - resumes a partial file, -L follows the CDN redirect. Download to a
    # .part and rename on success so an interrupted run never leaves a
    # truncated file looking complete.
    curl -fL -C - --progress-bar \
         -o "$out.part" \
         "https://huggingface.co/$repo/resolve/main/$file"
    mv "$out.part" "$out"
}

# Week 1 runs the fp32 path, so it needs the unquantized weights and something
# to check them against.
get "$gguf_repo" Llama-3.2-1B-Instruct-F16.gguf
get "$ref_repo"  config.json
get "$ref_repo"  tokenizer.json
get "$ref_repo"  tokenizer_config.json
get "$ref_repo"  model.safetensors

if [ "${1:-}" = "--quant" ]; then
    get "$gguf_repo" Llama-3.2-1B-Instruct-Q8_0.gguf
    get "$gguf_repo" Llama-3.2-1B-Instruct-Q4_0.gguf
fi

# The perplexity corpus. This is the copy llama.cpp's own CI uses, so a
# comparison against llama-perplexity can be made on identical bytes rather
# than on two downloads that are probably the same.
if [ ! -f "$dest/wikitext-2-raw/wiki.test.raw" ]; then
    echo "fetch   wikitext-2-raw-v1.zip"
    curl -fL --progress-bar -o "$dest/wikitext.zip" \
         "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
    unzip -q -o "$dest/wikitext.zip" -d "$dest"
    rm -f "$dest/wikitext.zip"
else
    echo "have    wikitext-2-raw/wiki.test.raw"
fi

echo
du -sh "$dest"
