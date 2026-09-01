#!/bin/sh
# Builds the Python environment the differential tests run in.
#
# Nothing the engine does depends on this. It exists so compare_logits.py and
# compare_tokenizer.py have a reference to check against; if you only want to
# build and run marrow, skip it.

set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
venv="$root/.venv"

if [ ! -d "$venv" ]; then
    echo "creating venv at $venv"
    python3 -m venv "$venv"
fi

# --upgrade so a rerun picks up requirements.txt edits instead of silently
# keeping whatever was resolved the first time.
"$venv/bin/pip" install --quiet --upgrade pip
"$venv/bin/pip" install --quiet --upgrade -r "$root/tools/requirements.txt"

echo
echo "done. activate with:"
echo "    . $venv/bin/activate"
"$venv/bin/python" -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"
