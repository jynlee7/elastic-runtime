#!/bin/sh
# Rebuild src/bench/prefetch/recorded/ from the qmd models in ~/.cache/qmd/models.
# Usage: docs/design/probes/stage4_recorded/record.sh <llama.cpp checkout dir>
# The checkout is cloned if it does not exist and patched if the patch is not applied. Run from the repository root.
# The models run one after another, on the CPU backend.
set -eu
src=$1
here=$(cd "$(dirname "$0")" && pwd)
models=$HOME/.cache/qmd/models
out=src/bench/prefetch/recorded
commit=9fa7a33cbbba2400eeb773a475038bc49e4dbe16

if [ ! -d "$src" ]; then
	git clone https://github.com/ggml-org/llama.cpp "$src"
	git -C "$src" checkout "$commit"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$commit"
# Apply the patch unless it is already applied.
if ! git -C "$src" apply --reverse --check "$here/eval-callback.patch" 2>/dev/null; then
	git -C "$src" apply "$here/eval-callback.patch"
fi
cmake -S "$src" -B "$src/build" -DGGML_METAL=OFF -DLLAMA_CURL=OFF
cmake --build "$src/build" --target llama-eval-callback -j4

log=$(mktemp -d)
record() { # <gguf> <fixture name> [extra flags]
	gguf=$1 name=$2
	shift 2
	ER_WEIGHTS=1 ER_DECODE=1 "$src/build/bin/llama-eval-callback" -m "$models/$gguf" \
		-p "how do I rotate an api key" -ngl 0 -c 256 -t 4 --no-warmup "$@" >"$log/$name.log" 2>&1
	python3 -I "$here/reduce.py" "$gguf" "$log/$name.log" >"$out/$name.txt"
}
record hf_tobil_qmd-query-expansion-1.7B-q4_k_m.gguf query-expansion-1.7b-q4_k_m
record hf_ggml-org_qwen3-reranker-0.6b-q8_0.gguf qwen3-reranker-0.6b-q8_0 --embedding --pooling rank
record hf_ggml-org_embeddinggemma-300M-Q8_0.gguf embeddinggemma-300m-q8_0 --embedding
git diff --stat -- "$out"
