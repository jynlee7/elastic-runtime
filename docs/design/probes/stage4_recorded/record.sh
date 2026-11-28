#!/bin/sh
# Rebuild src/bench/prefetch/recorded/ from the qmd models in ~/.cache/qmd/models.
# Usage: docs/design/probes/stage4_recorded/record.sh <llama.cpp checkout dir>
# The checkout is cloned if it does not exist and patched if the patch is not applied. Run from the repository root.
# The models run one after another, on the Metal backend with every layer offloaded, as qmd runs them on a Mac.
# Each model also runs once with no eval callback and GGML_METAL_GRAPH_DEBUG=2, and encode_order.py checks that
# the callback saw the weights in the order the Metal encoder submits them.
set -eu
src=$1
here=$(cd "$(dirname "$0")" && pwd)
models=$HOME/.cache/qmd/models
out=src/bench/prefetch/recorded
commit=9fa7a33cbbba2400eeb773a475038bc49e4dbe16
build=$src/build-metal

if [ ! -d "$src" ]; then
	git clone https://github.com/ggml-org/llama.cpp "$src"
	git -C "$src" checkout "$commit"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$commit"
# Apply the patch unless it is already applied.
if ! git -C "$src" apply --reverse --check "$here/eval-callback.patch" 2>/dev/null; then
	git -C "$src" apply "$here/eval-callback.patch"
fi
cmake -S "$src" -B "$build" -DGGML_METAL=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --target llama-eval-callback llama-simple llama-embedding -j4

log=$(mktemp -d)
prompt="how do I rotate an api key"
record() { # <gguf> <fixture name> <no-callback binary> [extra flags]
	gguf=$1 name=$2 plain=$3
	shift 3
	ER_WEIGHTS=1 ER_DECODE=1 "$build/bin/llama-eval-callback" -m "$models/$gguf" \
		-p "$prompt" -ngl 99 -c 256 -t 4 --no-warmup "$@" >"$log/$name.log" 2>&1
	python3 -I "$here/reduce.py" "$gguf" "$log/$name.log" >"$out/$name.txt"
	if [ "$plain" = llama-simple ]; then
		GGML_METAL_GRAPH_DEBUG=2 "$build/bin/llama-simple" -m "$models/$gguf" -n 2 -ngl 99 "$prompt" \
			>"$log/$name.debug.log" 2>&1
	else
		# llama-embedding takes the pooling flag but not --embedding, and logs debug lines only with -v.
		[ "${1:-}" = --embedding ] && shift
		GGML_METAL_GRAPH_DEBUG=2 "$build/bin/llama-embedding" -m "$models/$gguf" -p "$prompt" \
			-ngl 99 -c 256 -t 4 -v "$@" >"$log/$name.debug.log" 2>&1
	fi
	echo "$name"
	python3 -I "$here/encode_order.py" "$log/$name.log" "$log/$name.debug.log"
}
record hf_tobil_qmd-query-expansion-1.7B-q4_k_m.gguf query-expansion-1.7b-q4_k_m llama-simple
record hf_ggml-org_qwen3-reranker-0.6b-q8_0.gguf qwen3-reranker-0.6b-q8_0 llama-embedding --embedding --pooling rank
record hf_ggml-org_embeddinggemma-300M-Q8_0.gguf embeddinggemma-300m-q8_0 llama-embedding --embedding
git diff --stat -- "$out"
