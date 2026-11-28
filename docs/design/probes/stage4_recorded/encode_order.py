"""Check that the eval-callback log orders a block's weights the way the Metal encoder does.

Usage: python3 -I encode_order.py <callback log> <graph debug log>

The callback log comes from the patched `llama-eval-callback` with `ER_WEIGHTS=1`. With a callback set,
the scheduler computes each node as its own graph, so Metal neither fuses nor runs nodes concurrently. The
graph debug log comes from a run with no callback (`llama-simple`, or `llama-embedding` for the embedding
models) and `GGML_METAL_GRAPH_DEBUG=1`. That run is a normal run, and its log lists every kernel in the
order the encoder submits it.

Both logs become one sequence per pass of the kernels that read a weight. A matrix multiply is named by its
node. A norm-weight multiply is `NORM`, because the encoder fuses it into the RMS_NORM before it and logs
the norm's name. A MUL the encoder logs on its own is not counted, since the log does not say whether it
reads a weight (gemma's `inp_scaled` multiplies by a constant). A weight MUL left unfused would show up as
a difference. The encoder also logs matrix multiplies that read no weight, such as embeddinggemma's mean
pooling, so the check is that the callback sequence appears in the encoder sequence in the same order.
The script prints the encoder kernels it skipped, or names the first callback kernel that is out of order.

The callback log has a prompt pass and a decode pass. `llama-simple -n 2` logs the same two. `llama-embedding`
logs a warm-up pass and the prompt pass, both prompt-shaped, so for an embedding model the callback's decode
pass is checked against the encoder's prompt-shaped order.
"""

import re
import sys

DEBUG = re.compile(r"ggml_metal_op_encode_impl: node\[\s*\d+\] - (\S+)\s+(\S+)")
FUSE = re.compile(r"ggml_metal_op_encode_impl:\s+fuse (\d+) ops")
WEIGHT_OPS = {"MUL_MAT", "MUL_MAT_ID"}


def block(name):
    m = re.search(r"-(\d+)$", name)
    return int(m.group(1)) if m else None


def callback_passes(path):
    passes = [[]]
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "### decode step":
                passes.append([])
            elif line.startswith("ER_W\t"):
                _, op, node, *weights = line.split("\t")
                if weights == ["token_embd.weight"]:
                    continue
                passes[-1].append(node if op in WEIGHT_OPS else "NORM")
    return passes


def debug_passes(path):
    nodes = []  # [op, name, fused] in encode order
    with open(path) as f:
        for line in f:
            m = DEBUG.search(line)
            if m:
                nodes.append([m.group(1), m.group(2), 1])
                continue
            f = FUSE.search(line)
            if f and nodes:
                nodes[-1][2] = int(f.group(1))
    passes, last_block = [[]], None
    for op, name, fused in nodes:
        b = block(name)
        if b == 0 and last_block not in (None, 0):
            passes.append([])
        if b is not None:
            last_block = b
        if op in WEIGHT_OPS:
            passes[-1].append(name)
        elif op == "RMS_NORM" and fused > 1:
            passes[-1].append("NORM")
    return passes


def main():
    cb, dbg = callback_passes(sys.argv[1]), debug_passes(sys.argv[2])
    for p, (a, b) in enumerate(zip(cb, dbg)):
        # Walk the encoder sequence in order and match each callback kernel to the next equal one.
        extra, j = [], 0
        for i, want in enumerate(a):
            while j < len(b) and b[j] != want:
                extra.append(b[j])
                j += 1
            if j == len(b):
                sys.exit(f"pass {p}: callback kernel {i} ({want}) is not next in the encoder's order")
            j += 1
        extra += b[j:]
        print(f"pass {p}: match, {len(a)} weight kernels in encoder order; encoder kernels with no weight: {extra}")


main()
