"""Check that the eval-callback log orders a block's weights the way the Metal encoder does.

Usage: python3 -I encode_order.py <callback log> <graph debug log>

The callback log comes from the patched `llama-eval-callback` with `ER_WEIGHTS=1`. With a callback set,
the scheduler computes each node as its own graph, so Metal neither fuses nor runs nodes concurrently. The
graph debug log comes from a run with no callback (`llama-simple`, or `llama-embedding` for the embedding
models) and `GGML_METAL_GRAPH_DEBUG=2`. That run is a normal run, and its log lists every kernel in the
order the encoder submits it.

Both logs become one sequence per pass of the kernels that read a weight. A matrix multiply is named by its
node. A norm-weight multiply is fused into the RMS_NORM before it, and the encoder logs only the norm's
name, so it becomes `NORM`. The Q and K norms are the ones Metal reorders, so they keep their identity:
the callback names them by weight, and the encoder log names the norm's input (`src0`, `Qcur-N` or
`Kcur-N`) at debug level 2. They become `NORM:q` and `NORM:k`. A MUL the encoder logs on its own is not counted, since the log does not say whether it
reads a weight (gemma's `inp_scaled` multiplies by a constant). A weight MUL left unfused would show up as
a difference. The encoder also logs matrix multiplies that read no weight, such as embeddinggemma's mean
pooling, so the check is that the callback sequence appears in the encoder sequence in the same order.
The script prints the encoder kernels it skipped, or names the first callback kernel that is out of order.

Each log must hold exactly two nonempty passes. The callback log has a prompt pass and a decode pass. `llama-simple -n 2` logs the same two. `llama-embedding`
logs a warm-up pass and the prompt pass, both prompt-shaped, so for an embedding model the callback's decode
pass is checked against the encoder's prompt-shaped order.
"""

import re
import sys

DEBUG = re.compile(r"ggml_metal_op_encode_impl: node\[\s*\d+\] - (\S+)\s+(\S+)")
FUSE = re.compile(r"ggml_metal_op_encode_impl:\s+fuse (\d+) ops")
SRC0 = re.compile(r"ggml_metal_op_encode_impl: src0 - .*\], [01], (\S+)")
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
                if op in WEIGHT_OPS:
                    passes[-1].append(node)
                elif weights[0].endswith(".attn_q_norm.weight"):
                    passes[-1].append("NORM:q")
                elif weights[0].endswith(".attn_k_norm.weight"):
                    passes[-1].append("NORM:k")
                else:
                    passes[-1].append("NORM")
    return passes


def debug_passes(path):
    nodes = []  # [op, name, fused, src0] in encode order
    with open(path) as f:
        for line in f:
            m = DEBUG.search(line)
            if m:
                nodes.append([m.group(1), m.group(2), 1, ""])
            elif nodes and (f := FUSE.search(line)):
                nodes[-1][2] = int(f.group(1))
            elif nodes and (src := SRC0.search(line)):
                nodes[-1][3] = src.group(1)
    passes, last_block = [[]], None
    for op, name, fused, src0 in nodes:
        b = block(name)
        if b == 0 and last_block not in (None, 0):
            passes.append([])
        if b is not None:
            last_block = b
        if op in WEIGHT_OPS:
            passes[-1].append(name)
        elif op == "RMS_NORM" and fused > 1:
            passes[-1].append({"Qcur": "NORM:q", "Kcur": "NORM:k"}.get(src0.split("-")[0], "NORM"))
    return passes


def check(cb, dbg):
    """One line per pass, or SystemExit naming the first problem."""
    for name, log in (("callback", cb), ("encoder", dbg)):
        if len(log) != 2 or not all(log):
            sys.exit(f"the {name} log has passes of {[len(p) for p in log]} weight kernels, not two nonempty passes")
    out = []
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
        out.append(f"pass {p}: match, {len(a)} weight kernels in encoder order; encoder kernels with no weight: {extra}")
    return out


def main():
    print("\n".join(check(callback_passes(sys.argv[1]), debug_passes(sys.argv[2]))))


if __name__ == "__main__":
    main()
