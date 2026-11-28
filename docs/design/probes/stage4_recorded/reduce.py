"""Reduce a patched llama-eval-callback log to the weight order the prefetch generator models.

Usage: python3 -I reduce.py <model.gguf name> <log> > src/bench/prefetch/recorded/<model>.txt
`record.sh` beside this file builds llama.cpp, records all three models and runs this.

The log has one `ER_W` line per computed node that reads a weight, in compute order, and a
`### decode step` line between the prompt ubatch and the decode step. Each pass becomes its
weight tensors in order, one per line, with each node's weights counted once and
`token_embd.weight` left out, as the generator leaves it out. A weight read by two nodes in one
pass is an error, because the generator models one access per tensor per pass.
"""

import sys

COMMIT = "9fa7a33cbbba2400eeb773a475038bc49e4dbe16"
SKIP = "token_embd.weight"


def reduce(lines):
    passes = {"prompt": [], "decode": []}
    current = "prompt"
    for line in lines:
        line = line.rstrip("\n")
        if line == "### decode step":
            current = "decode"
        elif line.startswith("ER_W\t"):
            _, op, node, *weights = line.split("\t")
            for w in dict.fromkeys(weights):
                if w == SKIP:
                    continue
                if w in passes[current]:
                    sys.exit(f"{w} read twice in the {current} pass (node {node}, {op})")
                passes[current].append(w)
    if not passes["decode"]:
        sys.exit("no decode step in the log: run with ER_DECODE=1")
    return passes


def main():
    model, log = sys.argv[1], sys.argv[2]
    with open(log) as f:
        passes = reduce(f)
    print(f"# llama.cpp {COMMIT[:12]}, llama-eval-callback with eval-callback.patch, Metal backend, all layers offloaded")
    print(f"# {model}")
    for name, weights in passes.items():
        print(f"# pass {name}")
        print("\n".join(weights))


main()
