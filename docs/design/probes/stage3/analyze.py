"""Usage: python3 -I analyze.py <out dir>. One line per trial: idle swap drift (max-min over the
5 s idle window), swap growth over the alloc window (max during alloc minus value at alloc start),
compressor change, min free, pressure levels seen. A trial with a .rejected file prints its reason
instead."""
import glob, os, re, sys

out = sys.argv[1]
for marks in sorted(glob.glob(os.path.join(out, "trial-*.marks")), key=lambda p: int(re.search(r"trial-(\d+)", p)[1])):
    base = marks[:-6]
    if os.path.exists(base + ".rejected"):
        print(os.path.basename(base), "rejected:", open(base + ".rejected").read().strip())
        continue
    m = dict(l.split() for l in open(marks))
    m = {k: int(v) for k, v in m.items()}
    s = [tuple(map(int, l.split())) for l in open(base + ".samples") if l.strip()]
    idle = [x for x in s if m["idle_start"] <= x[0] <= m["idle_start"] + 5000]
    a0, a1 = m["alloc_start"], m["alloc_end"]
    before = [x for x in s if x[0] <= a0][-1]
    during = [x for x in s if a0 <= x[0] <= a1 + 2000]
    holder = open(base + ".holder").read().split("\n") if os.path.exists(base + ".holder") else []
    alloc = open(base + ".alloc").read().strip()
    ticks = [l.split() for l in holder if l.startswith("t ")]
    pre = [t for t in ticks if int(t[1]) <= a0]
    dur = [t for t in ticks if a0 <= int(t[1]) <= a1]
    if pre:
        alloc += f" holder_incore_at_alloc={pre[-1][3]}MiB"
    if dur:
        alloc += f" holder_rewarmed_during_alloc={sum(int(t[6]) for t in dur)}MiB min_incore_during={min(int(t[3]) for t in dur)}"
    holder = [h for h in holder if not h.startswith("t ")]
    print(
        os.path.basename(base),
        f"idle_drift={max(x[1] for x in idle) - min(x[1] for x in idle)}MiB",
        f"swap_at_alloc={before[1]}",
        f"swap_growth={max(x[1] for x in during) - before[1]}MiB",
        f"swap_end_delta={during[-1][1] - before[1]}",
        f"compressor_delta={during[-1][3] - before[3]}",
        f"free_before={before[2]}",
        f"levels={sorted(set(x[4] for x in s))}",
        alloc,
        " | ".join(h for h in holder if h),
    )
