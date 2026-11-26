# Stage 3 probes

Throwaway C probes behind the numbers in [the stage 3 design](../../stage3-elastic.md). Copy the folder to a scratch directory before you run them, because the scripts write `out/` next to themselves.

```
cc -O2 -o quit quit.c
cc -O2 -o now now.c
cc -O2 -framework CoreGraphics -framework CoreFoundation -o firstwin firstwin.c
cc -O2 -o holder holder.c
cc -O2 -o alloc alloc.c
cc -O2 -o sample sample.c
./quit_trials.sh
dd if=/dev/urandom of=big.bin bs=8m count=768
./swap_trials.sh big.bin 4096 control shrink control shrink control shrink control shrink
python3 -I analyze.py out
rm big.bin
```

`quit_trials.sh` opens and quits Chess five times, quitting it with an Apple Event. Every wait has a deadline. A trial whose quit fails or that misses a deadline is rejected, and the script kills Chess and the probe before the next trial and when it exits.

`swap_trials.sh` bounds the holder's warm and shrink, and rejects a trial whose holder or sampler dies or whose allocator fails. It writes the reason to `out/trial-<n>-<mode>.rejected`, kills the holder and sampler, and `analyze.py` skips the trial.
