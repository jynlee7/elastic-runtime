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

`quit_trials.sh` opens and quits Chess five times. It quits Chess with an Apple Event and kills it if it is still running at the end.
