# Warm bench: warming and evicting file pages on macOS

The Stage 2 loader ([design](../design/stage2-loader.md)) rests on two facts. First, 8 MiB buffered `pread` calls warm a cold file faster than page faults. Second, `msync(MS_INVALIDATE)` on a read-only `MAP_SHARED` mapping returns the file's pages to the free list at once, and `MADV_DONTNEED` and `munmap` do not. This bench measures both, without and with a second process that holds memory. It ports the referee probe `docs/design/probes/warm_evict.c` to Rust.


> **Correction (Greptile, #14).** The published runs time a warm path as `warm_ns + touch_ns`, leaving out the `mincore` residency check between them, which takes about 30–60 ms per GiB. `F_RDADVISE` readahead keeps working during that check, so its published rates may be optimistic by up to that much. `pread` is unaffected, because its reads complete before the call returns, and fault warming has no warm call. The code now times one continuous window (`warm_to_touch_ns`). The conclusions don't change: the bias only favours `F_RDADVISE`, which is rejected.

## Verdict

| run | `MS_INVALIDATE` frees ≥ 90% at 0 ms (need 4 of 5) | `pread`, then touch, median GiB/s (need ≥ 1.2) |
|---|---|---|
| no hog (published, `warm.json`) | **pass**, 5 of 5 | **pass**, 2.70 (1.28–2.80) |
| no hog, first run | pass, 5 of 5 | pass, 2.41 (1.42–2.78) |
| 4 GiB hog (published, `warm-hog.json`) | **pass**, 4 of 5 | **fail**, 1.15 (0.56–2.53) |
| 4 GiB hog, second run (`warm-hog-2.json`) | **fail**, 2 of 5 | pass, 1.22 (0.69–2.21) |

With no hog, both facts hold with margin. With the hog, neither holds reliably. Each hog run failed one check and passed the other. Over the 10 `pread`-warmed `MS_INVALIDATE` trials with the hog, 6 freed at least 90% at 0 ms. Over the 40 `pread` trials with the hog, the median was 1.21 GiB/s, and exactly half of the trials reached 1.2. What does hold in every trial with the hog is that the file leaves memory. `mincore` read 0% resident after `MS_INVALIDATE` in all 30 hog trials, on every warm path. The free-page shortfall coincides with the compressor shrinking during the call, so other processes probably took the memory before the call returned. See [Eviction](#eviction) below. Whether that counts as a pass is a design decision. This bench reports it and does not change the check.

## How the numbers were taken

Run it yourself with these commands:

```
cargo run --release -- bench warm --json docs/bench/warm.json
cargo run --release -- bench warm --hog 4096 --json docs/bench/warm-hog.json
```

The machine was an Apple M3 with 16 GB on macOS 26.1 (25B78). The page size is 16 KiB. Each trial used a 1 GiB file, and each of the 12 warm and evict pairs ran 5 times, so each run has 60 trials. The rounds were interleaved, so each round ran every pair once in order. A run took about 3 minutes. Every trial is in the JSON files, with the pressure level, swap, and all page counts just before the eviction and at each point after it.

Each trial runs these steps:

1. Write a fresh 1 GiB file with `F_NOCACHE`, filled with splitmix64 data.
2. Map it read-only and `MAP_SHARED`, and read `mincore`. If any page is resident, the trial is rejected. No trial in any run was rejected.
3. Warm it one way, and time the warm calls. `fault` makes no calls. `pread` reads the whole file with 8 MiB buffered `pread` calls into one buffer. `rdadvise` makes one `F_RDADVISE` call per 8 MiB.
4. Read `mincore` again. Pages missing here were brought in and taken back before use.
5. Touch the first word of every page through the mapping and check it against the data written. This is timed, with `getrusage` fault counts around it. The GiB/s figure is the file size over the warm calls plus the touch. Every touch in every run read back correct data.
6. Read `mincore` over the whole mapping, timed.
7. Evict the mapping one way, and time the call. `none` makes no call and is the control. The others are `madvise(MADV_DONTNEED)`, `munmap` and `msync(MS_INVALIDATE)`.
8. Just after the call returns, and 100 ms and 500 ms after it returns, read the system page counts and the file's residency. Residency is read through a fresh mapping, so it works after `munmap`.

Every call's result is checked, and any failure stops the run.

`--hog 4096` starts the `elastic` binary again as a second process. It fills 4 GiB of anonymous memory with incompressible data, then rewrites one word per page in a loop for the whole run, so its pages stay dirty and recently used. That is the closest stand-in here for a game that has just loaded. Its footprint was 4099 MiB at the start of every trial. 4096 MiB was the brief's target, and it is the largest size that ran: two of four attempts at it were refused because pressure reached critical while the hog filled. The bench refuses to start at critical pressure, refuses to run if the hog pushes pressure there, and stops early if a trial would start there. None of the published runs stopped early.

## Results without the hog

Pressure was `normal` at every reading. Swap used was 11748 to 12705 MiB. Free pages just before each eviction were 58 to 1116 MiB, with a median of 64.

| warm | trials | warm calls ms | touch ms | GiB/s | resident before touch | major faults/page in touch | resident after touch | mincore of the file µs |
|---|---|---|---|---|---|---|---|---|
| fault | 20 | 0 (0–0) | 1634 (1491–3461) | 0.61 (0.29–0.67) | 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 28537 (22493–42364) |
| pread | 20 | 312 (306–695) | 59 (50–121) | 2.70 (1.28–2.80) | 1.00 (1.00–1.00) | 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | 29283 (24040–38723) |
| rdadvise | 20 | 302 (300–449) | 494 (57–2423) | 1.40 (0.37–2.78) | 0.97 (0.57–1.00) | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) | 34216 (23130–47064) |

| evict | warm | call ms | resident at 0 ms | at 100 ms | at 500 ms | Δ free at 0 ms | at 100 ms | at 500 ms | freed at once |
|---|---|---|---|---|---|---|---|---|---|
| none | fault | 0.0 (0.0–0.0) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0 (0–0) | -0 (-28–14) | -1 (-58–10) | 0/5 |
| none | pread | 0.0 (0.0–0.0) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0 (0–0) | -6 (-14–9) | -5 (-11–-1) | 0/5 |
| none | rdadvise | 0.0 (0.0–0.0) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0 (0–0) | -6 (-12–6) | 3 (-11–34) | 0/5 |
| dontneed | fault | 15.7 (12.2–19.7) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1 (-2–11) | 1 (-2–78) | 1 (-3–78) | 0/5 |
| dontneed | pread | 14.4 (11.8–16.6) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | -3 (-6–2) | -6 (-17–7) | 11 (-7–28) | 0/5 |
| dontneed | rdadvise | 14.2 (11.9–21.5) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1 (0–2) | 1 (-3–19) | 1 (-6–8) | 0/5 |
| munmap | fault | 7.7 (6.6–7.8) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1 (-3–2) | 1 (-7–7) | -1 (-11–6) | 0/5 |
| munmap | pread | 6.0 (5.1–6.5) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1 (-3–1) | 0 (-5–6) | -3 (-4–15) | 0/5 |
| munmap | rdadvise | 7.4 (5.6–10.3) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0 (-3–3) | 6 (0–36) | 0 (-5–28) | 0/5 |
| ms-invalidate | fault | 64.7 (59.8–71.5) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 1026 (985–1048) | 1022 (911–1046) | 1022 (535–1040) | 5/5 |
| ms-invalidate | pread | 68.7 (59.6–84.2) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 1023 (1010–1033) | 1014 (1005–1033) | 1001 (950–1033) | 5/5 |
| ms-invalidate | rdadvise | 62.0 (40.8–72.9) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 1018 (1007–1021) | 1011 (998–1020) | 983 (929–1017) | 5/5 |

## Results with the 4 GiB hog

Pressure was `warn` or `normal`, changing from trial to trial. Swap used was 12873 to 13498 MiB. Free pages just before each eviction were 14 to 97 MiB.

| warm | trials | warm calls ms | touch ms | GiB/s | resident before touch | major faults/page in touch | resident after touch | mincore of the file µs |
|---|---|---|---|---|---|---|---|---|
| fault | 20 | 0 (0–0) | 3002 (1917–4345) | 0.33 (0.23–0.52) | 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | 1.00 (0.99–1.00) | 41999 (35581–46178) |
| pread | 20 | 695 (319–1663) | 155 (77–288) | 1.15 (0.56–2.53) | 1.00 (1.00–1.00) | 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | 42136 (34129–108843) |
| rdadvise | 20 | 301 (297–839) | 2721 (1631–5139) | 0.33 (0.18–0.51) | 0.68 (0.19–0.89) | 1.00 (1.00–1.00) | 1.00 (0.83–1.00) | 40515 (34494–48796) |

| evict | warm | call ms | resident at 0 ms | at 100 ms | at 500 ms | Δ free at 0 ms | at 100 ms | at 500 ms | freed at once |
|---|---|---|---|---|---|---|---|---|---|
| none | fault | 0.0 (0.0–0.0) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0 (0–1) | -4 (-38–1) | 0 (-18–1) | 0/5 |
| none | pread | 0.0 (0.0–0.0) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0 (-0–1) | -14 (-24–48) | 2 (-4–57) | 0/5 |
| none | rdadvise | 0.0 (0.0–0.0) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0 (0–0) | -9 (-16–13) | 10 (-5–27) | 0/5 |
| dontneed | fault | 27.8 (23.4–35.2) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | -9 (-19–5) | -1 (-44–16) | -6 (-20–1) | 0/5 |
| dontneed | pread | 25.0 (24.3–41.2) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | -2 (-5–1) | -2 (-22–8) | -1 (-48–13) | 0/5 |
| dontneed | rdadvise | 24.5 (24.3–30.3) | 1.00 (0.83–1.00) | 1.00 (0.83–1.00) | 1.00 (0.83–1.00) | -2 (-4–8) | -4 (-29–6) | -5 (-48–2) | 0/5 |
| munmap | fault | 10.1 (9.8–10.3) | 1.00 (0.99–1.00) | 1.00 (0.99–1.00) | 1.00 (0.99–1.00) | -0 (-3–10) | -1 (-11–10) | -4 (-8–10) | 0/5 |
| munmap | pread | 10.1 (7.8–15.8) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 3 (-3–8) | 3 (-38–22) | 10 (-38–54) | 0/5 |
| munmap | rdadvise | 10.1 (9.2–12.7) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (0.98–1.00) | 1 (-1–5) | 7 (-2–46) | 7 (-30–35) | 0/5 |
| ms-invalidate | fault | 101.6 (95.1–135.4) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 1013 (921–1033) | 997 (786–1023) | 929 (728–985) | 4/5 |
| ms-invalidate | pread | 110.7 (91.9–139.9) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 951 (832–1020) | 929 (655–970) | 615 (441–929) | 4/5 |
| ms-invalidate | rdadvise | 106.7 (96.9–112.0) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 949 (0–1000) | 858 (0–993) | 880 (656–923) | 3/5 |

The second hog run, `warm-hog-2.json`, had the same pressure, swap within 30 MiB and the same free pages:

| warm | trials | warm calls ms | touch ms | GiB/s | resident before touch | major faults/page in touch | resident after touch | mincore of the file µs |
|---|---|---|---|---|---|---|---|---|
| fault | 20 | 0 (0–0) | 3249 (1923–6442) | 0.31 (0.16–0.52) | 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | 1.00 (0.93–1.00) | 42461 (35669–47639) |
| pread | 20 | 702 (334–1242) | 129 (86–316) | 1.22 (0.69–2.21) | 1.00 (1.00–1.00) | 0.00 (0.00–0.00) | 1.00 (0.98–1.00) | 42582 (35504–60615) |
| rdadvise | 20 | 309 (300–509) | 2921 (2113–5253) | 0.31 (0.18–0.41) | 0.63 (0.28–0.92) | 1.00 (1.00–1.00) | 1.00 (0.98–1.00) | 40569 (36150–46020) |

| evict | warm | call ms | resident at 0 ms | at 100 ms | at 500 ms | Δ free at 0 ms | at 100 ms | at 500 ms | freed at once |
|---|---|---|---|---|---|---|---|---|---|
| none | fault | 0.0 (0.0–0.0) | 1.00 (0.92–1.00) | 1.00 (0.91–1.00) | 1.00 (0.91–1.00) | 0 (0–0) | 0 (-53–23) | -3 (-22–23) | 0/5 |
| none | pread | 0.0 (0.0–0.0) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0 (0–0) | -12 (-46–20) | -12 (-46–49) | 0/5 |
| none | rdadvise | 0.0 (0.0–0.0) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0 (0–1) | -8 (-43–-0) | -11 (-48–2) | 0/5 |
| dontneed | fault | 24.6 (19.0–36.1) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | -4 (-12–-1) | -11 (-18–-1) | -5 (-51–5) | 0/5 |
| dontneed | pread | 29.8 (24.2–59.5) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0 (-17–15) | -7 (-21–0) | -2 (-18–43) | 0/5 |
| dontneed | rdadvise | 24.0 (21.4–83.1) | 1.00 (0.91–1.00) | 1.00 (0.91–1.00) | 1.00 (0.85–1.00) | -5 (-26–0) | -7 (-27–-1) | -1 (-77–12) | 0/5 |
| munmap | fault | 9.8 (9.2–21.9) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1 (-1–1) | -8 (-16–14) | -5 (-10–49) | 0/5 |
| munmap | pread | 11.4 (8.8–12.2) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 2 (-14–10) | -0 (-22–10) | 10 (-52–58) | 0/5 |
| munmap | rdadvise | 10.7 (9.8–14.5) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0 (-7–15) | 4 (0–21) | -15 (-55–0) | 0/5 |
| ms-invalidate | fault | 103.8 (95.7–137.2) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 952 (698–989) | 945 (614–989) | 605 (504–996) | 3/5 |
| ms-invalidate | pread | 110.1 (90.8–260.2) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 892 (586–1021) | 759 (518–1001) | 626 (125–969) | 2/5 |
| ms-invalidate | rdadvise | 107.1 (98.7–128.6) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 1008 (925–1017) | 975 (832–1016) | 832 (633–974) | 5/5 |

## What each number means and what limits it

### Warm paths

- **`pread`, then touch, without the hog: 2.70 GiB/s.** The `pread` calls alone ran at 3.20 GiB/s median, from 1.44 to 3.27. That matches the 2.8 to 3.0 GiB/s of 8 MiB `F_NOCACHE` reads in the [release bench](release.md). Both use one thread with one 8 MiB request at a time, so the SSD with one request in flight is the likely limit. That is inferred from the match. This bench did not profile it or try parallel reads. The touch adds 59 ms per GiB, about 0.9 µs per page. Each page takes one fault with no I/O, which matches the 60 to 91 ms per GiB that the release bench measured for refaulting cached file pages. 3 of 20 trials ran at 1.28 to 1.36 GiB/s, because their `pread` calls took about twice as long. The cause was not found. The machine was busy (see Confounders).
- **`pread` with the hog: 1.15 and 1.22 GiB/s.** The `pread` calls alone fell to 1.42 to 1.44 GiB/s median, and the touch rose to 129 to 155 ms per GiB. Free memory stayed at 14 to 97 MiB, so the kernel had to reclaim a page, by compressing or swapping someone else's, for nearly every page the read added to the cache. That reclaim is the likely limit with the hog. It is inferred from the free-page and compressor counts, not profiled.
- **Whether the hog steals `pread`-warmed pages before use: almost never.** In all 40 hog trials of `pread`, `mincore` read 100% resident just before the touch. Only one trial took any major faults in the touch, 3 pages of 65536. After the touch, residency was at least 98.3%. The gap between the end of the reads and the touch is short, about 30 to 60 ms for the `mincore` call. This bench does not hold pages longer before touching them, so it does not show how long they would survive.
- **Page faults: 0.61 GiB/s without the hog and 0.31 to 0.33 with it.** That is 25 µs per page without the hog and 46 to 50 µs with it. Every page took one major fault. One small read at a time is the limit. The release bench measured 0.70 to 0.73 GiB/s for the same path at 512 MiB, and the referee probe measured 0.33 to 0.53.
- **`F_RDADVISE`: erratic, 1.40 (0.37–2.78) GiB/s without the hog and 0.31 to 0.33 with it.** The calls do not return at once. 128 calls took 300 ms, about the time the SSD needs for the whole file. Afterward `mincore` reported 97% of pages resident without the hog, yet the touch still took one major fault on every page and ran at fault speed in most trials. A page that `mincore` counts as resident is therefore not always ready to read. One guess is that pages with I/O still in flight count as resident. That was not tested. With the hog, only 19 to 92% of pages were resident before the touch.
- **`mincore` over the whole 1 GiB mapping: 29 ms without the hog and 42 ms with it.** That is 450 to 640 ns per page. The design guessed about 1 ms for the whole file, so this guess was off by about 30x. For the 1.28 GB fixture that is about 35 to 50 ms per full audit, and for the 4.9 GB Llama file about 135 to 190 ms.

### Eviction

Δ free is the change in free pages, not counting speculative ones, from just before the call. The `none` rows are the noise floor. Without the hog, free pages moved by -58 to +34 MiB within 500 ms when nothing was evicted. With the hog, they moved by -53 to +57 MiB.

- **`MS_INVALIDATE` without the hog: free pages rose by 1010 to 1033 MiB at 0 ms on `pread`-warmed files, 5 of 5.** All 15 trials on every warm path rose by 985 to 1048 MiB. Residency was 0% at 0, 100 and 500 ms in every trial. The call took 69 ms per GiB, from 60 to 84. The design assumed 27 ms per GiB, so the call is about 2.5x slower than that. The design's estimate of 110 ms for a 4 GiB shrink becomes about 280 ms.
- **`MS_INVALIDATE` with the hog: residency 0% in 30 of 30 trials, but free pages rose by 586 to 1021 MiB at 0 ms on `pread`-warmed files.** 6 of 10 trials reached 90%. The call took 91 to 260 ms, median 110 ms, so it is about 60% slower with the hog. The free-page shortfall is not the file staying in memory, since `mincore` reads 0. In 9 of the 10 `pread` trials, the compressor shrank by 74 to 247 MiB between the call and the 0 ms snapshot. In the 10th, the slowest at 260 ms, free pages rose only 586 MiB, and the compressor grew by 115 MiB instead. Without the hog, the compressor moved by 0 to 4 MiB in the same window. So other processes, probably decompressing or faulting in their own pages, took part of the freed memory while the call was still running. This is inferred from system-wide counters, which cannot say which process got the pages. By 500 ms the rise had fallen to a median of 615 to 626 MiB. That decay is what a co-running process taking memory looks like, which is the goal of Stage 3. The 0 ms free-page check cannot tell that apart from memory that was never freed, but `mincore` can.

  | `pread`-warmed `MS_INVALIDATE`, hog | call ms | Δ free | Δ inactive | Δ active | Δ compressor |
  |---|---|---|---|---|---|
  | run 1 | 92 to 140 | +832 to +1020 | -328 to -471 | -317 to -469 | -74 to -221 |
  | run 2 | 91 to 260 | +586 to +1021 | -335 to -447 | -321 to -447 | -247 to +115 |
  | no hog | 60 to 84 | +1010 to +1033 | -514 to -1024 | +2 to -515 | -4 to 0 |

  Deltas are in MiB, at 0 ms. In the no-hog run the file's pages left the inactive queue, the active queue, or a mix of both, and free pages gained all of them.
- **`MADV_DONTNEED`: the pages stay in RAM.** In 43 of 45 trials across the three runs, residency stayed at 98% or more at every point, and free pages stayed within the noise. The other two were hog trials on `rdadvise`-warmed files, at 83% and 85%. The call took 14 ms per GiB (12–22) without the hog and 25 to 26 ms with it. This is what the design says.
- **`munmap`: the pages stay in the file cache.** Residency stayed at 98% or more in all 45 trials, and free pages stayed within the noise. The call took 7 ms per GiB (5–10) without the hog and 10 ms with it.

## Confounders

- The machine was busy. League of Legends was running, along with `mediaanalysisd` at up to 88% CPU, WindowServer, and other agents' sessions. The load average was 5.2 to 10.8 on 8 cores. Swap used was 9.7 to 13.5 GiB, and the compressor held 1.8 to 7.3 GB. Interleaving spreads that noise across every pair, but the ranges are wide because of it.
- The hog keeps one core busy rewriting its pages. The slowdown with the hog therefore mixes memory contention with CPU contention. Most of it is in the `pread` calls, which wait on I/O and page allocation, not on the CPU.
- The hog's 4 GiB pushed other processes into swap before the trials began. Swap grew by about 3 GB over the first hog attempts. That state carried into the later runs, including the published no-hog run, which ran between the two hog runs.
- System page counts are system-wide. The `none` rows bound how much other processes moved them.
- `getrusage` counts only `vm_fault` faults.
- The first no-hog run used a build without the `mincore` timing. Every other column is the same code. It ran at `warn` pressure with 9.7 to 9.9 GiB of swap used, and gave the same picture: `MS_INVALIDATE` freed 1020 to 1035 MiB at 0 ms on `pread`-warmed files, 5 of 5. That run is not committed.
- CI runs on a different Mac, so the smoke test in `tests/bench_warm.rs` checks behavior only. It runs every pair at 16 MiB beside a 32 MiB hog, and checks residency invariants: `MS_INVALIDATE` reads 0, and `none`, `MADV_DONTNEED` and `munmap` read 100%.

## Implications for Stage 2

- On a machine with no co-running hog, both design facts hold with margin. `pread`, then touch, ran at 2.7 GiB/s, and `MS_INVALIDATE` freed the whole file at once.
- With a 4 GiB hog writing its memory, the design check fails as written. Each hog run failed a different half of it. The pass or fail of `pread` sits on the threshold. The pass or fail of `MS_INVALIDATE` depends on whether freed pages are counted before another process takes them. That choice belongs to the design, not to this PR.
- `MS_INVALIDATE` is the only call that took the file out of RAM, in all 45 trials of the three committed runs. After `MADV_DONTNEED` or `munmap`, at least 83% of the file stayed resident in every trial, and 98% in all but two.
- `audit()` is not cheap. A full `mincore` costs about 29 to 42 ms per GiB, not 1 ms per file.
- An `MS_INVALIDATE` costs 69 to 110 ms per GiB, not 27. Holding the ledger lock during it, as section 1 of the design plans, holds the lock about 3 to 4x longer than the design assumed.
- Do not trust `mincore` after `F_RDADVISE`. Pages it reports resident can still take major faults.
