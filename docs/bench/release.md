# Release bench: giving memory back on macOS

Stage 1b asks how fast a process can give memory back on macOS, by which mechanism, and what it costs to get the memory back. The Stage 2 loader design is chosen from these numbers.

## How the numbers were taken

Run it yourself with this command:

```
cargo run --release -- bench release --json docs/bench/release.json
```

The machine was an Apple M3 with 16 GB on macOS 26.1 (25B78). The page size is 16 KiB. Each trial used a 512 MiB region and each mechanism ran 5 times. The rounds were interleaved, so each round ran every mechanism once in order. The full run took about 37 s. Every trial is in [`release.json`](release.json), with the pressure level, swap, footprint and page counts at each step.

The machine was not idle. Pressure was `warn` at every snapshot of every trial. Swap used was 7439 to 7447 MiB of 8192 MiB. The compressor held up to 6.6 GB, and free pages sat near 66 MiB. The load average was 2.8 to 4.3 on 8 cores, from WindowServer, Spotify, the terminal and other agents' sessions.

Each trial runs these steps:

1. Fill the region. Anonymous memory gets incompressible, non-zero splitmix64 data in every word. The file is written with `F_NOCACHE`, read once with 8 MiB `read()` calls and `F_NOCACHE`, mapped read-only, then read through the mapping at one word per page.
2. Time the release call alone.
3. Take snapshots of the footprint and the system page counts just after the call returns, then 100 ms and 500 ms after it returns.
4. Make the region usable again with `mmap`, `MADV_FREE_REUSE` or `VM_PURGABLE_NONVOLATILE`. This is the reuse call, and it is timed.
5. Touch one word per page again. Anonymous pages are read, checked against the old data, and written. File pages are read and checked. This is the refault, timed with `getrusage` fault counts around it. `mincore` reports residency just before it.
6. Run the same pass again at once. This is the retouch.

`control` fills a region and releases nothing. It gives the noise floor for the page counts and the cost of a refault with no faults.

## Results

Release. Cells are median (min–max). Page deltas are from just before the release call.

| mechanism | release call µs | footprint grew MiB | footprint dropped MiB | Δ free MiB at 0 ms | Δ free at 100 ms | Δ free at 500 ms | Δ free+spec+inactive+purgeable at 500 ms | Δ compressor at 500 ms | Δ purgeable at 500 ms |
|---|---|---|---|---|---|---|---|---|---|
| control | 0.0 (0.0–0.0) | 512 (512–512) | 0 (0–0) | 0 (0–0) | 0 (0–7) | -6 (-514–46) | -330 (-501–17) | 16 (-4–78) | 0 (-0–45) |
| munmap | 8349.9 (7677.2–13323.2) | 512 (512–512) | 512 (512–512) | 0 (0–535) | 0 (0–516) | 117 (0–517) | 177 (0–489) | -1 (-221–0) | 0 (0–1) |
| dontneed | 5464.0 (4895.5–10826.8) | 512 (512–512) | 0 (0–0) | 0 (0–0) | 0 (-511–0) | -28 (-512–0) | -40 (-374–341) | 0 (-102–113) | 0 (-40–49) |
| free | 9777.5 (6858.8–23650.5) | 512 (512–512) | 0 (0–0) | 0 (0–21) | 0 (-510–22) | 0 (-514–16) | 0 (-118–377) | -1 (-68–0) | 0 (-22–0) |
| free-reusable | 12219.3 (5903.6–16052.7) | 512 (512–512) | 512 (512–512) | 0 (0–39) | 2 (0–37) | 15 (-527–28) | -140 (-344–47) | 9 (-18–610) | 0 (-0–32) |
| purgeable | 4.5 (3.6–39.4) | 512 (512–512) | 512 (512–512) | 0 (0–0) | -1 (-8–0) | 483 (-1–502) | 362 (255–514) | -19 (-99–0) | 0 (-8–512) |
| file-munmap | 2982.5 (2411.6–4234.8) | 0 (0–0) | 0 (0–0) | 0 (0–14) | 7 (-6–14) | 7 (-5–9) | -1 (-4–55) | -1 (-45–6) | 0 (0–16) |
| file-dontneed | 5782.2 (5179.8–6596.8) | 0 (0–0) | 0 (0–0) | 0 (-3–4) | 4 (0–33) | 6 (4–19) | 303 (14–500) | 12 (-4–79) | 0 (-18–0) |

Getting it back. The refault touches one word per page; ms/GiB counts the reuse call too.

| mechanism | reuse call µs | refault ms | retouch ms | reuse + refault ms/GiB | faults/page minor, major | pages survived | purged trials | resident before refault | file read() F_NOCACHE GiB/s | file first mmap read GiB/s | major faults/page in it | resident before it |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | – | 15.6 (3.9–59.8) | 1.2 (0.9–1.7) | 31 (8–120) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | – | – | – | – |
| munmap | 12.1 (4.0–22.0) | 65.5 (40.0–111.2) | 10.1 (3.0–42.4) | 131 (80–222) | 1.00 (1.00–1.00), 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | – | 0.00 (0.00–0.00) | – | – | – | – |
| dontneed | – | 44.4 (39.3–54.6) | 0.8 (0.5–1.0) | 89 (79–109) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | – | – | – | – |
| free | – | 66.0 (57.1–153.6) | 0.6 (0.4–50.0) | 132 (114–307) | 0.00 (0.00–1.00), 0.00 (0.00–0.00) | 1.00 (0.00–1.00) | – | 1.00 (0.18–1.00) | – | – | – | – |
| free-reusable | 40302.5 (32790.1–44352.6) | 2.0 (1.1–3.6) | 0.7 (0.4–1.0) | 88 (68–93) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | – | – | – | – |
| purgeable | 10.0 (4.4–17.7) | 58.2 (18.3–69.3) | 9.5 (0.9–22.8) | 116 (37–139) | 1.00 (0.00–1.00), 0.00 (0.00–0.00) | 0.00 (0.00–1.00) | 4/5 | 0.00 (0.00–1.00) | – | – | – | – |
| file-munmap | 75.1 (44.2–413.5) | 39.9 (38.0–42.6) | 0.4 (0.3–0.6) | 81 (76–85) | 1.00 (1.00–1.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | 2.77 (2.75–2.84) | 0.73 (0.70–0.74) | 1.00 (1.00–1.00) | 0.00 (0.00–0.00) |
| file-dontneed | – | 45.7 (43.9–46.7) | 0.3 (0.2–0.5) | 91 (88–93) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | 2.97 (2.87–3.07) | 0.70 (0.65–0.72) | 1.00 (1.00–1.00) | 0.00 (0.00–0.00) |

An earlier run, before the `read()` column existed, gave the same picture. In it, `munmap` took 9.6 ms, `MADV_FREE_REUSE` took 43.0 ms, the cold mapped read ran at 0.73 GiB/s, and the purgeable region was purged in 4 of 5 trials.

### Rerun with corrected settle timing

The previous published run timed the 100 ms and 500 ms snapshots from before the release call, not from when it returned. Each snapshot came early by the length of the call. The longest call in that run took 13.5 ms, so its "100 ms" snapshots came 86 to 100 ms after the call returned. No call took longer than 100 ms, so no wait was skipped. The bench now times both waits from the return, and the tables above come from a rerun at the same settings.

To separate the fix from the machine, the old and new builds ran alternately, twice each, just before this rerun. The tables above are the second new run, chosen before any run started. The settle columns are bimodal per trial. Freed memory either shows up as about 512 MiB of free pages or does not show up at all. The medians flip between those values from run to run on both builds:

| run | `munmap` Δ free at 100 ms | `munmap` Δ free at 500 ms | `purgeable` Δ free at 500 ms | purged trials |
|---|---|---|---|---|
| old build, run 1 | 0 | 480 | 2 | 5/5 |
| new build, run 1 | 500 | 374 | 0 | 3/5 |
| old build, run 2 | 0 | 0 | 0 | 4/5 |
| new build, run 2 (published) | 0 | 117 | 483 | 4/5 |

A shift of at most 24 ms cannot be seen under swings of 500 MiB, so the fix changed no conclusion. Against the previous published run, the medians of the settle columns moved as follows, in MiB:

| mechanism | Δ free at 100 ms | Δ free at 500 ms | Δ reclaimable sum at 500 ms | Δ compressor at 500 ms | Δ purgeable at 500 ms |
|---|---|---|---|---|---|
| control | 0 → 0 | 0 → -6 | 0 → -330 | 22 → 16 | 0 → 0 |
| munmap | 491 → 0 | 505 → 117 | 371 → 177 | -2 → -1 | 11 → 0 |
| dontneed | 0 → 0 | -2 → -28 | 99 → -40 | 0 → 0 | 0 → 0 |
| free | 0 → 0 | -4 → 0 | 103 → 0 | -8 → -1 | 0 → 0 |
| free-reusable | 0 → 2 | -8 → 15 | -242 → -140 | -22 → 9 | 0 → 0 |
| purgeable | 0 → -1 | 0 → 483 | 0 → 362 | 0 → -19 | 1 → 0 |
| file-munmap | -2 → 7 | 10 → 7 | 0 → -1 | 0 → -1 | 0 → 0 |
| file-dontneed | 2 → 4 | 0 → 6 | 489 → 303 | -11 → 12 | 0 → 0 |

Other columns moved too, on both builds, so the machine moved them, not the fix. Swap used rose from 6573 MiB to about 7440 MiB between the runs. Release-call medians stayed inside the previous run's ranges or near them. `munmap` took 7.6 to 9.4 ms across the four runs, against 7.3 ms before. The `control` refault fell from 34.7 ms to 15.6 to 29.6 ms. The purgeable refault rose from 34.7 ms to 52 to 58 ms, because more trials were purged and each purged trial zero-fills. The file `munmap` refault rose from 29.9 ms to 38 to 40 ms. The footprint columns did not change.

## What each number means and what limits it

### Release call

All calls are timed with `Instant`, which uses `mach_absolute_time` at 41.7 ns per tick. The smallest number, 3.6 µs for purgeable, is 86 ticks, so timer resolution does not matter here.

- `munmap` takes 8.3 ms per 512 MiB, about 16 ms per GiB. The kernel frees 32768 pages, about 250 ns per page. The cost scales with the page count.
- `MADV_DONTNEED`, `MADV_FREE` and `MADV_FREE_REUSABLE` take 5.5, 9.8 and 12.2 ms. Their ranges overlap, and in the previous run each took 6 to 7 ms. They also walk every page.
- Purgeable `VM_PURGABLE_VOLATILE` takes 4.5 µs. It changes the state of one VM object and touches no page, so its cost does not grow with size.
- The file `munmap` takes 3.0 ms and the file `MADV_DONTNEED` takes 5.8 ms. Clean pages need no accounting change at unmap, which may explain why the file `munmap` is cheaper than the anonymous one. That is a guess.

### Footprint

`footprint grew` proves the work happened. Every anonymous trial grew the footprint by 512 MiB. The footprint is exact for this process, so its numbers have no noise.

- `munmap`, `free-reusable` and `purgeable` drop the footprint by the full 512 MiB at once. For purgeable memory, the drop happens whether or not the kernel later purges the region. In the trials that kept their contents, the footprint still dropped by 512 MiB.
- `MADV_DONTNEED` leaves the footprint unchanged for at least 500 ms, and every page still held its data at the refault. `MADV_FREE` did the same in 4 of 5 trials. In the fifth, the footprint was unchanged at 100 ms and 421 MiB lower at 500 ms. Only 18% of its pages were resident before the refault, and no page held its data. The kernel reclaimed the pages, which `MADV_FREE` allows. That happened in 1 of the 25 `MADV_FREE` trials across the previous published run and the four runs above.

**The file hypothesis holds.** Reading all 512 MiB of the mapped file grew the footprint by 0 MiB in all 10 file trials. Each of the 32768 pages took a major fault, and the data checked out, so the reads did happen. Clean file-backed pages are not charged to `phys_footprint`. Mapped weights cost the process nothing in footprint, and only dirty anonymous memory needs an active release to lower it.

### System page counts

These numbers say when the system has the memory. They are the weakest numbers here, because other processes move the same counters. In `control`, which frees nothing, the sum of free, speculative, inactive and purgeable pages moved anywhere from -501 MiB to +17 MiB within 500 ms. Free pages alone moved from -514 MiB to +46 MiB. Read a delta as real only when it stands outside those ranges in most trials.

- `munmap` gives the pages to the free list. Free pages rose by 516 and 535 MiB at 0 ms in 2 of 5 trials. In one of those, the rise had fallen to 117 MiB by 500 ms. In a third trial, free pages did not move at 0 or 100 ms and rose by 517 MiB at 500 ms. In the other 2, free pages did not move within 500 ms, though the footprint fell by 512 MiB at the call. The counters cannot say whether the kernel freed those pages late or another process took them first.
- Purgeable memory is purged later, when the kernel decides. Under `warn`, the region was purged in 4 of 5 trials by the time the bench made it nonvolatile, just after the 500 ms snapshot. The previous published run purged 3 of 5, and the earlier run 4 of 5. In all 4 purged trials here, free pages rose by 473 to 502 MiB between the 100 ms and 500 ms snapshots. That is consistent with each purge landing 100 to 500 ms after the call, but it is not a measured purge time: the snapshots are system-wide, and the region's purge state is checked only once, after the 500 ms snapshot. An earlier purge whose pages another process took first would read the same. In 3 trials the purgeable count rose by 512 MiB at the call. It fell back by 500 ms in the 2 of those that were purged and stayed up in the one that was not. In the previous run, some purged trials moved no counter at all. Polling `VM_PURGABLE_GET_STATE` would time the purge more finely, and this bench does not do that.
- File `MADV_DONTNEED` moves the pages to the inactive queue. Inactive pages rose by 509 to 514 MiB at 0 ms in 4 of 5 trials, and by 478 MiB at 500 ms in the fifth. In the previous run they rose at 0 ms in all 5. By 500 ms the system had reclaimed part of them in most trials, and all of them in one. The median rise in the reclaimable sum at 500 ms is 303 MiB. File `munmap` moved nothing. The pages stay in the buffer cache as before.
- `MADV_FREE_REUSABLE` moved no counter beyond the noise, except the compressor in one trial. Its footprint drop is accounting. The pages stay resident until pageout takes them, and nothing in 500 ms did.
- Compressor medians stayed within 20 MiB of zero for every mechanism. Single trials swung further, up to +609 MiB in one `MADV_FREE_REUSABLE` trial. That trial's data was still resident at the refault, with no faults, so the compressed memory belonged to other processes.

This bench does not measure how fast another process can allocate memory after a release. That is the number Stage 3 needs, and it needs a second process.

### Getting it back

The refault touches one word per 16 KiB page, so it measures fault and page-walk costs, not memory bandwidth. A reader that consumes whole pages pays bandwidth on top. The `reuse + refault ms/GiB` column adds the reuse call.

- `control` refaults in 15.6 ms per 512 MiB with zero counted faults, from 3.9 to 59.8 ms. That is the floor of touching 32768 cold pages, about 0.5 µs each. The previous run measured 34.7 ms. The retouch takes 1.2 ms, so the cost goes away once the TLB and caches are warm. Part of the floor may be arm64 access-flag faults, which the kernel takes to track page references and which `getrusage` does not count. That is a guess. Counting them needs `dtrace` or `kperf` and root. Every other refault number includes this floor.
- `munmap` refaults at 131 ms per GiB, with one minor fault per page. Each fault zero-fills a fresh 16 KiB page. The data is gone. The retouch after it takes 10 ms, not 1.2 ms. Zero-filling 512 MiB likely pushed the touched words out of the caches, but that is a guess.
- Purgeable memory has two outcomes. When the kernel purged it, the refault took 51 to 69 ms per 512 MiB with one zero-fill fault per page, and the data was gone. When it was not purged, the refault took 18 ms with no faults, and every page survived.
- `MADV_FREE_REUSABLE` moves the cost into `MADV_FREE_REUSE`, which took 40 ms per 512 MiB, from 33 to 44 ms. The refault after it takes about 2 ms, below the control floor, presumably because the reuse call already walked the page tables. The total is 88 ms per GiB, and the data survived in every trial.
- `MADV_DONTNEED` refaults with no counted faults and all data intact, and so does `MADV_FREE` when the kernel did not reclaim it. `MADV_FREE` costs 66 ms per 512 MiB against 16 ms for the control. The ranges overlap only at the control's slowest trial. The kernel likely cleared the pages' reference or dirty state. That is a guess.
- File pages after `munmap` come back from the buffer cache, not from SSD. `mincore` reported every page resident before the refault, and the refault took one minor fault and no major faults per page. The cost is 81 ms per GiB, including the 75 µs `mmap`. After file `MADV_DONTNEED`, the refault took no counted faults and 91 ms per GiB.

### Reading from SSD

`purge` needs root, so the bench keeps the file out of the cache another way. It writes the file with `F_NOCACHE` and reads it with `F_NOCACHE` before mapping it. `mincore` reported 0 of 32768 pages resident before the first mapped read in all 10 trials. Each of those reads took one major fault per page. Both SSD numbers below therefore come from the SSD.

- 8 MiB `read()` calls with `F_NOCACHE` ran at 2.8 to 3.0 GiB/s, about 360 ms per GiB, from 2.75 to 3.07 GiB/s. One thread issued one 8 MiB request at a time. The SSD is the likely limit, but this bench did not try larger or parallel requests, so that is not proven.
- Page faults on the cold mapping ran at 0.70 to 0.73 GiB/s, about 1.4 s per GiB. Every 16 KiB page waited on its own I/O, about 21 µs each. The limit is one small I/O at a time, not the SSD's bandwidth. This bench did not try `MADV_WILLNEED` or `MADV_SEQUENTIAL`, which may change that.

## Confounders

- Pressure was `warn` for the whole run, with 7.4 GiB of 8 GiB swap used and a full compressor. The system wants memory, so it purges volatile memory quickly and takes freed pages at once. On an idle machine, purgeable regions may stay unpurged far longer, and free-page rises would be cleaner.
- Swap moved by 8 MiB during the run, and the compressor medians stayed in the noise. Our 512 MiB of fill did not push the system into visible swapping.
- Other processes move the system counters. The `control` row bounds how much.
- The load average was 2.8 to 4.3 on 8 cores. Release and refault times vary by 2x to 4x between trials, and the `control` refault by 15x. The ranges in the tables show it.
- `getrusage` counts only `vm_fault` faults, not access-flag faults handled in `pmap`. A refault with zero counted faults can still take faults.
- CI runs on a different Mac, so the smoke test in `tests/bench_release.rs` checks behavior only.

## Implications for Stage 2

- **Weights should be read-only file mappings.** They cost 0 bytes of footprint however much is touched, and the kernel can drop them without writing anything. To push them out ahead of a game, call `madvise(MADV_DONTNEED)` on the mapping. It takes about 12 ms per GiB. In 9 of 10 trials across both published runs, it moved every page to the inactive queue before it returned. The kernel reclaims that queue first. In the tenth trial, the pages reached it within 500 ms. `munmap` alone leaves them in the buffer cache.
- **Do not load cold weights through page faults.** Faults read 0.70 to 0.73 GiB/s. Large `read()` calls reached 2.8 GiB/s. The loader should warm the cache with large reads, or with `MADV_WILLNEED` if a measurement shows it matches, and serve from the mapping after that. A warm refault from the cache costs 60 to 91 ms per GiB across both published runs.
- **KV cache needs an active release.** Use `MADV_DONTNEED` and nothing changes within 500 ms. `MADV_FREE` gave memory back in 1 of 25 trials, so it cannot be relied on either. Two mechanisms work:
  - `munmap`, when the memory must be free before the game loads. The call takes 14 to 17 ms per GiB. The footprint drops by the full size at once. In the previous run, free pages had risen by 500 ms in all 5 trials. In this run, with 870 MiB more swap in use, they rose within 500 ms in 3 of 5 trials, and other processes may have taken the rest first. Getting it back costs about 131 ms per GiB of zero-fill, and the KV cache must be recomputed.
  - Purgeable memory, when losing the KV cache is acceptable and the kernel may decide. The call takes about 4 µs at any size and drops the footprint at once. The memory reaches the system only when the kernel purges it. Under `warn` that happened within about 500 ms in 11 of 15 trials across three runs. In this run, free pages rose between the 100 and 500 ms snapshots in every purged trial. That fits a purge in that window but doesn't time it, since the counters are system-wide and the purge state is read only once, after 500 ms. If the region was not purged, it comes back in 31 to 37 ms per GiB with its data.
- `MADV_FREE_REUSABLE` keeps the data and drops the footprint, but nothing visible reached the system within 500 ms, and reuse costs about 88 ms per GiB. Choose it only if a Stage 3 test shows another process gets those pages fast.
- Refault cost per GiB, with the touch floor of 31 to 69 ms per GiB included:

  | source | cost per GiB |
  |---|---|
  | file page in the buffer cache | 60 to 91 ms |
  | anonymous zero-fill after `munmap` or a purge | about 130 ms |
  | SSD, 8 MiB `read()` | about 360 ms |
  | SSD, page faults on a mapping | about 1.4 s |
