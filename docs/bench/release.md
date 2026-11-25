# Release bench: giving memory back on macOS

Stage 1b asks how fast a process can give memory back on macOS, by which mechanism, and what it costs to get the memory back. The Stage 2 loader design is chosen from these numbers.

## How the numbers were taken

Run it yourself with this command:

```
cargo run --release -- bench release --json docs/bench/release.json
```

The machine was an Apple M3 with 16 GB on macOS 26.1 (25B78). The page size is 16 KiB. Each trial used a 512 MiB region and each mechanism ran 5 times. The rounds were interleaved, so each round ran every mechanism once in order. The full run took about 35 s. Every trial is in [`release.json`](release.json), with the pressure level, swap, footprint and page counts at each step.

The machine was not idle. Pressure was `warn` before and after every trial. Swap used was 6573 MiB throughout. The compressor held about 6.9 GB, and free pages sat near 60 MiB. The load average was about 3 on 8 cores, from WindowServer, Spotify, the terminal and other agents' builds.

Each trial runs these steps:

1. Fill the region. Anonymous memory gets incompressible, non-zero splitmix64 data in every word. The file is written with `F_NOCACHE`, read once with 8 MiB `read()` calls and `F_NOCACHE`, mapped read-only, then read through the mapping at one word per page.
2. Time the release call alone.
3. Take snapshots of the footprint and the system page counts just after the call, then at 100 ms and 500 ms.
4. Make the region usable again with `mmap`, `MADV_FREE_REUSE` or `VM_PURGABLE_NONVOLATILE`. This is the reuse call, and it is timed.
5. Touch one word per page again. Anonymous pages are read, checked against the old data, and written. File pages are read and checked. This is the refault, timed with `getrusage` fault counts around it. `mincore` reports residency just before it.
6. Run the same pass again at once. This is the retouch.

`control` fills a region and releases nothing. It gives the noise floor for the page counts and the cost of a refault with no faults.

## Results

Release. Cells are median (min–max). Page deltas are from just before the release call.

| mechanism | release call µs | footprint grew MiB | footprint dropped MiB | Δ free MiB at 0 ms | Δ free at 100 ms | Δ free at 500 ms | Δ free+spec+inactive+purgeable at 500 ms | Δ compressor at 500 ms | Δ purgeable at 500 ms |
|---|---|---|---|---|---|---|---|---|---|
| control | 0.0 (0.0–0.1) | 512 (512–512) | 0 (0–0) | 0 (0–0) | 0 (0–32) | 0 (-2–32) | 0 (-615–67) | 22 (-58–134) | 0 (0–1) |
| munmap | 7286.2 (6226.2–11783.5) | 512 (512–512) | 512 (512–512) | 505 (0–527) | 491 (0–505) | 505 (432–543) | 371 (234–475) | -2 (-52–49) | 11 (0–100) |
| dontneed | 6874.0 (5994.8–8297.5) | 512 (512–512) | 0 (0–0) | 0 (0–0) | 0 (-6–0) | -2 (-304–337) | 99 (-72–365) | 0 (-51–235) | 0 (-43–11) |
| free | 6268.5 (4776.8–8930.7) | 512 (512–512) | 0 (0–0) | 0 (0–0) | 0 (-13–0) | -4 (-516–0) | 103 (0–343) | -8 (-54–0) | 0 (0–0) |
| free-reusable | 6301.5 (5676.0–13469.2) | 512 (512–512) | 512 (512–512) | 0 (-7–0) | 0 (-3–0) | -8 (-569–3) | -242 (-349–48) | -22 (-71–0) | 0 (-40–13) |
| purgeable | 3.9 (2.3–4.8) | 512 (512–512) | 512 (512–512) | 0 (0–0) | 0 (0–0) | 0 (-33–0) | 0 (-4–512) | 0 (-27–0) | 1 (0–512) |
| file-munmap | 2109.4 (2029.5–2829.9) | 0 (0–0) | 0 (0–0) | 0 (-1–1) | -2 (-161–2) | 10 (-1–81) | 0 (-68–26) | 0 (-41–68) | 0 (-36–1) |
| file-dontneed | 5373.8 (5030.3–6440.6) | 0 (0–0) | 0 (0–0) | 0 (-3–13) | 2 (0–5) | 0 (-23–49) | 489 (-13–512) | -11 (-20–24) | 0 (0–0) |

Getting it back. The refault touches one word per page; ms/GiB counts the reuse call too.

| mechanism | reuse call µs | refault ms | retouch ms | reuse + refault ms/GiB | faults/page minor, major | pages survived | purged trials | resident before refault | file read() F_NOCACHE GiB/s | file first mmap read GiB/s | major faults/page in it | resident before it |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | – | 34.7 (16.3–41.9) | 0.7 (0.3–0.8) | 69 (33–84) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | – | – | – | – |
| munmap | 15.5 (2.1–22.7) | 66.1 (61.0–68.2) | 19.4 (9.5–28.4) | 132 (122–136) | 1.00 (1.00–1.00), 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | – | 0.00 (0.00–0.00) | – | – | – | – |
| dontneed | – | 40.5 (25.8–45.7) | 0.7 (0.4–0.7) | 81 (52–91) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | – | – | – | – |
| free | – | 62.4 (48.1–70.2) | 0.7 (0.4–1.1) | 125 (96–140) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | – | – | – | – |
| free-reusable | 43684.5 (28766.1–47624.0) | 0.9 (0.4–1.0) | 0.5 (0.3–0.7) | 89 (59–97) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | – | – | – | – |
| purgeable | 8.7 (3.4–11.5) | 34.7 (15.7–98.1) | 6.2 (0.8–32.1) | 69 (31–196) | 1.00 (0.00–1.00), 0.00 (0.00–0.00) | 0.00 (0.00–1.00) | 3/5 | 0.00 (0.00–1.00) | – | – | – | – |
| file-munmap | 50.7 (12.0–142.0) | 29.9 (18.8–82.3) | 0.3 (0.2–0.4) | 60 (38–165) | 1.00 (1.00–1.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | 2.76 (2.64–3.06) | 0.73 (0.59–0.75) | 1.00 (1.00–1.00) | 0.00 (0.00–0.00) |
| file-dontneed | – | 41.5 (25.2–58.0) | 0.3 (0.2–0.5) | 83 (50–116) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | 2.98 (2.93–3.05) | 0.72 (0.63–0.75) | 1.00 (1.00–1.00) | 0.00 (0.00–0.00) |

An earlier run, before the `read()` column existed, gave the same picture. In it, `munmap` took 9.6 ms, `MADV_FREE_REUSE` took 43.0 ms, the cold mapped read ran at 0.73 GiB/s, and the purgeable region was purged in 4 of 5 trials.

## What each number means and what limits it

### Release call

All calls are timed with `Instant`, which uses `mach_absolute_time` at 41.7 ns per tick. The smallest number, 2.3 µs for purgeable, is 55 ticks, so timer resolution does not matter here.

- `munmap` takes 7.3 ms per 512 MiB, about 14 ms per GiB. The kernel frees 32768 pages, about 220 ns per page. The cost scales with the page count.
- `MADV_DONTNEED`, `MADV_FREE` and `MADV_FREE_REUSABLE` each take 6 to 7 ms. They also walk every page.
- Purgeable `VM_PURGABLE_VOLATILE` takes 3.9 µs. It changes the state of one VM object and touches no page, so its cost does not grow with size.
- The file `munmap` takes 2.1 ms and the file `MADV_DONTNEED` takes 5.4 ms. Clean pages need no accounting change at unmap, which may explain why the file `munmap` is cheaper than the anonymous one. That is a guess.

### Footprint

`footprint grew` proves the work happened. Every anonymous trial grew the footprint by 512 MiB. The footprint is exact for this process, so its numbers have no noise.

- `munmap`, `free-reusable` and `purgeable` drop the footprint by the full 512 MiB at once. For purgeable memory, the drop happens whether or not the kernel later purges the region. In the trials that kept their contents, the footprint still dropped by 512 MiB.
- `MADV_DONTNEED` and `MADV_FREE` leave the footprint unchanged for at least 500 ms. Every page was still resident and still held its data at the refault. On this macOS, at this pressure, neither call gives anything back that the footprint or the content check can see.

**The file hypothesis holds.** Reading all 512 MiB of the mapped file grew the footprint by 0 MiB in all 10 file trials. Each of the 32768 pages took a major fault, and the data checked out, so the reads did happen. Clean file-backed pages are not charged to `phys_footprint`. Mapped weights cost the process nothing in footprint, and only dirty anonymous memory needs an active release to lower it.

### System page counts

These numbers say when the system has the memory. They are the weakest numbers here, because other processes move the same counters. In `control`, which frees nothing, the sum of free, speculative, inactive and purgeable pages moved anywhere from -615 MiB to +67 MiB within 500 ms. Free pages alone moved from -2 MiB to +32 MiB. Read a delta as real only when it stands outside those ranges in most trials.

- `munmap` gives the pages to the free list. Free pages rose by 505 to 527 MiB at 0 ms in 3 of 5 trials. In the other 2, free pages did not move at 0 or 100 ms and rose by 505 and 543 MiB at 500 ms. The counters cannot say whether the kernel freed those pages late or another process took them and then gave them back.
- Purgeable memory is purged later, when the kernel decides. Under `warn`, the region was purged in 3 of 5 trials by the time the bench made it nonvolatile, just after the 500 ms snapshot. The earlier run purged 4 of 5. The page counters cannot say when the purge happened. In some trials the purgeable count rose by 512 MiB at the call and stayed up. In others no counter moved at all. In the earlier run, free pages rose by 270 to 500 MiB at 100 or 500 ms. Polling `VM_PURGABLE_GET_STATE` would time the purge, and this bench does not do that.
- File `MADV_DONTNEED` moves the pages to the inactive queue during the call. Inactive pages rose by 505 to 512 MiB at 0 ms in all 5 trials. In one trial the system had reclaimed them all by 500 ms. The median rise in the reclaimable sum at 500 ms is 489 MiB. File `munmap` moved nothing. The pages stay in the buffer cache as before.
- `MADV_FREE_REUSABLE` moved no counter beyond the noise. Its footprint drop is accounting. The pages stay resident until pageout takes them, and nothing in 500 ms did.
- Compressor deltas stayed inside the control's range for every mechanism.

This bench does not measure how fast another process can allocate memory after a release. That is the number Stage 3 needs, and it needs a second process.

### Getting it back

The refault touches one word per 16 KiB page, so it measures fault and page-walk costs, not memory bandwidth. A reader that consumes whole pages pays bandwidth on top. The `reuse + refault ms/GiB` column adds the reuse call.

- `control` refaults in 34.7 ms per 512 MiB with zero counted faults. That is the floor of touching 32768 cold pages, about 1 µs each. The retouch takes 0.7 ms, so the cost goes away once the TLB and caches are warm. Part of the floor may be arm64 access-flag faults, which the kernel takes to track page references and which `getrusage` does not count. That is a guess. Counting them needs `dtrace` or `kperf` and root. Every other refault number includes this floor.
- `munmap` refaults at 132 ms per GiB, with one minor fault per page. Each fault zero-fills a fresh 16 KiB page. The data is gone. The retouch after it takes 19 ms, not 0.7 ms. Zero-filling 512 MiB likely pushed the touched words out of the caches, but that is a guess.
- Purgeable memory has two outcomes. When the kernel purged it, the refault took 35 to 98 ms per 512 MiB with one zero-fill fault per page, and the data was gone. When it was not purged, the refault took 16 ms with no faults, and every page survived.
- `MADV_FREE_REUSABLE` moves the cost into `MADV_FREE_REUSE`, which took 44 ms per 512 MiB, from 29 to 48 ms. The refault after it takes about 1 ms, below the control floor, presumably because the reuse call already walked the page tables. The total is 89 ms per GiB, and the data survived in every trial.
- `MADV_DONTNEED` and `MADV_FREE` refault with no counted faults and all data intact. `MADV_FREE` costs 62 ms per 512 MiB against 35 ms for the control, and the ranges do not overlap. The kernel likely cleared the pages' reference or dirty state. That is a guess.
- File pages after `munmap` come back from the buffer cache, not from SSD. `mincore` reported every page resident before the refault, and the refault took one minor fault and no major faults per page. The cost is 60 ms per GiB, including the 51 µs `mmap`. After file `MADV_DONTNEED`, the refault took no counted faults and 83 ms per GiB.

### Reading from SSD

`purge` needs root, so the bench keeps the file out of the cache another way. It writes the file with `F_NOCACHE` and reads it with `F_NOCACHE` before mapping it. `mincore` reported 0 of 32768 pages resident before the first mapped read in all 10 trials. Each of those reads took one major fault per page. Both SSD numbers below therefore come from the SSD.

- 8 MiB `read()` calls with `F_NOCACHE` ran at 2.8 GiB/s, about 360 ms per GiB, from 2.64 to 3.06 GiB/s. One thread issued one 8 MiB request at a time. The SSD is the likely limit, but this bench did not try larger or parallel requests, so that is not proven.
- Page faults on the cold mapping ran at 0.73 GiB/s, about 1.4 s per GiB. Every 16 KiB page waited on its own I/O, about 21 µs each. The limit is one small I/O at a time, not the SSD's bandwidth. This bench did not try `MADV_WILLNEED` or `MADV_SEQUENTIAL`, which may change that.

## Confounders

- Pressure was `warn` for the whole run, with 6.6 GB of swap and a full compressor. The system wants memory, so it purges volatile memory quickly and takes freed pages at once. On an idle machine, purgeable regions may stay unpurged far longer, and free-page rises would be cleaner.
- Swap did not move during the run, and the compressor deltas stayed in the noise. Our 512 MiB of fill did not push the system into visible swapping.
- Other processes move the system counters. The `control` row bounds how much.
- The load average was about 3 on 8 cores. Release and refault times vary by up to 2x between trials, and the ranges in the tables show it.
- `getrusage` counts only `vm_fault` faults, not access-flag faults handled in `pmap`. A refault with zero counted faults can still take faults.
- CI runs on a different Mac, so the smoke test in `tests/bench_release.rs` checks behavior only.

## Implications for Stage 2

- **Weights should be read-only file mappings.** They cost 0 bytes of footprint however much is touched, and the kernel can drop them without writing anything. To push them out ahead of a game, call `madvise(MADV_DONTNEED)` on the mapping. It takes about 11 ms per GiB, and it moved every page to the inactive queue, which the kernel reclaims first, before it returned. `munmap` alone leaves them in the buffer cache.
- **Do not load cold weights through page faults.** Faults read 0.73 GiB/s. Large `read()` calls reached 2.8 GiB/s. The loader should warm the cache with large reads, or with `MADV_WILLNEED` if a measurement shows it matches, and serve from the mapping after that. A warm refault from the cache costs 60 to 83 ms per GiB.
- **KV cache needs an active release.** Use `MADV_DONTNEED` or `MADV_FREE` and nothing changes within 500 ms. Two mechanisms work:
  - `munmap`, when the memory must be free before the game loads. The call takes 14 ms per GiB. Free pages had risen by the time it returned in 3 of 5 trials, and by 500 ms in all 5. Getting it back costs 132 ms per GiB of zero-fill, and the KV cache must be recomputed.
  - Purgeable memory, when losing the KV cache is acceptable and the kernel may decide. The call takes about 4 µs at any size and drops the footprint at once. The memory reaches the system only when the kernel purges it. Under `warn` that happened within about 500 ms in 7 of 10 trials across both runs, and this bench cannot time it more finely. If the region was not purged, it comes back in about 31 ms per GiB with its data.
- `MADV_FREE_REUSABLE` keeps the data and drops the footprint, but nothing visible reached the system within 500 ms, and reuse costs about 87 ms per GiB. Choose it only if a Stage 3 test shows another process gets those pages fast.
- Refault cost per GiB, with the touch floor of about 69 ms per GiB included:

  | source | cost per GiB |
  |---|---|
  | file page in the buffer cache | 60 to 83 ms |
  | anonymous zero-fill after `munmap` or a purge | about 130 ms |
  | SSD, 8 MiB `read()` | about 360 ms |
  | SSD, page faults on a mapping | about 1.4 s |
