# Release bench: giving memory back on macOS

Stage 1b asks how fast a process can give memory back on macOS, by which mechanism, and what it costs to get the memory back. The Stage 2 loader design is chosen from these numbers.

## How the numbers were taken

Run it yourself with this command:

```
cargo run --release -- bench release --json docs/bench/release.json
```

The machine was an Apple M3 with 16 GB on macOS 26.1 (25B78). The page size is 16 KiB. Each trial used a 512 MiB region and each mechanism ran 5 times. The rounds were interleaved, so each round ran every mechanism once in order. The full run took about 40 s. Every trial is in [`release.json`](release.json), with the pressure level, swap, footprint and page counts at each step.

The machine was not idle. Pressure was `warn` at all 240 snapshots. Swap used was 16727 to 16899 MiB of 17408 MiB. The compressor held 6.2 to 7.4 GiB, and free pages sat near 62 MiB. The load average was 4.6 to 5.4 on 8 cores just before the run, from other agents' builds and tests and the usual desktop apps.

Each trial runs these steps:

1. Fill the region. Anonymous memory gets incompressible, non-zero splitmix64 data in every word. The file is written with `F_NOCACHE`, read once with 8 MiB `read()` calls and `F_NOCACHE`, mapped read-only, then read through the mapping at one word per page.
2. Time the release call alone.
3. Take snapshots of the footprint and the system page counts just after the call returns, then 100 ms and 500 ms after it returns.
4. Make the region usable again with `mmap`, `MADV_FREE_REUSE` or `VM_PURGABLE_NONVOLATILE`. This is the reuse call, and it is timed.
5. Touch one word per page again. Anonymous pages are read, checked against the old data, and written. File pages are read and checked. This is the refault, timed with `getrusage` fault counts around it. `mincore` reports residency just before it.
6. Run the same pass again at once. This is the retouch.

`control` fills a region and releases nothing. It gives the noise floor for the page counts and the cost of a refault with no faults.

### Which page counts are live

Free, speculative and purgeable pages come from the `vm.page_*_count` sysctls, which always read live. Active, inactive, wired and compressor pages come from `host_statistics64`. The kernel serves a third-party process only 2 to 10 live `host_statistics64` reads per 1-second window, shared by every such process on the machine. Later reads in the window get the last snapshot again. Each snapshot in `release.json` has a `cached` field, which is true when those four counters repeat the previous reading exactly. In this run 105 of 240 snapshots were cached, and in a second run 115 of 240. So the `Δ free` and `Δ purgeable` columns are live, but the inactive part of the reclaimable sum and the `Δ compressor` column can be up to a second old.

Runs published before issue #55 read free pages from `host_statistics64` too. All four snapshots of a trial fall in one or two rate-limit windows, so their post-release snapshots often repeated the pre-release one. That is why those runs reported the settle columns as "bimodal per trial", with freed memory showing up as about 512 MiB of free pages or not at all. Their settle numbers are void, and the conclusions below come from live counts.

## Results

Release. Cells are median (min–max). Page deltas are from just before the release call.

| mechanism | release call µs | footprint grew MiB | footprint dropped MiB | Δ free MiB at 0 ms | Δ free at 100 ms | Δ free at 500 ms | Δ free+spec+inactive+purgeable at 500 ms | Δ compressor at 500 ms | Δ purgeable at 500 ms |
|---|---|---|---|---|---|---|---|---|---|
| control | 0.0 (0.0–0.2) | 512 (512–512) | 0 (0–0) | 0 (0–0) | 22 (2–49) | 14 (5–45) | 29 (-358–269) | 0 (-60–138) | 0 (-16–0) |
| munmap | 8315.9 (5781.4–11650.2) | 512 (512–512) | 512 (512–512) | 521 (504–525) | 461 (392–509) | 356 (134–457) | 52 (-254–490) | 0 (-69–422) | 1 (0–7) |
| dontneed | 11516.5 (7021.6–15589.2) | 512 (512–512) | 0 (0–0) | 27 (2–40) | 36 (-7–48) | 26 (-6–44) | 134 (52–319) | 27 (-105–88) | 0 (0–34) |
| free | 9159.6 (7008.9–13099.1) | 512 (512–512) | 0 (0–0) | 7 (0–28) | 11 (5–30) | 13 (-1–23) | 210 (-298–368) | 18 (-3–146) | 0 (-32–50) |
| free-reusable | 8644.9 (6955.7–12642.3) | 512 (512–512) | 512 (512–512) | 7 (5–29) | 13 (4–36) | 13 (2–51) | 56 (-297–268) | 0 (-28–227) | 0 (-54–26) |
| purgeable | 18.5 (3.0–1916.8) | 512 (512–512) | 512 (512–512) | 0 (0–9) | 487 (463–493) | 408 (21–414) | 313 (66–403) | -11 (-95–164) | 8 (0–73) |
| file-munmap | 2925.1 (2761.0–3717.7) | 0 (0–0) | 0 (0–0) | 1 (-8–4) | 1 (-6–9) | -8 (-39–5) | -43 (-85–98) | 12 (-96–153) | 0 (-0–0) |
| file-dontneed | 6214.1 (5727.1–9435.0) | 0 (0–0) | 0 (0–0) | 0 (-5–5) | 2 (-4–10) | 5 (-10–16) | 253 (186–521) | -13 (-142–-5) | 0 (-6–43) |

Getting it back. The refault touches one word per page; ms/GiB counts the reuse call too.

| mechanism | reuse call µs | refault ms | retouch ms | reuse + refault ms/GiB | faults/page minor, major | pages survived | purged trials | resident before refault | file read() F_NOCACHE GiB/s | file first mmap read GiB/s | major faults/page in it | resident before it |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | – | 45.2 (18.8–139.6) | 0.5 (0.3–1.5) | 90 (38–279) | 0.00 (0.00–1.01), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (0.58–1.00) | – | – | – | – |
| munmap | 19.8 (6.4–20.5) | 79.0 (65.5–108.3) | 34.5 (30.2–49.7) | 158 (131–217) | 1.00 (1.00–1.00), 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | – | 0.00 (0.00–0.00) | – | – | – | – |
| dontneed | – | 48.5 (29.7–62.5) | 0.6 (0.4–0.8) | 97 (59–125) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | – | – | – | – |
| free | – | 66.5 (47.8–84.5) | 0.5 (0.3–0.9) | 133 (96–169) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | – | – | – | – |
| free-reusable | 31808.6 (29304.6–53501.1) | 1.1 (0.4–95.2) | 0.6 (0.2–25.8) | 98 (59–254) | 0.00 (0.00–0.42), 0.00 (0.00–0.00) | 1.00 (0.68–1.00) | – | 1.00 (0.68–1.00) | – | – | – | – |
| purgeable | 7.7 (6.5–9.7) | 70.3 (61.3–160.0) | 35.2 (24.5–45.3) | 141 (123–320) | 1.00 (1.00–1.00), 0.00 (0.00–0.00) | 0.00 (0.00–0.00) | 5/5 | 0.00 (0.00–0.00) | – | – | – | – |
| file-munmap | 43.5 (27.0–58.0) | 44.3 (33.0–46.5) | 0.5 (0.3–3.0) | 89 (66–93) | 1.00 (1.00–1.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | 2.56 (2.47–2.82) | 0.54 (0.41–0.66) | 1.00 (1.00–1.00) | 0.00 (0.00–0.00) |
| file-dontneed | – | 48.7 (28.8–56.8) | 0.4 (0.2–0.6) | 97 (58–114) | 0.00 (0.00–0.00), 0.00 (0.00–0.00) | 1.00 (1.00–1.00) | – | 1.00 (1.00–1.00) | 2.71 (1.85–2.94) | 0.55 (0.43–0.65) | 1.00 (1.00–1.00) | 0.00 (0.00–0.00) |

A second run at the same settings, just after this one, repeated the settle results. `munmap` raised free pages by 512 to 529 MiB at 0 ms in all 5 trials, and the purgeable region was purged in all 5, with free pages up by 459 to 505 MiB at 100 ms. Its load average peaked at 28 from other agents' work, and its timings are not used here.

## What each number means and what limits it

### Release call

All calls are timed with `Instant`, which uses `mach_absolute_time` at 41.7 ns per tick. The smallest number, 3.0 µs for purgeable, is 72 ticks, so timer resolution does not matter here.

- `munmap` takes 8.3 ms per 512 MiB, about 16 ms per GiB. The kernel frees 32768 pages, about 250 ns per page. The cost scales with the page count.
- `MADV_DONTNEED`, `MADV_FREE` and `MADV_FREE_REUSABLE` take 11.5, 9.2 and 8.6 ms. Their ranges overlap, and in earlier runs each took 5 to 12 ms. They also walk every page.
- Purgeable `VM_PURGABLE_VOLATILE` takes 18.5 µs at the median and 3.0 µs at best. It changes the state of one VM object and touches no page, so its cost does not grow with size. The 1.9 ms outlier and the median above earlier runs' 4.5 µs are likely scheduling delay under this load. That is a guess.
- The file `munmap` takes 2.9 ms and the file `MADV_DONTNEED` takes 6.2 ms. Clean pages need no accounting change at unmap, which may explain why the file `munmap` is cheaper than the anonymous one. That is a guess.

### Footprint

`footprint grew` proves the work happened. Every anonymous trial grew the footprint by 512 MiB. The footprint is exact for this process, so its numbers have no noise.

- `munmap`, `free-reusable` and `purgeable` drop the footprint by the full 512 MiB at once. For purgeable memory, the drop happens whether or not the kernel later purges the region.
- `MADV_DONTNEED` and `MADV_FREE` leave the footprint unchanged for at least 500 ms, and every page still held its data at the refault, in all 5 trials each. The kernel may reclaim `MADV_FREE` pages, and it did so in 1 of 30 trials across this run and five earlier ones.

**The file hypothesis holds.** Reading all 512 MiB of the mapped file grew the footprint by 0 MiB in all 10 file trials. Each of the 32768 pages took a major fault, and the data checked out, so the reads did happen. Clean file-backed pages are not charged to `phys_footprint`. Mapped weights cost the process nothing in footprint, and only dirty anonymous memory needs an active release to lower it.

### System page counts

These numbers say when the system has the memory. They are the weakest numbers here, because other processes move the same counters. In `control`, which frees nothing, free pages moved by 0 MiB at 0 ms and rose by 2 to 49 MiB within 500 ms. The sum of free, speculative, inactive and purgeable pages moved from -358 MiB to +269 MiB within 500 ms. Read a delta as real only when it stands outside those ranges in most trials.

- `munmap` gives the pages to the free list before the call returns. Free pages rose by 504 to 525 MiB at 0 ms in all 5 trials, and by 512 to 529 MiB in all 5 trials of the second run. Other processes then took them. By 500 ms the rise had fallen to 134 to 457 MiB.
- Purgeable memory is purged soon after the call under `warn`. The region was purged in all 5 trials, and in all 5 of the second run. Free pages moved by at most 9 MiB at 0 ms and rose by 463 to 493 MiB at 100 ms in every trial. The purgeable count rose by 512 MiB at the call in 4 of 5 trials and was back near zero by 100 ms. Both are consistent with each purge landing within 100 ms, but neither proves it. The counts are system-wide, and the bench reads the region's state only after the 500 ms snapshot. So 100 ms is not a measured bound. Polling `VM_PURGABLE_GET_STATE` would time the purge, and this bench does not do that.
- File `MADV_DONTNEED` moves the pages to the inactive queue before the call returns. Inactive pages rose by 505 to 513 MiB at 0 ms in all 5 trials, and none of those readings was cached. By 500 ms the system had reclaimed part of them, and inactive pages stood 167 to 472 MiB above the start. File `munmap` moved nothing. The pages stay in the buffer cache as before.
- Anonymous `MADV_DONTNEED` and `MADV_FREE` moved free pages by at most 48 MiB, no more than `control` did within 100 ms. Inactive pages rose by 193 to 370 MiB at 0 ms in the 4 of their 10 trials whose readings were live. Every `control` reading at 0 ms was cached, so this run cannot tell that rise from noise.
- `MADV_FREE_REUSABLE` moved no live counter beyond the noise. Its footprint drop is accounting. The pages stay resident until pageout takes them. In one trial, pageout had taken 32% of them by the refault.
- Compressor medians stayed within 30 MiB of zero for every mechanism. Single trials swung further, up to +422 MiB in one `munmap` trial, whose pages were already free, so the compressed memory belonged to other processes. Part of this column is cached.

This bench does not measure how fast another process can allocate memory after a release. That is the number Stage 3 needs, and it needs a second process.

### Getting it back

The refault touches one word per 16 KiB page, so it measures fault and page-walk costs, not memory bandwidth. A reader that consumes whole pages pays bandwidth on top. The `reuse + refault ms/GiB` column adds the reuse call.

- `control` refaults in 45.2 ms per 512 MiB, from 18.8 to 139.6 ms. In 4 of 5 trials it took no counted faults. In the fifth, 42% of the region was no longer resident, likely compressed under pressure. Its refault took about one minor fault per page and 139.6 ms, and the data survived. That is the floor of touching 32768 cold pages, about 1.4 µs each. Earlier runs measured 15.6 to 34.7 ms on a less loaded machine. The retouch takes 0.5 ms, so the cost goes away once the TLB and caches are warm. Part of the floor may be arm64 access-flag faults, which the kernel takes to track page references and which `getrusage` does not count. That is a guess. Counting them needs `dtrace` or `kperf` and root. Every other refault number includes this floor.
- `munmap` refaults at 158 ms per GiB, with one minor fault per page. Each fault zero-fills a fresh 16 KiB page. The data is gone. The retouch after it takes 35 ms, not 0.5 ms. Zero-filling 512 MiB likely pushed the touched words out of the caches, but that is a guess.
- Purgeable memory was purged in every trial. The refault took 61 to 160 ms per 512 MiB with one zero-fill fault per page, and the data was gone. In an earlier run, an unpurged region came back in 18 ms with no faults and every page intact.
- `MADV_FREE_REUSABLE` moves the cost into `MADV_FREE_REUSE`, which took 32 ms per 512 MiB, from 29 to 54 ms. The refault after it takes about 1 ms, below the control floor, presumably because the reuse call already walked the page tables. The total is 98 ms per GiB. The data survived in 4 of 5 trials. In the fifth, 32% of the pages were gone, and their refault took 0.42 minor faults per page and 95 ms. Earlier runs never lost a page.
- `MADV_DONTNEED` and `MADV_FREE` refault with no counted faults and all data intact. Their refaults, 48.5 and 66.5 ms per 512 MiB, fall inside the `control` range under this load.
- File pages after `munmap` come back from the buffer cache, not from SSD. `mincore` reported every page resident before the refault, and the refault took one minor fault and no major faults per page. The cost is 89 ms per GiB, including the 44 µs `mmap`. After file `MADV_DONTNEED`, the refault took no counted faults and 97 ms per GiB.

### Reading from SSD

`purge` needs root, so the bench keeps the file out of the cache another way. It writes the file with `F_NOCACHE` and reads it with `F_NOCACHE` before mapping it. `mincore` reported 0 of 32768 pages resident before the first mapped read in all 10 trials. Each of those reads took one major fault per page. Both SSD numbers below therefore come from the SSD.

- 8 MiB `read()` calls with `F_NOCACHE` ran at 2.6 to 2.7 GiB/s at the median, about 380 ms per GiB, from 1.85 to 2.94 GiB/s. One thread issued one 8 MiB request at a time. The SSD is the likely limit, but this bench did not try larger or parallel requests, so that is not proven.
- Page faults on the cold mapping ran at 0.54 to 0.55 GiB/s at the median, about 1.8 s per GiB. Every 16 KiB page waited on its own I/O, about 28 µs each. Earlier runs on a less loaded machine reached 0.70 to 0.73 GiB/s. The limit is one small I/O at a time, not the SSD's bandwidth. This bench did not try `MADV_WILLNEED` or `MADV_SEQUENTIAL`, which may change that.

## Confounders

- Pressure was `warn` for the whole run, with 16.4 GiB of 17 GiB swap used and a full compressor. The system wants memory, so it purges volatile memory quickly and takes freed pages at once. On an idle machine, purgeable regions may stay unpurged far longer, and free pages would stay up longer.
- Swap moved by 172 MiB during the run. Our 512 MiB of fill did not push the system into visible swapping.
- Other processes move the system counters. The `control` row bounds how much.
- Inactive, active, wired and compressor counts are cached in 105 of 240 snapshots. The `cached` field in `release.json` marks them.
- The load average was about 5 on 8 cores. Release and refault times vary by 2x to 7x between trials. The ranges in the tables show it.
- `getrusage` counts only `vm_fault` faults, not access-flag faults handled in `pmap`. A refault with zero counted faults can still take faults.
- CI runs on a different Mac, so the smoke test in `tests/bench_release.rs` checks behavior only.

## Implications for Stage 2

- **Weights should be read-only file mappings.** They cost 0 bytes of footprint however much is touched, and the kernel can drop them without writing anything. To push them out ahead of a game, call `madvise(MADV_DONTNEED)` on the mapping. It takes about 12 ms per GiB. In all 5 trials, with live readings, it moved every page to the inactive queue before it returned. The kernel reclaims that queue first. `munmap` alone leaves them in the buffer cache.
- **Do not load cold weights through page faults.** Faults read 0.54 to 0.73 GiB/s across the published runs. Large `read()` calls reached 2.6 to 3.0 GiB/s. The loader should warm the cache with large reads, or with `MADV_WILLNEED` if a measurement shows it matches, and serve from the mapping after that. A warm refault from the cache costs 60 to 97 ms per GiB across the published runs.
- **KV cache needs an active release.** Use `MADV_DONTNEED` and nothing changes within 500 ms. `MADV_FREE` gave memory back in 1 of 30 trials, so it cannot be relied on either. Two mechanisms work:
  - `munmap`, when the memory must be free before the game loads. The call takes about 16 ms per GiB. The footprint drops by the full size at once, and the pages are on the free list when the call returns, in all 10 trials of two runs. Getting it back costs 130 to 160 ms per GiB of zero-fill, and the KV cache must be recomputed.
  - Purgeable memory, when losing the KV cache is acceptable and the kernel may decide. The call takes 3 to 20 µs at any size and drops the footprint at once. The memory reaches the system only when the kernel purges it. Under `warn` the region was found purged after the 500 ms snapshot in all 10 trials of two runs. The system-wide counts suggest the purge came within 100 ms, but this bench did not time it. If the region was not purged, it comes back in 31 to 37 ms per GiB with its data, as measured in an earlier run.
- `MADV_FREE_REUSABLE` drops the footprint, but nothing visible reached the system within 500 ms, reuse and refault cost about 98 ms per GiB, and under this pressure it lost a third of one region's data. Choose it only if a Stage 3 test shows another process gets those pages fast.
- Refault cost per GiB, with the touch floor of 31 to 90 ms per GiB included:

  | source | cost per GiB |
  |---|---|
  | file page in the buffer cache | 60 to 97 ms |
  | anonymous zero-fill after `munmap` or a purge | 115 to 160 ms |
  | SSD, 8 MiB `read()` | about 380 ms |
  | SSD, page faults on a mapping | about 1.4 to 1.8 s |
