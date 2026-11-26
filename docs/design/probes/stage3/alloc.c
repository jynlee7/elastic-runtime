// Usage: alloc <MiB> <hold_s>. mmaps anonymous memory, fills every page with xorshift output so
// the compressor cannot shrink it, prints "alloc <ms>", holds it for hold_s seconds, exits.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
int main(int c, char **v) {
  size_t len = (size_t)atol(v[1]) << 20;
  int hold = atoi(v[2]);
  uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  uint64_t *p = mmap(0, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  uint64_t x = 0x9E3779B97F4A7C15ull ^ t0;
  for (size_t i = 0; i < len / 8; i++) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    p[i] = x;
  }
  printf("alloc %.0f ms\n", (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) / 1e6);
  fflush(stdout);
  sleep(hold);
  return (int)(p[len / 16] & 0);
}
