// Usage: holder <file>. Stands in for the runtime. Warms the whole file into the buffer cache with
// 8 MiB preads (read-ahead off), touches it through a read-only MAP_SHARED mapping, and prints
// "warm <s> <GiB/s> incore <MiB>". Then it holds: every 250 ms it re-reads the pages the kernel
// took, as a client's hit path would, and prints "t <ms> incore <MiB> rewarmed <MiB>".
// SIGUSR1: stop holding, msync(MS_INVALIDATE) the whole mapping, print "shrunk <ms> incore <MiB>".
// SIGUSR2: re-warm the whole file and print "grown <ms> incore <MiB>". SIGTERM exits.
// Round 1 of the stage 3 design ran an earlier version without the hold loop.
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }
static int fd;
static size_t len;
static unsigned char *map;
static size_t incore(void) {
  size_t pages = (len + 16383) / 16384, n = 0;
  char *v = malloc(pages);
  mincore(map, len, v);
  for (size_t i = 0; i < pages; i++) n += v[i] & 1;
  free(v);
  return n * 16384;
}
static void warm(void) {
  static char buf[8 << 20];
  for (off_t o = 0; o < (off_t)len; o += sizeof buf) pread(fd, buf, sizeof buf, o);
  volatile unsigned char s = 0;
  for (size_t o = 0; o < len; o += 16384) s ^= map[o];
}
static volatile sig_atomic_t want;
static void on(int s) { want = s; }
int main(int c, char **v) {
  fd = open(v[1], O_RDONLY);
  struct stat st;
  fstat(fd, &st);
  len = st.st_size;
  fcntl(fd, F_RDAHEAD, 0);
  map = mmap(0, len, PROT_READ, MAP_SHARED, fd, 0);
  msync(map, len, MS_INVALIDATE);
  double t = now();
  warm();
  t = now() - t;
  printf("warm %.2f s %.2f GiB/s incore %zu MiB\n", t, len / t / (1 << 30), incore() >> 20);
  fflush(stdout);
  signal(SIGUSR1, on);
  signal(SIGUSR2, on);
  int held = 1;
  size_t pages = (len + 16383) / 16384;
  char *vec = malloc(pages);
  static char one[16384 * 64];
  for (;;) {
    // Hold mode: every 250 ms, re-read the pages the kernel took, as a client's hit path would.
    while (held && !want) {
      mincore(map, len, vec);
      size_t missing = 0;
      for (size_t i = 0; i < pages && !want;) {
        if (vec[i] & 1) { i++; continue; }
        size_t j = i;
        while (j < pages && !(vec[j] & 1) && j - i < 64) j++;
        pread(fd, one, (j - i) * 16384, (off_t)i * 16384);
        for (size_t k = i; k < j; k++) (void)*(volatile unsigned char *)(map + k * 16384);
        missing += j - i;
        i = j;
      }
      printf("t %llu incore %zu MiB rewarmed %zu MiB\n", clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1000000,
             incore() >> 20, missing * 16384 >> 20);
      fflush(stdout);
      usleep(250000);
    }
    if (!want) pause();
    if (want == SIGUSR1) held = 0;
    if (want == SIGUSR1) {
      t = now();
      msync(map, len, MS_INVALIDATE);
      t = now() - t;
      printf("shrunk %.0f ms incore %zu MiB\n", t * 1e3, incore() >> 20);
    } else if (want == SIGUSR2) {
      t = now();
      warm();
      t = now() - t;
      printf("grown %.0f ms incore %zu MiB\n", t * 1e3, incore() >> 20);
    }
    fflush(stdout);
    want = 0;
  }
}
