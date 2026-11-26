// Usage: quit <pid>. Arms kqueue EVFILT_PROC NOTE_EXIT on pid, and on another thread polls
// proc_listpids every 1 ms. Prints CLOCK_UPTIME_RAW ns for: armed, kqueue exit, first poll
// without the pid.
#include <sys/event.h>
#include <libproc.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
static int target;
static unsigned long long now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static int listed(void) {
  static int pids[16384];
  int n = proc_listpids(PROC_ALL_PIDS, 0, pids, sizeof pids) / (int)sizeof(int);
  for (int i = 0; i < n; i++)
    if (pids[i] == target) return 1;
  return 0;
}
static void *poller(void *_) {
  for (;;) {
    if (!listed()) {
      printf("listpids_gone %llu\n", now());
      fflush(stdout);
      return 0;
    }
    usleep(1000);
  }
}
int main(int c, char **v) {
  target = atoi(v[1]);
  int kq = kqueue();
  struct kevent ev;
  EV_SET(&ev, target, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT | NOTE_EXITSTATUS, 0, 0);
  if (kevent(kq, &ev, 1, 0, 0, 0) < 0) { perror("kevent add"); return 1; }
  printf("armed %llu\n", now());
  fflush(stdout);
  pthread_t t;
  pthread_create(&t, 0, poller, 0);
  struct kevent out;
  int n = kevent(kq, 0, 0, &out, 1, 0);
  printf("kqueue_exit %llu n=%d fflags=%x\n", now(), n, out.fflags);
  fflush(stdout);
  pthread_join(t, 0);
  return 0;
}
