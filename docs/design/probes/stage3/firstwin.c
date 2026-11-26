// Usage: firstwin <pid>. Polls CGWindowListCopyWindowInfo every 5 ms until an on-screen layer-0
// window owned by pid exists, then prints CLOCK_UPTIME_RAW ns. Gives up after 20 s.
#include <CoreGraphics/CoreGraphics.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
int main(int c, char **v) {
  int pid = atoi(v[1]);
  for (int tries = 0; tries < 4000; tries++) {
    CFArrayRef list = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, kCGNullWindowID);
    CFIndex n = CFArrayGetCount(list);
    for (CFIndex i = 0; i < n; i++) {
      CFDictionaryRef w = CFArrayGetValueAtIndex(list, i);
      int owner = 0, layer = -1;
      CFNumberGetValue(CFDictionaryGetValue(w, kCGWindowOwnerPID), kCFNumberIntType, &owner);
      CFNumberGetValue(CFDictionaryGetValue(w, kCGWindowLayer), kCFNumberIntType, &layer);
      if (owner == pid && layer == 0) {
        printf("%llu\n", clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
        CFRelease(list);
        return 0;
      }
    }
    CFRelease(list);
    usleep(5000);
  }
  printf("0\n");
  return 1;
}
