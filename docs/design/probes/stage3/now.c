#include <stdio.h>
#include <time.h>
int main(void) { printf("%llu\n", clock_gettime_nsec_np(CLOCK_UPTIME_RAW)); return 0; }
