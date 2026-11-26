// Usage: sample <ms>. Prints "t_ms swap_used_MiB free_MiB compressor_MiB pressure" every ms
// until killed. Swap from sysctl vm.swapusage, pages from host_statistics64.
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
int main(int c, char **v) {
  int ms = atoi(v[1]);
  uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  for (;;) {
    struct xsw_usage sw;
    size_t n = sizeof sw;
    sysctlbyname("vm.swapusage", &sw, &n, 0, 0);
    vm_statistics64_data_t vm;
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt);
    int lvl = 0;
    n = sizeof lvl;
    sysctlbyname("kern.memorystatus_vm_pressure_level", &lvl, &n, 0, 0);
    (void)t0;
    printf("%llu %llu %llu %llu %d\n", clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1000000,
           sw.xsu_used >> 20, ((uint64_t)(vm.free_count - vm.speculative_count) * 16384) >> 20,
           ((uint64_t)vm.compressor_page_count * 16384) >> 20, lvl);
    fflush(stdout);
    usleep(ms * 1000);
  }
}
