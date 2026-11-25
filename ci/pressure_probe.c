// Diagnostic: print every DISPATCH_SOURCE_TYPE_MEMORYPRESSURE event and every change of
// kern.memorystatus_vm_pressure_level, each with a unix-ms timestamp.
#include <dispatch/dispatch.h>
#include <stdio.h>
#include <sys/sysctl.h>
#include <sys/time.h>

static long long now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (long long)tv.tv_sec * 1000 + tv.tv_usec / 1000;
}

static int level(void) {
    int v = -1;
    size_t n = sizeof v;
    sysctlbyname("kern.memorystatus_vm_pressure_level", &v, &n, NULL, 0);
    return v;
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    dispatch_queue_t q = dispatch_queue_create("probe", NULL);
    dispatch_source_t s = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL, q);
    if (!s) { printf("%lld probe create failed\n", now_ms()); return 1; }
    dispatch_source_set_event_handler(s, ^{
        printf("%lld probe dispatch data=0x%lx sysctl=%d\n", now_ms(), dispatch_source_get_data(s), level());
    });
    dispatch_resume(s);
    __block int last = level();
    printf("%lld probe start sysctl=%d\n", now_ms(), last);
    dispatch_source_t t = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, q);
    dispatch_source_set_timer(t, DISPATCH_TIME_NOW, 100 * NSEC_PER_MSEC, 10 * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(t, ^{
        int l = level();
        if (l != last) { printf("%lld probe sysctl %d -> %d\n", now_ms(), last, l); last = l; }
    });
    dispatch_resume(t);
    dispatch_main();
}
