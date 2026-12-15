#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include "../system_lab_20261126/driver/upstream/include/rknpu_ioctl.h"

static int64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

int dut_submit_trace(int fd,unsigned long command,struct rknpu_submit* argument) {
    int64_t start=now();
    int result=syscall(SYS_ioctl,fd,command,argument);
    int saved=errno;
    int64_t stop=now();
    if (!result)
        dprintf(2,"DUT_SUBMIT %ld %u %" PRId64 " %" PRId64 " %" PRId64 "\n",
                syscall(SYS_gettid),argument->core_mask,start,stop,(int64_t)argument->hw_elapse_time);
    errno=saved;
    return result;
}
