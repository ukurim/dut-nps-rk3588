#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <linux/perf_event.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>

namespace {

// Thread-clock sampling keeps scheduler wait out of the on-CPU attribution.
class GmcStackSampler {
public:
    GmcStackSampler() {
        perf_event_attr config{};
        config.type=PERF_TYPE_SOFTWARE;
        config.size=sizeof(config);
        config.config=PERF_COUNT_SW_TASK_CLOCK;
        config.sample_period=250000;
        config.sample_type=PERF_SAMPLE_IP | PERF_SAMPLE_TIME | PERF_SAMPLE_CALLCHAIN;
        config.disabled=1;
        config.exclude_kernel=1;
        config.exclude_hv=1;
        config.exclude_callchain_kernel=1;
        config.use_clockid=1;
        config.clockid=CLOCK_MONOTONIC;
        fd_=syscall(SYS_perf_event_open,&config,0,-1,-1,PERF_FLAG_FD_CLOEXEC);
        if(fd_<0) { error_=errno; return; }
        length_=65*sysconf(_SC_PAGESIZE);
        auto* mapping=mmap(nullptr,length_,PROT_READ | PROT_WRITE,MAP_SHARED,fd_,0);
        if(mapping==MAP_FAILED) { error_=errno; return; }
        meta_=static_cast<perf_event_mmap_page*>(mapping);
        bytes_=static_cast<const char*>(mapping)+meta_->data_offset;
    }

    ~GmcStackSampler() {
        if(meta_) munmap(meta_,length_);
        if(fd_>=0) close(fd_);
    }

    bool begin() {
        if(!meta_ || active_) return false;
        if(ioctl(fd_,PERF_EVENT_IOC_ENABLE,0)<0) { error_=errno; return false; }
        active_=true;
        return true;
    }

    int error() const { return error_; }

    void end(int output,const char* name,long long begin,long long end) {
        ioctl(fd_,PERF_EVENT_IOC_DISABLE,0);
        active_=false;
        const auto head=__atomic_load_n(&meta_->data_head,__ATOMIC_ACQUIRE);
        auto next=meta_->data_tail;
        const auto tid=syscall(SYS_gettid);
        if(end-begin>=4000000 && head-next<=meta_->data_size) {
            std::string lines;
            std::uint64_t lost=0;
            while(next+sizeof(perf_event_header)<=head) {
                perf_event_header h{};
                copy(&h,next,sizeof(h));
                if(h.size<sizeof(h) || next+h.size>head) break;
                if(h.type==PERF_RECORD_SAMPLE && h.size>=sizeof(h)+3*sizeof(std::uint64_t)) {
                    std::uint64_t sample[3]{};
                    copy(sample,next+sizeof(h),sizeof(sample));
                    const auto count=std::min<std::uint64_t>(sample[2],(h.size-sizeof(h)-sizeof(sample))/8);
                    char prefix[190];
                    const auto n=snprintf(prefix,sizeof(prefix),"%s,%ld,%lld,%lld,%llu,%llx",
                        name,tid,begin,end,static_cast<unsigned long long>(sample[1]),static_cast<unsigned long long>(sample[0]));
                    lines.append(prefix,n);
                    for(std::uint64_t i=0;i<count;++i) {
                        std::uint64_t address=0;
                        copy(&address,next+sizeof(h)+sizeof(sample)+i*8,8);
                        if(address==0 || address>=static_cast<std::uint64_t>(PERF_CONTEXT_MAX) || address==sample[0]) continue;
                        char field[32];
                        const auto size=snprintf(field,sizeof(field),";%llx",static_cast<unsigned long long>(address));
                        lines.append(field,size);
                    }
                    lines.push_back('\n');
                } else if(h.type==PERF_RECORD_LOST && h.size>=sizeof(h)+2*sizeof(std::uint64_t)) {
                    std::uint64_t record[2]{};
                    copy(record,next+sizeof(h),sizeof(record));
                    lost+=record[1];
                }
                next+=h.size;
            }
            if(lost) std::fprintf(stderr,"GMC %s lost %llu stack samples\n",name,static_cast<unsigned long long>(lost));
            if(!lines.empty() && write(output,lines.data(),lines.size())!=ssize_t(lines.size()))
                std::fprintf(stderr,"GMC stack sample write failed\n");
        }
        __atomic_store_n(&meta_->data_tail,head,__ATOMIC_RELEASE);
    }

private:
    void copy(void* to,std::uint64_t at,std::size_t size) const {
        const auto offset=at%meta_->data_size;
        const auto count=std::min<std::size_t>(size,meta_->data_size-offset);
        std::memcpy(to,bytes_+offset,count);
        if(size>count) std::memcpy(static_cast<char*>(to)+count,bytes_,size-count);
    }

    int fd_=-1, error_=0;
    std::size_t length_=0;
    perf_event_mmap_page* meta_=nullptr;
    const char* bytes_=nullptr;
    bool active_=false;
};

}
