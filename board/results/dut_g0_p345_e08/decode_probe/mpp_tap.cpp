#include <rockchip/rk_mpi.h>
#include <rockchip/mpp_frame.h>
#include <rockchip/mpp_packet.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {
MppApi original, tapped;
int fd=-1;
std::once_flag setup;

long long timestamp() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1000000000LL*t.tv_sec+t.tv_nsec;
}

MPP_RET put(MppCtx ctx,MppPacket packet) {
    const auto start=timestamp();
    const auto pts=mpp_packet_get_pts(packet);
    const auto length=mpp_packet_get_length(packet);
    const auto eos=mpp_packet_get_eos(packet);
    const auto ret=original.decode_put_packet(ctx,packet);
    if(fd>=0) dprintf(fd,"put,%lld,%lld,%lld,%d,%u,%zu\n",static_cast<long long>(pts),start,timestamp(),ret,eos,length);
    return ret;
}

MPP_RET get(MppCtx ctx,MppFrame* frame) {
    const auto start=timestamp();
    const auto ret=original.decode_get_frame(ctx,frame);
    const auto end=timestamp();
    if(fd>=0 && ret==MPP_OK && *frame) {
        auto f=*frame;
        dprintf(fd,"get,%lld,%lld,%lld,%d,%u,%u\n",static_cast<long long>(mpp_frame_get_pts(f)),start,end,
            ret,mpp_frame_get_eos(f),mpp_frame_get_info_change(f));
    }
    return ret;
}

MPP_RET decode(MppCtx ctx,MppPacket packet,MppFrame* frame) {
    const auto start=timestamp();
    const auto pts=packet?mpp_packet_get_pts(packet):-1;
    const auto ret=original.decode(ctx,packet,frame);
    const auto end=timestamp();
    if(fd>=0 && ret==MPP_OK && frame && *frame) {
        auto f=*frame;
        dprintf(fd,"decode,%lld,%lld,%lld,%d,%u,%u,%lld\n",static_cast<long long>(mpp_frame_get_pts(f)),
            start,end,ret,mpp_frame_get_eos(f),mpp_frame_get_info_change(f),static_cast<long long>(pts));
    }
    return ret;
}
}

extern "C" MPP_RET mpp_create(MppCtx* ctx,MppApi** mpi) {
    static auto call=reinterpret_cast<decltype(&mpp_create)>(dlsym(RTLD_NEXT,"mpp_create"));
    if(!call) std::abort();
    const auto ret=call(ctx,mpi);
    const char* path=std::getenv("DUT_MPP_TAP");
    if(ret==MPP_OK && path && (*mpi)->size==sizeof(MppApi)) {
        std::call_once(setup,[&] {
            fd=open(path,O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC,0644);
            if(fd>=0) {
                original=tapped=**mpi;
                tapped.decode=decode;
                tapped.decode_put_packet=put;
                tapped.decode_get_frame=get;
            }
        });
        if(fd>=0) *mpi=&tapped;
    }
    return ret;
}

extern "C" MPP_RET mpp_init(MppCtx ctx,MppCtxType type,MppCodingType coding) {
    static auto call=reinterpret_cast<decltype(&mpp_init)>(dlsym(RTLD_NEXT,"mpp_init"));
    if(!call) std::abort();
    const auto ret=call(ctx,type,coding);
    if(ret==MPP_OK && fd>=0 && type==MPP_CTX_DEC && std::getenv("DUT_MPP_IMMEDIATE")) {
        RK_U32 enabled=1;
        const auto ctl=original.control(ctx,MPP_DEC_SET_IMMEDIATE_OUT,&enabled);
        dprintf(fd,"immediate,0,0,%lld,%d,0,0\n",timestamp(),ctl);
    }
    return ret;
}

namespace {
using HalCall=MPP_RET(*)(void*,void*);

// Both arguments are pointers to MPP-owned objects.
MPP_RET hal_trace(HalCall call,const char* stage,void* context,void* task) {
    if(!call) std::abort();
    const auto start=timestamp();
    const auto ret=call(context,task);
    const auto end=timestamp();
    if(fd>=0) dprintf(fd,"%s,-1,%lld,%lld,%d,0,0\n",stage,start,end,ret);
    return ret;
}
}

extern "C" MPP_RET vdpu1_mpg4d_start(void* context,void* task) {
    static auto call=reinterpret_cast<HalCall>(dlsym(RTLD_NEXT,"vdpu1_mpg4d_start"));
    return hal_trace(call,"hal_start",context,task);
}
extern "C" MPP_RET vdpu2_mpg4d_start(void* context,void* task) {
    static auto call=reinterpret_cast<HalCall>(dlsym(RTLD_NEXT,"vdpu2_mpg4d_start"));
    return hal_trace(call,"hal_start",context,task);
}
extern "C" MPP_RET vdpu1_mpg4d_wait(void* context,void* task) {
    static auto call=reinterpret_cast<HalCall>(dlsym(RTLD_NEXT,"vdpu1_mpg4d_wait"));
    return hal_trace(call,"hal_wait",context,task);
}
extern "C" MPP_RET vdpu2_mpg4d_wait(void* context,void* task) {
    static auto call=reinterpret_cast<HalCall>(dlsym(RTLD_NEXT,"vdpu2_mpg4d_wait"));
    return hal_trace(call,"hal_wait",context,task);
}
