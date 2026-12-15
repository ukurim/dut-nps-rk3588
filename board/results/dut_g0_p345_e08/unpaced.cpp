#include <dlfcn.h>
#include <gst/gst.h>
#include <string>

// The shared capture API always paces its MP4 input, including keep-all mode.
// Only the DUT throughput arm disables that clock and retains sink backpressure.
extern "C" GstElement* gst_parse_launch(const gchar* description,GError** error) {
    using Parse = GstElement*(*)(const gchar*,GError**);
    static auto library=dlopen("libgstreamer-1.0.so.0",RTLD_NOW|RTLD_LOCAL);
    static auto parse=library ? reinterpret_cast<Parse>(dlsym(library,"gst_parse_launch")) : nullptr;
    if (!parse) return nullptr;
    std::string pipeline(description);
    const std::string pace="identity sync=true ! mppvideodec name=decoder ";
    auto at=pipeline.find(pace);
    if (at!=std::string::npos) pipeline.replace(at,pace.size(),"identity sync=false ! mppvideodec name=decoder ");
    return parse(pipeline.c_str(),error);
}
