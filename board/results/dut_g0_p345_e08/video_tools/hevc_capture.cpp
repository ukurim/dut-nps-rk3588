#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <gst/gst.h>

#include <string>
#include <time.h>

// Copy the ingress, decoded and appsink PTS timelines independently. HEVC
// can leave entries missing in the legacy complete-window collector.
static GstPadProbeReturn stamp(GstPad*, GstPadProbeInfo* info, gpointer label) {
    const auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    if (buffer && GST_BUFFER_PTS_IS_VALID(buffer)) {
        static auto* output = std::fopen(std::getenv("DUT_HEVC_TIMESTAMPS"), "w");
        if (!output) return GST_PAD_PROBE_OK;
        timespec now{};
        clock_gettime(CLOCK_MONOTONIC, &now);
        std::fprintf(output, "%s\t%" G_GUINT64_FORMAT "\t%lld\n",
                     static_cast<const char*>(label), GST_BUFFER_PTS(buffer),
                     now.tv_sec * 1000000000LL + now.tv_nsec);
        std::fflush(output);
    }
    return GST_PAD_PROBE_OK;
}

struct Pacer {
    GstClockTime first = GST_CLOCK_TIME_NONE;
    timespec base{};
};

static GstPadProbeReturn pace(GstPad*, GstPadProbeInfo* info, gpointer opaque) {
    const auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    if (!buffer || !GST_BUFFER_DTS_IS_VALID(buffer)) return GST_PAD_PROBE_OK;
    auto& pacer = *static_cast<Pacer*>(opaque);
    const auto dts = GST_BUFFER_DTS(buffer);
    if (pacer.first == GST_CLOCK_TIME_NONE) {
        pacer.first = dts;
        clock_gettime(CLOCK_MONOTONIC,&pacer.base);
    }
    if (dts < pacer.first) return GST_PAD_PROBE_OK;
    const auto delta = dts - pacer.first + pacer.base.tv_nsec;
    timespec target{pacer.base.tv_sec + static_cast<time_t>(delta / GST_SECOND),
                    static_cast<long>(delta % GST_SECOND)};
    while (clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&target,nullptr) == EINTR) {}
    return GST_PAD_PROBE_OK;
}

extern "C" GstElement* gst_parse_launch(const gchar* description, GError** error) {
    using Parse = GstElement* (*)(const gchar*, GError**);
    static auto library = dlopen("libgstreamer-1.0.so.0", RTLD_NOW | RTLD_LOCAL);
    static auto parse = library ? reinterpret_cast<Parse>(dlsym(library, "gst_parse_launch")) : nullptr;
    if (!parse) return nullptr;
    std::string pipeline(description);
    const std::string h264 = "! h264parse ! identity sync=true ";
    const auto offset = pipeline.find(h264);
    if (offset == std::string::npos || pipeline.find("mppvideodec name=decoder") == std::string::npos)
        return parse(description, error);
    pipeline.replace(offset, h264.size(), "! h265parse ! identity name=dut_pacer sync=false ");
    auto* graph = parse(pipeline.c_str(), error);
    if (!graph) return graph;
    auto* pacer = gst_bin_get_by_name(GST_BIN(graph), "dut_pacer");
    auto* pacing_pad = gst_element_get_static_pad(pacer, "sink");
    gst_pad_add_probe(pacing_pad, GST_PAD_PROBE_TYPE_BUFFER, pace, new Pacer{},
                      [](gpointer p){ delete static_cast<Pacer*>(p); });
    gst_object_unref(pacing_pad);
    gst_object_unref(pacer);
    if (!std::getenv("DUT_HEVC_TIMESTAMPS")) return graph;
    struct Tap {const char* element; const char* pad; const char* label;};
    for (const auto& tap : {Tap{"decoder","sink","ingress"}, Tap{"decoder","src","decoded"},
                            Tap{"frames","sink","appsink"}}) {
        auto* element = gst_bin_get_by_name(GST_BIN(graph), tap.element);
        auto* pad = gst_element_get_static_pad(element, tap.pad);
        gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, stamp, const_cast<char*>(tap.label), nullptr);
        gst_object_unref(pad);
        gst_object_unref(element);
    }
    return graph;
}
