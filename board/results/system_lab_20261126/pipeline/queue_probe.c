#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <gst/gst.h>
#include <gst/app/gstappsink.h>

/* Applies after parsing and before the caller starts playback. This library is loaded
 * only by the optional queue comparison. The archived production plugin is untouched. */
GstElement *gst_parse_launch(const gchar *desc, GError **error) {
    typedef GstElement *(*Parse)(const gchar *, GError **);
    static Parse parse;
    if (!parse) {
        void *gst = dlopen("libgstreamer-1.0.so.0", RTLD_LAZY | RTLD_NOLOAD);
        parse = gst ? (Parse)dlsym(gst, "gst_parse_launch") : NULL;
        if (!parse) { fprintf(stderr, "Cannot resolve the GStreamer parser\n"); abort(); }
    }
    GstElement *pipe = parse(desc, error);
    const char *depth = getenv("MOT_LAB_APPSINK_DEPTH");
    if (!depth || !pipe || !GST_IS_BIN(pipe)) return pipe;
    GstElement *item = gst_bin_get_by_name(GST_BIN(pipe), "frames");
    if (!item) return pipe;
    char *stop;
    long value = strtol(depth, &stop, 10);
    if (*stop || (value!=1 && value!=2 && value!=4) || !GST_IS_APP_SINK(item)) abort();
    GstAppSink *sink=GST_APP_SINK(item);
    unsigned prev=gst_app_sink_get_max_buffers(sink);
    if (prev!=1 || !gst_app_sink_get_drop(sink)) abort();
    gst_app_sink_set_max_buffers(sink,(guint)value);
    unsigned actual=gst_app_sink_get_max_buffers(sink);
    const char *path=getenv("MOT_LAB_QUEUE_LOG");
    FILE *f=path ? fopen(path,"w") : NULL;
    if (!f || actual!=value) abort();
    fprintf(f,"previous,actual,drop\n%u,%u,%d\n",prev,actual,(int)gst_app_sink_get_drop(sink));
    fclose(f);
    gst_object_unref(item);
    return pipe;
}
