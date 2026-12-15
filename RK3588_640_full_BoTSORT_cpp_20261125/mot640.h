#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* One context per independent stream. The caller keeps its original detection
 * array through the call. row is a zero-based index into this frame's array.
 * xywh is the tracker publication before R0, in original-image coordinates.
 * The detection input has six float32 values per row: x1,y1,x2,y2,score,class.
 * lk is the original previous-to-current 3x3 affine in row-major float64. */
typedef struct {
    int32_t row, raw_id, id;
    float score;
    double xywh[4];
} Mot640Row;

typedef struct {
    double cpd_matrix[9];
    double cpd_ms, bot_ms, identity_ms;
    int32_t cpd_accepted, fields, changed_high, changed_low;
} Mot640Info;

void *mot640_create(void);
void mot640_destroy(void *context);
const char *mot640_error(void);
/* Streaming extension. Skip unsampled ticks, retaining the previous real CPD observations. */
int mot640_skip(void *context, int count);
const char *mot640_details(void *context, int *events);
/* Returns the number of published tracks, or -1 on error. Capacity must be
 * >= count. Empty frames still advance the tracker. Recreate after failure. */
int mot640_step(void *context, const float *detections, int count, const double *lk, Mot640Row *out,
                int capacity, Mot640Info *info);
#ifdef __cplusplus
}
#endif
