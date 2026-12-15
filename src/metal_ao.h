#ifndef BLUEDRAFT_BAKER_METAL_AO_H
#define BLUEDRAFT_BAKER_METAL_AO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float axis[3];
    float _pad0;
    float u[3];
    float _pad1;
    float v[3];
    float _pad2;
} BdMetalView;

typedef struct {
    float p[3];
    float ao;
    float n[3];
    float grime;
} BdMetalAoSample;

typedef struct BdMetalShadowSet BdMetalShadowSet;
typedef struct BdMetalAoBuf BdMetalAoBuf;

/* Kick off Metal device & pipeline initialization asynchronously on a background queue
 * so cold GPU startup (~30-40ms) overlaps completely with GLB reading and UV rasterization. */
void bd_metal_ao_warmup_async(void);

/* Returns 1 if an Apple Metal GPU device and compiled shader library are available, else 0. */
int bd_metal_ao_available(void);

/* Allocate a zero-copy Unified Memory Metal buffer holding `count` AoSamples.
 * On success returns a handle and sets `*out_ptr` to the shared CPU/GPU base pointer. */
BdMetalAoBuf *bd_metal_ao_buf_alloc(size_t count, BdMetalAoSample **out_ptr);

/* Free a Unified Memory AoSample buffer. */
void bd_metal_ao_buf_free(BdMetalAoBuf *buf);

/* Build a GPU depth shadow-map array for one occluder set (`points` are centered around `center`).
 * Commits asynchronously on the shared Metal command queue so GPU depth rasterization overlaps
 * with CPU UV rasterization. Returns NULL on failure (caller falls back to CPU). */
BdMetalShadowSet *bd_metal_shadows_build(
    const float *points_xyz, /* point_count * 3 floats */
    size_t point_count,
    const uint32_t *indices, /* face_count * 3 u32s */
    size_t face_count,
    const BdMetalView *views,
    uint32_t view_count,
    const float center[3],
    float radius,
    uint32_t n,
    float scale
);

/* Free a GPU shadow-map set. */
void bd_metal_shadows_free(BdMetalShadowSet *set);

/* Shade a zero-copy Unified Memory `BdMetalAoBuf` in place on the Metal GPU (zero copy). */
int bd_metal_shadows_shade_buf(
    const BdMetalShadowSet *set,
    BdMetalAoBuf *buf,
    size_t sample_count,
    const uint32_t *active_indices,
    size_t active_count,
    int ground
);

/* Shade a plain host slice `samples` in place on the Metal GPU (copies into shared buffer). */
int bd_metal_shadows_shade(
    const BdMetalShadowSet *set,
    BdMetalAoSample *samples,
    size_t sample_count,
    const uint32_t *active_indices,
    size_t active_count,
    int ground
);

#ifdef __cplusplus
}
#endif

#endif
