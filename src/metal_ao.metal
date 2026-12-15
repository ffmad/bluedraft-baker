#include <metal_stdlib>
using namespace metal;

struct ViewParams {
    packed_float3 axis;
    float _pad0;
    packed_float3 u;
    float _pad1;
    packed_float3 v;
    float _pad2;
};

struct ShadowUniforms {
    float scale;
    float half_n;
    float inv_n;
    float radius;
    float inv_two_radius;
    uint n;
    uint view_count;
    uint _pad;
};

struct ShadowOut {
    float4 position [[position]];
    uint layer [[render_target_array_index]];
};

// Instanced layered vertex shader: renders all `view_count` orthographic depth shadow maps
// in a single hardware draw call (`instance_id = 0..view_count-1`).
vertex ShadowOut shadow_vert(
    const device packed_float3 *points [[buffer(0)]],
    const device ViewParams *views [[buffer(1)]],
    constant ShadowUniforms &u [[buffer(2)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]]
) {
    float3 p = float3(points[vid]);
    ViewParams vw = views[iid];
    float px = dot(float3(vw.u), p) * u.scale + u.half_n;
    float py = dot(float3(vw.v), p) * u.scale + u.half_n;
    float pz = dot(float3(vw.axis), p);

    // Metal NDC: x in [-1, +1] maps to [0, n]; y in [+1, -1] maps to top-down [0, n].
    float ndc_x = px * (2.0f * u.inv_n) - 1.0f;
    float ndc_y = 1.0f - py * (2.0f * u.inv_n);
    // Larger `pz` is closer to the directional hemisphere sample -> map [-radius, +radius] -> (0, 1].
    float ndc_z = clamp((pz + u.radius) * u.inv_two_radius, 1e-6f, 1.0f);

    ShadowOut out;
    out.position = float4(ndc_x, ndc_y, ndc_z, 1.0f);
    out.layer = iid;
    return out;
}

// Matches Rust `#[repr(C)] pub struct AoSample` (32 bytes) identically.
struct AoSample {
    packed_float3 p;
    float ao;
    packed_float3 n;
    float grime;
};

struct ShadeUniforms {
    packed_float3 center;
    float radius;
    float scale;
    float half_n;
    float b;
    float bias;
    float bias_dirt;
    float close_dist;
    float ground_cutoff;
    uint n;
    uint view_count;
    uint sample_count;
    uint ground;
    uint use_indices;
};

kernel void ao_shade_kernel(
    device AoSample *samples [[buffer(0)]],
    constant ViewParams *views [[buffer(1)]],
    constant ShadeUniforms &u [[buffer(2)]],
    const device uint *active_indices [[buffer(3)]],
    depth2d_array<float, access::read> shadow_maps [[texture(0)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= u.sample_count) {
        return;
    }
    uint idx = (u.use_indices != 0u) ? active_indices[tid] : tid;
    AoSample h = samples[idx];
    float3 hp = float3(h.p);
    float3 hn = float3(h.n);
    float3 p = hp - float3(u.center) + hn * u.b;

    float total = 0.0f;
    float vis = 0.0f;
    float dirt = 0.0f;
    uint max_idx = u.n - 1u;
    float two_r = 2.0f * u.radius;
    bool do_ground = (u.ground != 0u);

    for (uint vi = 0u; vi < u.view_count; ++vi) {
        ViewParams vw = views[vi];
        float3 axis = float3(vw.axis);
        float w = dot(axis, hn);
        if (w <= 0.08f) {
            continue;
        }
        float fu = dot(float3(vw.u), p) * u.scale + u.half_n;
        float fv = dot(float3(vw.v), p) * u.scale + u.half_n;
        float d_ax = dot(axis, p);

        uint iu = min(uint(max(0.0f, fu)), max_idx);
        uint iv = min(uint(max(0.0f, fv)), max_idx);

        float d_tex = shadow_maps.read(uint2(iu, iv), vi);
        float zmap = (d_tex > 0.0f) ? (d_tex * two_r - u.radius) : -1e9f;
        float dz = zmap - d_ax;
        bool occ = (dz > u.bias);

        if (do_ground && axis.y < -0.05f) {
            float d = -hp.y / axis.y;
            if (d > u.b) {
                occ = occ || (d < u.ground_cutoff);
                if (d < u.close_dist && (dz <= 0.0f || d < dz)) {
                    dz = d;
                }
            }
        }
        total += w;
        if (!occ) {
            vis += w;
        }
        if (dz > u.bias_dirt && dz < u.close_dist) {
            dirt += w;
        }
    }

    total = max(total, 1e-4f);
    float ao = min(1.0f, 0.20f + 0.82f * pow(clamp(vis / total, 0.0f, 1.0f), 0.72f));
    float grime = min(1.0f, dirt / total * 1.65f);
    samples[idx].ao = ao;
    samples[idx].grime = grime;
}
