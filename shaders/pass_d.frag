#version 450
//! Pass D stub: height = Re(u * e^{-iωt}); vsync off at present time.

#define PI 3.14159265359

layout(location = 0) out vec4 out_color;

layout(binding = 0, rg32f) uniform readonly image2D field_image;

layout(std430, binding = 1) readonly buffer ErrorPlot {
    vec4 rows[]; // walks, rmse_hybrid, rmse_wos, unused
};

struct SdfNode {
    uint kind; // 0: circle, 1: box, 2: rounded box
    float radius;
    vec2 half_extents;
    mat3x2 transform;
    uint op_with_next; // 0: union, 1: intersection, 2: difference
    uint _pad;
};

layout(std430, binding = 2) readonly buffer SdfNodes {
    SdfNode nodes[];
};

layout(push_constant) uniform Push {
    vec2 resolution;
    float phase;
    float plot_count;
    uint demo;
    uint node_count;
    vec2 tank_size;
} pc;

vec2 world_to_local(vec2 p, mat3x2 transform) {
    const vec2 t = transform[2];
    const vec2 x = transform[0];
    const vec2 y = transform[1];
    const vec2 q = p - t;
    const float det = x.x * y.y - x.y * y.x;
    float inv = abs(det) < 1e-12 ? 1.0 : 1.0 / det;
    return vec2((q.x * y.y - q.y * y.x) * inv, (-q.x * x.y + q.y * x.x) * inv);
}

float sd_box(vec2 p, vec2 half_extents) {
    vec2 q = abs(p) - half_extents;
    return length(max(q,0.0)) + min(max(q.x,q.y),0.0);
}

float signed_distance(vec2 p, SdfNode node) {
    const vec2 q = world_to_local(p, node.transform);
    switch (node.kind) {
        case 0: // circle
            return length(q) - node.radius;
        case 1: // box
            return sd_box(q, node.half_extents);
        case 2: // rounded box
            return sd_box(q, node.half_extents) - node.radius;
    }
    return 0.0;
}

float obstacle_distance(vec2 p) {
    if (pc.node_count == 0u) return uintBitsToFloat(0x7F800000u);
    float acc = signed_distance(p, nodes[0]);
    for (uint i=1; i<pc.node_count; ++i) {
        const float d = signed_distance(p, nodes[i]);
        switch (nodes[i-1].op_with_next) {
            case 1: // intersection
                acc = max(acc, d);
                break;
            case 2: // difference
                acc = max(acc, -d);
                break;
            default: // union
                acc = min(acc, d);
        }
    }
    return acc;
}

float height_at(ivec2 q, ivec2 size, float c, float s) {
    vec2 v = imageLoad(field_image, clamp(q, ivec2(0), size - 1)).rg;
    return v.x * c + v.y * s;
}

void demo(vec2 u, vec2 uv) {
    float phase = 2.0 * pc.phase - uv.x * 0.5 * 2.0 * PI;
    float c = cos(phase);
    float s = sin(phase);
    float height = u.x * c + u.y * s; // Re(u * e^{-iφ}) with φ=phase
    float shade = height * 0.5 + 0.5;
    float bottom = length(u) * (-2.0);
    out_color = vec4(mix(vec3(240, 200, 130)/255.0, vec3(69.0, 123.0, 130.0)/255.0, clamp(height - bottom, 0.0, 1.0)), 1.0);
}

const float plot_height = 80.0;

void main() {
    vec4 fragCoord = gl_FragCoord;
    fragCoord.y = pc.resolution.y - fragCoord.y;

    ivec2 field_size = imageSize(field_image);
    vec2 uv = fragCoord.xy / pc.resolution;
    ivec2 pix = ivec2(min(vec2(field_size) - vec2(1.0), floor(uv * vec2(field_size))));
    vec2 u = imageLoad(field_image, pix).rg;

    if (pc.demo != 0u) {
        demo(u, uv);
        return;
    }

    float phase = pc.phase;
    float c = cos(phase);
    float s = sin(phase);
    float height = u.x * c + u.y * s; // Re(u * e^{-iφ}) with φ=phase

    float shade = height * 0.5 + 0.5;
    int n = int(pc.plot_count + 0.5);
    if (n <= 0 || fragCoord.y >= plot_height) {
        out_color = vec4(vec3(shade), 1.0);
        return;
    }

    float max_rmse = 1e-6;
    for (int i = 0; i < n; ++i) {
        max_rmse = max(max_rmse, max(rows[i].y, rows[i].z));
    }
    float bucket_w = pc.resolution.x / float(n);
    int bucket = clamp(int(fragCoord.x / bucket_w), 0, n - 1);
    float local = fract(fragCoord.x / bucket_w);
    float y_n = fragCoord.y / plot_height;
    float series = local < 0.5 ? rows[bucket].y : rows[bucket].z;
    float bar = series / max_rmse;
    vec3 bg = vec3(0.08, 0.09, 0.11);
    vec3 hybrid_col = vec3(0.25, 0.55, 0.95);
    vec3 wos_col = vec3(0.95, 0.55, 0.20);
    vec3 col = bg;
    if (y_n <= bar) col = local < 0.5 ? hybrid_col : wos_col;
    out_color = vec4(col, 1.0);
}
