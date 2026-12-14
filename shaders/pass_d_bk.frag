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

void demo(ivec2 field_size, vec2 uv, ivec2 pix, float c, float s, float height) {
    vec2 p = uv * pc.tank_size;
    float d = pc.node_count == 0u ? 1e9 : obstacle_distance(p);   // < 0: sand

    const vec3 deep  = vec3(0.10, 0.32, 0.45);
    const vec3 shallow = vec3(0.25, 0.65, 0.68);
    const vec3 sand_dry = vec3(0.94, 0.80, 0.55);
    const vec3 sand_wet = vec3(0.70, 0.58, 0.40);
    const vec3 foam_col = vec3(0.95, 0.97, 1.00);

    if (d < 0.0) {
        // Wet sand: how far the swash reaches depends on the solved height at the nearest water point.
        float e = 1e-3;
        vec2 n = normalize(vec2(obstacle_distance(p + vec2(e, 0)) - obstacle_distance(p - vec2(e, 0)),
                                obstacle_distance(p + vec2(0, e)) - obstacle_distance(p - vec2(0, e))));
        vec2 shore = p - n * (d - 2.0 * e);                      // step out onto the water side
        ivec2 sq = ivec2(shore / pc.tank_size * vec2(field_size));
        float h_shore = height_at(sq, field_size, c, s);
        float reach = 0.03 * clamp(0.5 + 0.5 * h_shore, 0.0, 1.0);
        float wet = smoothstep(reach, 0.0, -d);
        out_color = vec4(mix(sand_dry, sand_wet, wet), 1.0);
        return;
    }

    // Water: slope from finite differences of the solved height -> normal -> lighting.
    float hx = height_at(pix + ivec2(1, 0), field_size, c, s) - height_at(pix - ivec2(1, 0), field_size, c, s);
    float hy = height_at(pix + ivec2(0, 1), field_size, c, s) - height_at(pix - ivec2(0, 1), field_size, c, s);
    vec3 nrm = normalize(vec3(-hx * 4.0, -hy * 4.0, 1.0));
    vec3 L = normalize(vec3(-0.4, 0.5, 0.8));
    float diff = max(dot(nrm, L), 0.0);
    float spec = pow(max(dot(reflect(-L, nrm), vec3(0, 0, 1)), 0.0), 40.0);

    // Depth tint: shallower near the shore (proxy: distance to the beach).
    vec3 water = mix(shallow, deep, smoothstep(0.0, 0.2, d));
    water *= 0.6 + 0.4 * diff;

    // Foam: on crests, and a breaking band near the shore that pulses with the local height.
    float crest = smoothstep(0.6, 0.9, height);
    float surf  = smoothstep(0.04, 0.0, d) * clamp(0.5 + 0.5 * height, 0.0, 1.0);
    float foam = clamp(crest + surf, 0.0, 1.0);

    out_color = vec4(mix(water, foam_col, foam) + spec * 0.3, 1.0);
}

const float plot_height = 80.0;

void main() {
    vec4 fragCoord = gl_FragCoord;
    fragCoord.y = pc.resolution.y - fragCoord.y;

    ivec2 field_size = imageSize(field_image);
    vec2 uv = fragCoord.xy / pc.resolution;
    ivec2 pix = ivec2(min(vec2(field_size) - vec2(1.0), floor(uv * vec2(field_size))));
    vec2 u = imageLoad(field_image, pix).rg;

    float phase = pc.phase;
    float c = cos(phase);
    float s = sin(phase);
    float height = u.x * c + u.y * s; // Re(u * e^{-iφ}) with φ=phase

    if (pc.demo != 0u) {
        demo(field_size, uv, pix, c, s, height);
        return;
    }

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
