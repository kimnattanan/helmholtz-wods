#version 450
//! Pass D stub: height = Re(u * e^{-iωt}); vsync off at present time.

#define PI 3.14159265359

layout(location = 0) out vec4 out_color;

layout(binding = 0, rg32f) uniform readonly image2D field_image;

layout(std430, binding = 1) readonly buffer ErrorPlot {
    vec4 rows[]; // walks, rmse_hybrid, rmse_wos, unused
};

layout(push_constant) uniform Push {
    vec2 resolution;
    float phase;
    float plot_count;
    uint demo;
} pc;

const float plot_height = 80.0;

void main() {
    vec4 fragCoord = gl_FragCoord;
    fragCoord.y = pc.resolution.y - fragCoord.y;

    ivec2 field_size = imageSize(field_image);
    vec2 uv = fragCoord.xy / pc.resolution;
    ivec2 pix = ivec2(min(vec2(field_size) - vec2(1.0), floor(uv * vec2(field_size))));
    vec2 u = imageLoad(field_image, pix).rg;

    float phase = pc.phase;

    if (pc.demo != 0u) {
        phase *= 2.0;
        phase -= uv.x * 0.5 * 2.0 * PI; // moving phase
    }

    float c = cos(phase);
    float s = sin(phase);
    float height = u.x * c + u.y * s; // Re(u * e^{-iφ}) with φ=phase
    float shade = height * 0.5 + 0.5;
    int n = int(pc.plot_count + 0.5);
    if (n <= 0 || fragCoord.y >= plot_height) {
        out_color = vec4(vec3(shade), 1.0);
        
        if (pc.demo != 0u) {
            float bottom = length(u) * (-2.0);
            out_color = vec4(mix(vec3(240, 200, 130)/255.0, vec3(69.0, 123.0, 130.0)/255.0, clamp(height - bottom, 0.0, 1.0)), 1.0);
        }
        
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
