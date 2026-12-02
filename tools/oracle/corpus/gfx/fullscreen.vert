// One screen-covering triangle with a per-vertex w (perspective-correct interpolation) and smooth outputs.
#version 460
layout(location = 0) out vec4 col;
layout(location = 1) out vec2 uv;
void main() {
    uint vi = uint(gl_VertexIndex);
    vec2 p = vec2(float((vi & 1u) << 2), float((vi >> 1u) << 2)) - 1.0;
    float w = 1.0 + 0.5 * float(vi);
    gl_Position = vec4(p * w, 0.0, w);
    uv = p * 0.5 + 0.5;
    col = vec4(uv, 0.25 + 0.25 * float(vi), 1.0);
}
