// Flat integer inputs (v_interp_mov p0) and integer ALU: exact on every device. The smooth `uv` is read only by a
// guard no fragment takes (uv >= 0), which keeps it a separate param export for --plant-swapped-export.
#version 460
layout(location = 0) flat in uvec2 id;
layout(location = 1) in vec2 uv;
layout(location = 2) flat in uint tri;
layout(location = 0) out vec4 o;
void main() {
    uvec2 f = uvec2(gl_FragCoord.xy);
    uint h = (id.x ^ (id.y << 7u)) + ((f.x & 3u) * 0x01010101u) ^ (f.y << 3u);
    h ^= (h >> 13u) + tri;
    h = uv.x < -1.0 ? 0u : h;
    o = min(unpackUnorm4x8(h * 0x9e3779b1u), vec4(1.0));
}
