// A 4 x 4 grid of quads (two triangles each, 96 vertices) with flat integer outputs per triangle (first-vertex
// provoking), a second flat output and a smooth coordinate.
#version 460
layout(location = 0) flat out uvec2 id;
layout(location = 1) out vec2 uv;
layout(location = 2) flat out uint tri;
void main() {
    uint vi = uint(gl_VertexIndex);
    uint cell = vi / 6u;
    uint c = vi % 6u;
    c = c < 3u ? c : c - 2u;
    uvec2 q = uvec2(cell & 3u, cell >> 2u) + uvec2(c & 1u, c >> 1u);
    gl_Position = vec4(vec2(q) * 0.5 - 1.0, 0.0, 1.0);
    uv = vec2(q) * 0.25;
    id = uvec2(cell * 2654435761u, vi);
    tri = (vi / 3u) * 0x01000193u;
}
