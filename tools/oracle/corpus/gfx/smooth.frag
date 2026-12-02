// Smooth (perspective) interpolation of two attributes.
#version 460
layout(location = 0) in vec4 col;
layout(location = 1) in vec2 uv;
layout(location = 0) out vec4 o;
void main() {
    o = min(col * vec4(uv.y, 1.0, uv.x, 1.0), vec4(1.0));
}
