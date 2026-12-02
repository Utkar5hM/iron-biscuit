// Discard on an exact screen-space pattern, fine derivatives of a smooth value computed before the kill.
#version 460
layout(location = 1) in vec2 uv;
layout(location = 0) out vec4 o;
void main() {
    float v = uv.x * uv.y;
    vec2 d = vec2(dFdxFine(v), dFdyFine(v));
    uvec2 f = uvec2(gl_FragCoord.xy);
    if (((f.x ^ f.y) & 3u) == 0u) {
        discard;
    }
    o = min(vec4(abs(d) * 16.0, uv), vec4(1.0));
}
