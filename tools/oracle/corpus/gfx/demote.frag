// Demote to helper on an exact pattern, then fine derivatives: demoted lanes keep feeding the quad.
#version 460
#extension GL_EXT_demote_to_helper_invocation : require
layout(location = 1) in vec2 uv;
layout(location = 0) out vec4 o;
void main() {
    uvec2 f = uvec2(gl_FragCoord.xy);
    if (((f.x + f.y) & 3u) == 1u) {
        demote;
    }
    float v = uv.x * uv.x + uv.y;
    o = min(vec4(abs(dFdxFine(v)) * 8.0, abs(dFdyFine(v)) * 8.0, v * 0.5, 1.0), vec4(1.0));
}
