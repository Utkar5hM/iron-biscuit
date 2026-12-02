// Bindless: a non-uniform index (flat, per triangle) into a sampled-image array plus a separate sampler (explicit
// LOD: the driver waterfall loop holds no implicit-derivative sample).
#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(set = 0, binding = 0) uniform texture2D texs[4];
layout(set = 0, binding = 1) uniform sampler smp;
layout(location = 0) flat in uvec2 id;
layout(location = 0) out vec4 o;
void main() {
    uint k = (id.y >> 1u) & 3u;
    vec2 t = (vec2(uvec2(gl_FragCoord.xy) & 3u) + 0.5) * 0.25;
    o = min(textureLod(sampler2D(texs[nonuniformEXT(k)], smp), t, 0.0), vec4(1.0));
}
