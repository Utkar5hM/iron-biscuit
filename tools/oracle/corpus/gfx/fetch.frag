// texelFetch (OpImageFetch) on a sampled-only texture (R8G8B8A8_SRGB or R4G4_UNORM_PACK8; neither has the
// STORAGE_IMAGE feature on either GPU).
#version 460
layout(set = 0, binding = 0) uniform sampler2D tex;
layout(location = 0) out vec4 o;
void main() {
    ivec2 f = ivec2(gl_FragCoord.xy);
    o = min(texelFetch(tex, (f >> 1) & 7, 0), vec4(1.0));
}
