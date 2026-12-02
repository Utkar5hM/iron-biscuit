#version 460
#extension GL_EXT_samplerless_texture_functions : require
// Spec 12 §9 P4 host fragment shader. texelFetch ONLY (no sampler, no filtering): each pixel is an exact integer-mapped
// texel copy of texture `tex_slot`, mip `lod`, array layer `layer`. The harness replaces the TEXTURES line below with the
// image declarations and two switches with CONSTANT indices only (no dynamic or non-uniform descriptor indexing feature):
//   PushImages (iGPU, PushUbo): 8 sampled 2D-array images at bindings 1..=8 per draw batch; tex_slot = 0..bound-1.
//   Heap (RTX, HeapPushAddress): `texture2DArray tex[N]` at binding 1 over the resource-heap slots (constant-offset mapping,
//   array stride = slot stride); tex_slot = heap slot index.
// The switches default to a 1x1 size / zero texel; lod and layer are clamped to the image (dummy descriptors never break).
// Output packing (RGBA8_UNORM target, bytes round-trip exactly): fmt_kind 0 RGBA8 / 2 BC1 / 3 BC3 / 5 BC7 -> rgba;
// 4 BC5 -> (r, g, 0, 255); 1 D32_SFLOAT -> the 4 bytes of floatBitsToUint(depth), little-endian, in r,g,b,a.
//   glslc --target-env=vulkan1.3 -O -fshader-stage=frag
// @TEXTURES@
layout(location = 0) flat in uvec4 vRect; // x0, y0, w, h (pixels)
layout(location = 1) flat in uvec4 vTex;  // tex_slot, lod, layer, fmt_kind
layout(location = 0) out vec4 outColor;

void main() {
    int lod = min(int(vTex.y), max(levels(vTex.x) - 1, 0));
    ivec3 sz = dims(vTex.x, lod);
    ivec2 rel = ivec2(gl_FragCoord.xy) - ivec2(vRect.xy);
    ivec2 t = clamp((rel * sz.xy) / max(ivec2(vRect.zw), ivec2(1)), ivec2(0), sz.xy - 1);
    int layer = min(int(vTex.z), sz.z - 1);
    vec4 s = fetch(vTex.x, ivec3(t, layer), lod);
    uvec4 b;
    if (vTex.w == 1u) {
        uint bits = floatBitsToUint(s.r);
        b = uvec4(bits & 255u, (bits >> 8u) & 255u, (bits >> 16u) & 255u, bits >> 24u);
    } else {
        if (vTex.w == 4u) s = vec4(s.r, s.g, 0.0, 1.0);
        b = uvec4(s * 255.0 + 0.5);
    }
    outColor = vec4(b) / 255.0;
}
