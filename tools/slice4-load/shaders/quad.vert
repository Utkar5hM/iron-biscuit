#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
// Spec 12 §9 P4 host vertex shader (1024x576 target). No vertex inputs: the draw is vkCmdDrawIndexedIndirect over instgen's
// 1536 indices (instanceCount 1); gl_VertexIndex = quad * 4 + corner. Rasterizer state: cull NONE, depth LESS.
// Frame constants come through the Slice 2 constant path, bank 0 (set 0, binding 0), never raw push constants:
//   -DHEAP  HeapPushAddress: UBO at the rebased push address, 16 B block index at push byte 24 (CONSTANT_PUSH_OFFSET + 8).
//   (none)  PushUbo: push-descriptor UBO at its exact 16 B-aligned base.
// Constants (one uvec4): .xy = BDA of the draw batch's 256 instance records, .z = depth index of its first quad
// (batch * 256). Depth = (z + quad) / 2049 so overlap order is the deterministic batch/instgen order (<= 8 batches).
// Rects are whole pixels, so NDC edges are exact after the rasterizer's sub-pixel snap. Texel coordinates are NOT
// interpolated (integer varyings must be flat): the fragment shader maps pixel -> texel from the flat rect.
//   glslc --target-env=vulkan1.3 -O [-DHEAP] -fshader-stage=vert quad.vert
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer InstRef { uint w[]; };
#ifdef HEAP
layout(set = 0, binding = 0, std140) uniform U { uvec4 v[16]; } u;
layout(push_constant) uniform P { layout(offset = 24) uint idx; } pc;
#define FRAME_CONSTANTS u.v[pc.idx]
#else
layout(set = 0, binding = 0, std140) uniform U { uvec4 v; } u;
#define FRAME_CONSTANTS u.v
#endif
layout(location = 0) flat out uvec4 vRect; // x0, y0, w, h (pixels)
layout(location = 1) flat out uvec4 vTex;  // tex_slot, lod, layer, fmt_kind

void main() {
    uvec4 fc = FRAME_CONSTANTS;
    uint q = uint(gl_VertexIndex) >> 2u, corner = uint(gl_VertexIndex) & 3u;
    InstRef ir = InstRef(fc.xy);
    uint o = q * 8u;
    uint r0 = ir.w[o + 0u], r1 = ir.w[o + 1u];
    uint x0 = r0 & 0xffffu, y0 = r0 >> 16u, w = r1 & 0xffffu, h = r1 >> 16u;
    uint px = x0 + (corner & 1u) * w, py = y0 + (corner >> 1u) * h;
    vRect = uvec4(x0, y0, w, h);
    vTex = uvec4(ir.w[o + 2u], ir.w[o + 3u], ir.w[o + 4u], ir.w[o + 5u]);
    gl_Position = vec4(float(int(px) * 2 - 1024) / 1024.0, float(int(py) * 2 - 576) / 576.0, float(fc.z + q) / 2049.0, 1.0);
}
