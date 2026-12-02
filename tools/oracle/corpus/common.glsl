#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_spirv_intrinsics : enable
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// Shared ABI of every corpus kernel: descriptor-free. A 32-byte push block holds the device addresses of the 256-word
// input and the 1024-word output (4 words per invocation, 4 workgroups of 64), n = 256 and three kernel parameters.
// The AMD driver maps the block to user SGPRs s2..s9, so its code reaches both buffers with `global_*` instructions
// and no driver-private descriptor table.
layout(local_size_x = 64) in;
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer InRef { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer OutRef { uint v[]; };
layout(push_constant) uniform P { uvec2 in_addr; uvec2 out_addr; uint n; uint a; uint b; uint c; } pc;
#define src (InRef(pc.in_addr).v)
#define dst (OutRef(pc.out_addr).v)
