// 16-bit float ALU on exact (flat and FragCoord) inputs: packed v_pk_* ops and f32 <-> f16 / u16 conversions. The
// results leave as raw f16 bits so the export path stays outside v_fma_mix* and SDWA half extracts.
#version 460
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
layout(location = 0) flat in uvec2 id;
layout(location = 0) out vec4 o;
void main() {
    uvec2 f = uvec2(gl_FragCoord.xy);
    f16vec2 a = f16vec2(vec2(f)) * float16_t(0.0625);
    f16vec2 b = unpackFloat2x16(id.x & 0x3bff3bffu);
    f16vec2 c = fma(a, b, f16vec2(float16_t(0.125), float16_t(-0.25)));
    c = max(c * c - a, f16vec2(float16_t(0.0)));
    float16_t s = c.x + c.y * float16_t(0.5);
    uint bits = packFloat2x16(c) ^ (uint(float16BitsToUint16(s)) << 8u) ^ uint(uint16_t(a.x));
    o = min(unpackUnorm4x8(bits), vec4(1.0));
}
