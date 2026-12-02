// Cube sampling with a direction computed from FragCoord (identical inputs on every device).
#version 460
layout(set = 0, binding = 0) uniform samplerCube cube;
layout(location = 0) out vec4 o;
void main() {
    vec2 p = gl_FragCoord.xy * (1.0 / 32.0) - 1.0;
    vec3 dir = vec3(p.x, 0.75 - abs(p.y), p.y * 1.5);
    o = min(texture(cube, dir), vec4(1.0));
}
