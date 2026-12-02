//! Shader ABI constants shared with `shaders/instgen.comp`, `quad.vert` and `quad.frag`, plus their sources.
//!
//! The sources are embedded (the compiled `.spv` files are git-ignored); Stage 4C compiles them with
//! `glslc --target-env=vulkan1.3 -O` and the reference path B uses the very same `instgen.comp`.

/// `instgen.comp` source.
pub const INSTGEN_COMP: &str = include_str!("../shaders/instgen.comp");
/// `quad.vert` source.
pub const QUAD_VERT: &str = include_str!("../shaders/quad.vert");
/// `quad.frag` source.
pub const QUAD_FRAG: &str = include_str!("../shaders/quad.frag");

/// Quads (instance records) per frame.
pub const QUADS: u32 = 256;
/// Instgen push block: four BDAs (frame, instances, indices, indirect command).
pub const INSTGEN_PUSH_BYTES: usize = 32;
/// Textures bound per draw.
pub const TEXTURES_PER_DRAW: usize = 8;
/// Render target size.
pub const RT_W: u32 = 1024;
/// Render target size.
pub const RT_H: u32 = 576;
