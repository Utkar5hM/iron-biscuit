//! Serialized root signatures (spec 19 §2, G2): the `RTS0` part of a `DXBC` container, decoded into
//! `biscuit_gpu::heap::root` parameters.
//!
//! Layout **[A]\*** (Microsoft `DirectXShaderCompiler` `DxilRootSignature` serializer, NCSA, commit
//! `4488d1caffcd10dc9400378a2552317b00122632`; the PC `D3D12_ROOT_SIGNATURE_DESC` / `_DESC1` of `d3d12.h` v1.619.5),
//! all `u32`, offsets relative to the part start: `{version (1 = 1.0, 2 = 1.1), num_parameters, parameters_offset,
//! num_static_samplers, static_samplers_offset, flags}`; a parameter `{type, visibility, payload_offset}`; a table
//! `{num_ranges, ranges_offset}` with ranges `{type, count, base_register, space, [flags (1.1)], offset}`; root
//! constants `{register, space, num_32bit_values}`; a root descriptor `{register, space, [flags (1.1)]}`.
//!
//! Refused (spec 19 amendment): any range that is not exactly one descriptor (multi-entry, unbounded), static
//! samplers, root SRV and UAV parameters. A range offset of `0xFFFFFFFF` (append) follows the previous range.
//!
//! Our shader ABI: parameter `p` is constant bank `p` of the lift; a descriptor at table offset `k` is read from bank
//! `p` at byte `32 k`; a root CBV's address is the bank address; root constants are push dwords. Vertex buffer
//! slots `0..VERTEX_SLOTS` follow the guest parameters as banks `params + slot`.

use crate::container::{ShaderError, parts};
use biscuit_gpu::heap::root::{RangeKind, RootParam, RootRange};

/// Vertex buffer slots whose addresses a shader may read (banks after the guest parameters).
pub const VERTEX_SLOTS: u32 = 8;
/// Most guest root parameters (`MAX_ROOT_PARAMS` less the vertex slots).
pub const MAX_GUEST_PARAMS: u32 = 64 - VERTEX_SLOTS;
const RTS0: u32 = u32::from_le_bytes(*b"RTS0");
const APPEND: u32 = u32::MAX;

/// Why a root signature blob was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootError {
    /// Not a container holding exactly one `RTS0` part.
    Container(ShaderError),
    /// Truncated or inconsistent `RTS0`.
    Malformed,
    /// Static samplers, root SRV/UAV, or a range that is not one descriptor.
    Refused(&'static str),
}

/// The `u32` at byte `base + add` of the part; any offset overflow or out-of-range read is `Malformed`.
fn u32_at(p: &[u8], base: u32, add: u32) -> Result<u32, RootError> {
    let at = base.checked_add(add).ok_or(RootError::Malformed)? as usize;
    p.get(at..at.checked_add(4).ok_or(RootError::Malformed)?).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or(RootError::Malformed)
}

/// Root signature size limit in DWORDs **[A]** (PC "Root Signature Limits": a table costs 1, a root descriptor 2,
/// root constants 1 per 32-bit value).
pub const MAX_ROOT_DWORDS: u32 = 64;

/// Decodes a serialized root signature into guest parameters.
pub fn decode(blob: &[u8]) -> Result<Vec<RootParam>, RootError> {
    let all = parts(blob).map_err(RootError::Container)?;
    let [(fourcc, p)] = all[..] else { return Err(RootError::Container(ShaderError::MissingPart)) };
    if fourcc != RTS0 {
        return Err(RootError::Container(ShaderError::UnsupportedPart(fourcc)));
    }
    let version = u32_at(p, 0, 0)?;
    let v11 = match version {
        1 => false,
        2 => true,
        _ => return Err(RootError::Malformed),
    };
    let (n, params_at, samplers) = (u32_at(p, 4, 0)?, u32_at(p, 8, 0)?, u32_at(p, 12, 0)?);
    if samplers != 0 {
        return Err(RootError::Refused("static samplers"));
    }
    if n > MAX_GUEST_PARAMS {
        return Err(RootError::Refused("more root parameters than this slice maps"));
    }
    let mut out = Vec::with_capacity(n as usize);
    let mut cost = 0u32;
    for i in 0..n {
        let at = params_at.checked_add(i * 12).ok_or(RootError::Malformed)?;
        let (ty, payload) = (u32_at(p, at, 0)?, u32_at(p, at, 8)?);
        out.push(match ty {
            0 => {
                let (count, ranges_at) = (u32_at(p, payload, 0)?, u32_at(p, payload, 4)?);
                if count == 0 || count > 64 {
                    return Err(RootError::Malformed);
                }
                let stride = if v11 { 24 } else { 20 };
                let mut ranges = Vec::with_capacity(count as usize);
                let mut next = 0u32;
                for r in 0..count {
                    let at = ranges_at.checked_add(r * stride).ok_or(RootError::Malformed)?;
                    let kind = match u32_at(p, at, 0)? {
                        0 => RangeKind::Srv,
                        1 => RangeKind::Uav,
                        2 => RangeKind::Cbv,
                        3 => RangeKind::Sampler,
                        _ => return Err(RootError::Malformed),
                    };
                    let num = u32_at(p, at, 4)?;
                    if num != 1 {
                        return Err(RootError::Refused("descriptor ranges must hold exactly one descriptor"));
                    }
                    let offset = match u32_at(p, at, stride - 4)? {
                        APPEND => next,
                        o => o,
                    };
                    next = offset.checked_add(1).ok_or(RootError::Malformed)?;
                    ranges.push(RootRange { kind, count: num, offset });
                }
                let samplers = ranges.iter().filter(|r| r.kind == RangeKind::Sampler).count();
                if samplers != 0 && samplers != ranges.len() {
                    return Err(RootError::Refused("a table mixes samplers with other descriptors"));
                }
                cost += 1;
                RootParam::Table(ranges)
            }
            1 => {
                let dwords = u32_at(p, payload, 8)?;
                if dwords > MAX_ROOT_DWORDS {
                    return Err(RootError::Malformed);
                }
                cost += dwords;
                RootParam::Constants { dwords }
            }
            2 => {
                u32_at(p, payload, if v11 { 8 } else { 4 })?;
                cost += 2;
                RootParam::Cbv
            }
            3 | 4 => return Err(RootError::Refused("root SRV and UAV parameters")),
            _ => return Err(RootError::Malformed),
        });
        if cost > MAX_ROOT_DWORDS {
            return Err(RootError::Refused("root signature over 64 DWORDs"));
        }
    }
    Ok(out)
}

/// The guest parameters followed by one address parameter per vertex buffer slot.
pub fn with_vertex_slots(params: &[RootParam]) -> Vec<RootParam> {
    params.iter().cloned().chain((0..VERTEX_SLOTS).map(|_| RootParam::Cbv)).collect()
}
