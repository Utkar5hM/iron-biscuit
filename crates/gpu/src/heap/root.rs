//! Root layouts (spec 19 G2): one guest root signature mapped once to set-0 bindings and push data, for both image
//! backends. Names no guest API: the frontend translates its root signature into [`RootParam`]s.
//!
//! Push data, in order: root constants (each parameter's dwords, 4-aligned), then one 8-byte device address per
//! parameter index (`cbv_base + param * 8`, read by lifted constant banks on the device-address path), then on the
//! descriptor-heap backend one 4-byte host slot index per descriptor (`HEAP_WITH_PUSH_INDEX`). On the push backend a
//! descriptor is a set-0 push-descriptor binding instead. Every range holds exactly one descriptor (spec 19
//! amendment: a renamed host slot is an independent identity, so `base + k` addressing is refused); unbounded and
//! multi-entry ranges are refused here.

use crate::device::{Error, Result};

/// What one descriptor of a table holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RangeKind {
    /// Shader resource (sampled image or read-only buffer).
    Srv,
    /// Unordered access (storage image or buffer).
    Uav,
    /// Constant buffer.
    Cbv,
    /// Sampler.
    Sampler,
}

/// One descriptor range of a table: its kind, descriptor count and offset in descriptors from the table start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RootRange {
    /// Kind.
    pub kind: RangeKind,
    /// Descriptors in the range (must be 1).
    pub count: u32,
    /// Offset from the table start, in descriptors.
    pub offset: u32,
}

/// One root parameter.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RootParam {
    /// A descriptor table.
    Table(Vec<RootRange>),
    /// A root constant buffer: a device address, no size.
    Cbv,
    /// Root constants.
    Constants {
        /// 32-bit values.
        dwords: u32,
    },
}

/// Which image backend the layout targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootBackend {
    /// `VK_EXT_descriptor_heap`: descriptors are pushed host slot indices.
    Heap,
    /// Push descriptors: descriptors are set-0 bindings pushed per draw.
    Push,
}

/// Where one root parameter (or one range of a table) lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootSlot {
    /// One descriptor: its set-0 binding (both backends renumber lifted bindings to it) and, on the heap backend, the
    /// push offset of its 4-byte host slot index.
    Descriptor {
        /// Kind.
        kind: RangeKind,
        /// Set-0 binding.
        binding: u32,
        /// Push offset of the index (heap backend only).
        push_offset: Option<u32>,
    },
    /// A root CBV: push offset of its 8-byte device address.
    Address {
        /// Push offset.
        push_offset: u32,
    },
    /// Root constants: push offset and size.
    Constants {
        /// Push offset.
        push_offset: u32,
        /// 32-bit values.
        dwords: u32,
    },
}

/// One (parameter, descriptor offset) entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RootEntry {
    /// Root parameter index.
    pub param: u32,
    /// Offset in descriptors from the table start (0 for a root CBV or constants).
    pub offset: u32,
    /// Where it lands.
    pub slot: RootSlot,
}

/// A guest root signature mapped to bindings and push data, built once at root-signature creation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RootLayout {
    entries: Vec<RootEntry>,
    params: u32,
    cbv_base: u32,
    push_bytes: u32,
    backend: RootBackend,
}

/// Most root parameters (D3D12 caps a root signature at 64 dwords; one table costs one).
pub const MAX_ROOT_PARAMS: u32 = 64;

impl RootLayout {
    /// Maps `params` for `backend` within `max_push` push bytes (`maxPushDataSize` or `maxPushConstantsSize`).
    /// `Invalid` for a range that is not count-one, a repeated table offset, an empty table, or push data above
    /// `max_push`.
    pub fn new(params: &[RootParam], backend: RootBackend, max_push: u32) -> Result<Self> {
        let n = u32::try_from(params.len()).ok().filter(|&n| n <= MAX_ROOT_PARAMS).ok_or(Error::Invalid("more than 64 root parameters"))?;
        let mut push = 0u32;
        let mut entries = Vec::new();
        for (p, param) in (0u32..).zip(params) {
            if let RootParam::Constants { dwords } = *param {
                if dwords == 0 {
                    return Err(Error::Invalid("root constants of zero dwords"));
                }
                entries.push(RootEntry { param: p, offset: 0, slot: RootSlot::Constants { push_offset: push, dwords } });
                push = push.checked_add(dwords * 4).ok_or(Error::Invalid("push data overflow"))?;
            }
        }
        let cbv_base = push.next_multiple_of(8);
        push = cbv_base + n * 8;
        let mut binding = 0u32;
        for (p, param) in (0u32..).zip(params) {
            match param {
                RootParam::Cbv => entries.push(RootEntry { param: p, offset: 0, slot: RootSlot::Address { push_offset: cbv_base + p * 8 } }),
                RootParam::Table(ranges) => {
                    if ranges.is_empty() {
                        return Err(Error::Invalid("empty descriptor table"));
                    }
                    for r in ranges {
                        if r.count != 1 {
                            return Err(Error::Invalid("descriptor ranges must hold exactly one descriptor (unbounded and multi-entry ranges are refused)"));
                        }
                        if entries.iter().any(|e| e.param == p && e.offset == r.offset && matches!(e.slot, RootSlot::Descriptor { .. })) {
                            return Err(Error::Invalid("two ranges at one table offset"));
                        }
                        let push_offset = match backend {
                            RootBackend::Heap => {
                                let at = push;
                                push += 4;
                                Some(at)
                            }
                            RootBackend::Push => None,
                        };
                        entries.push(RootEntry { param: p, offset: r.offset, slot: RootSlot::Descriptor { kind: r.kind, binding, push_offset } });
                        binding += 1;
                    }
                }
                RootParam::Constants { .. } => {}
            }
        }
        if push > max_push {
            return Err(Error::Invalid("root signature needs more push data than the device offers"));
        }
        Ok(Self { entries, params: n, cbv_base, push_bytes: push, backend })
    }

    /// Every entry: constants first, then CBVs and descriptors in parameter order.
    pub fn entries(&self) -> &[RootEntry] {
        &self.entries
    }

    /// The entry of descriptor `offset` of table `param`, or of root parameter `param` (`offset` 0).
    pub fn entry(&self, param: u32, offset: u32) -> Option<&RootEntry> {
        self.entries.iter().find(|e| e.param == param && e.offset == offset)
    }

    /// Number of root parameters.
    pub fn params(&self) -> u32 {
        self.params
    }

    /// Push offset of parameter 0's 8-byte address slot (the lifter's constant-bank base on the device-address path).
    pub fn cbv_base(&self) -> u32 {
        self.cbv_base
    }

    /// Push bytes used.
    pub fn push_bytes(&self) -> u32 {
        self.push_bytes
    }

    /// The backend.
    pub fn backend(&self) -> RootBackend {
        self.backend
    }

    /// Set-0 descriptors (the push backend's per-draw push count).
    pub fn descriptors(&self) -> u32 {
        self.entries.iter().filter(|e| matches!(e.slot, RootSlot::Descriptor { .. })).count() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_and_refusals() -> Result<()> {
        let one = |kind, offset| RootRange { kind, count: 1, offset };
        let params = [RootParam::Constants { dwords: 3 }, RootParam::Cbv, RootParam::Table(vec![one(RangeKind::Srv, 0), one(RangeKind::Sampler, 1)])];
        let heap = RootLayout::new(&params, RootBackend::Heap, 256)?;
        assert_eq!(heap.entry(0, 0).map(|e| e.slot), Some(RootSlot::Constants { push_offset: 0, dwords: 3 }));
        assert_eq!((heap.cbv_base(), heap.entry(1, 0).map(|e| e.slot)), (16, Some(RootSlot::Address { push_offset: 24 })));
        assert_eq!(heap.entry(2, 1).map(|e| e.slot), Some(RootSlot::Descriptor { kind: RangeKind::Sampler, binding: 1, push_offset: Some(44) }));
        assert_eq!((heap.push_bytes(), heap.descriptors()), (48, 2));
        let push = RootLayout::new(&params, RootBackend::Push, 128)?;
        assert_eq!((push.push_bytes(), push.entry(2, 0).map(|e| e.slot)), (40, Some(RootSlot::Descriptor { kind: RangeKind::Srv, binding: 0, push_offset: None })));
        let bad = |ranges: Vec<RootRange>| RootLayout::new(&[RootParam::Table(ranges)], RootBackend::Heap, 256).is_err();
        assert!(bad(vec![RootRange { kind: RangeKind::Srv, count: 4, offset: 0 }]), "multi-entry");
        assert!(bad(vec![RootRange { kind: RangeKind::Srv, count: u32::MAX, offset: 0 }]), "unbounded");
        assert!(bad(vec![one(RangeKind::Srv, 0), one(RangeKind::Uav, 0)]), "one offset twice");
        assert!(bad(Vec::new()), "empty table");
        assert!(RootLayout::new(&params, RootBackend::Heap, 32).is_err(), "push data above the device limit");
        Ok(())
    }
}
