//! Generic table-driven GPU entropy decoder hook (spec 21 §5). A project-defined framing (`IBE0`) over the RFC 8878
//! §4.1 decode step **[A]**; it is not a decoder of any proprietary texture format, decodes none, and ships no table.
//!
//! - **Tables (H1).** [`EntropyHook::set_table`]: up to [`SLOTS`] slots, `log` at most [`MAX_LOG`], `1 << log` entries
//!   of `symbol | bits << 8 | base << 16`, written by the host at run time into one mapped device buffer (the staging
//!   memory type: ReBAR `DEVICE_LOCAL | HOST_VISIBLE` where present). Zero tables in git. Each loaded table has an id,
//!   [`table_id`] (FNV-1a 64 over `log` and the entries), so reports can name the exact synthetic table set used.
//! - **Frame (H2).** Little-endian words: header `{magic 'IBE0', version 0, slot, log, chunks, out_bytes}`, then per
//!   chunk `{offset, bits, out_len, state0, state_end}` (`offset` in words from the start of the data area), then the
//!   data words, read LSB first. Chunks are in ascending, non-overlapping offset order and their outputs are
//!   consecutive. [`Frame::parse`] validates all of it on the CPU before any dispatch.
//! - **Shader (H3).** `shaders/entropy.comp`: one invocation per chunk, `local_size_x = 64`, no subgroup operation or
//!   barrier; it writes one status word per chunk ([`STATUS_OK`] only when it consumed exactly `bits` and ended in
//!   `state_end`). Push layout: [`EntropyPush`].

use crate::caps::pick;
use crate::device::{Device, DeviceOwner, Error, Result};
use crate::memory::BoundBuffer;
use ash::vk;
use std::sync::Arc;

/// The committed SPIR-V of `shaders/entropy.comp`.
const SPV: &[u8] = include_bytes!("../shaders/entropy.comp.spv");
/// Table slots.
pub const SLOTS: usize = 8;
/// Largest table log.
pub const MAX_LOG: u32 = 12;
/// Entries per slot in the table buffer.
const SLOT_ENTRIES: u64 = 1 << MAX_LOG;
/// `IBE0`, little-endian.
pub const MAGIC: u32 = u32::from_le_bytes(*b"IBE0");
/// Largest output of one chunk.
pub const MAX_CHUNK_OUT: u32 = 64 * 1024;
/// Most chunks in one frame (one status word each).
pub const MAX_CHUNKS: u32 = 4096;
/// Workgroup size.
pub const GROUP: u32 = 64;
/// Bytes of one GPU chunk record (`in_word, bits, out_off, out_len, state0, state_end`).
pub const RECORD_BYTES: usize = 24;
/// Status word of a chunk that decoded cleanly.
pub const STATUS_OK: u32 = 1;
/// Push bytes of [`EntropyPush`].
const PUSH_BYTES: u32 = 56;

/// Why a frame was refused (storage maps these to `Corrupt(Frame)` and `NoTables`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    /// The frame violates H2.
    Corrupt(&'static str),
    /// The frame names a slot with no table, or a table of another `log`.
    NoTables,
}

/// One validated chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// First data word.
    pub offset: u32,
    /// Bits to consume.
    pub bits: u32,
    /// Output bytes.
    pub out_len: u32,
    /// Initial state.
    pub state0: u32,
    /// Required final state.
    pub state_end: u32,
}

/// A validated `IBE0` frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Table slot.
    pub slot: u32,
    /// Table log.
    pub log: u32,
    /// Chunks in offset order.
    pub chunks: Vec<Chunk>,
    /// Byte offset of the data area in the frame.
    pub data_offset: usize,
    /// Words in the data area.
    pub data_words: u32,
}

fn word(b: &[u8], i: usize) -> Option<u32> {
    let s = b.get(i * 4..i * 4 + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

impl Frame {
    /// Validates `bytes` as a frame whose output is exactly `out_bytes` (the request's `UncompressedSize`).
    pub fn parse(bytes: &[u8], out_bytes: u32) -> std::result::Result<Self, FrameError> {
        use FrameError::Corrupt;
        let h = |i| word(bytes, i).ok_or(Corrupt("truncated header"));
        if h(0)? != MAGIC || h(1)? != 0 {
            return Err(Corrupt("bad magic or version"));
        }
        let (slot, log, count, total) = (h(2)?, h(3)?, h(4)?, h(5)?);
        if slot as usize >= SLOTS || log == 0 || log > MAX_LOG || count > MAX_CHUNKS {
            return Err(Corrupt("slot, log or chunk count out of range"));
        }
        if total != out_bytes {
            return Err(Corrupt("frame size differs from UncompressedSize"));
        }
        let data_word0 = 6usize.checked_add((count as usize).checked_mul(5).ok_or(Corrupt("chunk count"))?).ok_or(Corrupt("chunk count"))?;
        let data_offset = data_word0.checked_mul(4).filter(|o| *o <= bytes.len()).ok_or(Corrupt("truncated chunk table"))?;
        if (bytes.len() - data_offset) % 4 != 0 {
            return Err(Corrupt("data area is not whole words"));
        }
        let data_words = u32::try_from((bytes.len() - data_offset) / 4).map_err(|_| Corrupt("data area too large"))?;
        let (mut chunks, mut next, mut sum) = (Vec::with_capacity(count as usize), 0u64, 0u64);
        for c in 0..count as usize {
            let f = |k| h(6 + c * 5 + k);
            let ch = Chunk { offset: f(0)?, bits: f(1)?, out_len: f(2)?, state0: f(3)?, state_end: f(4)? };
            let end = u64::from(ch.offset) + u64::from(ch.bits).div_ceil(32);
            if u64::from(ch.offset) < next || end > u64::from(data_words) {
                return Err(Corrupt("chunk words overlap or leave the data area"));
            }
            if ch.out_len > MAX_CHUNK_OUT || ch.state0 >> log != 0 || ch.state_end >> log != 0 {
                return Err(Corrupt("chunk output or state out of range"));
            }
            next = end;
            sum += u64::from(ch.out_len);
            chunks.push(ch);
        }
        if sum != u64::from(out_bytes) {
            return Err(Corrupt("chunk outputs do not sum to UncompressedSize"));
        }
        Ok(Self { slot, log, chunks, data_offset, data_words })
    }

    /// The GPU input: [`RECORD_BYTES`] per chunk (with its output offset), then the data words of `bytes`.
    pub fn gpu_input(&self, bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.chunks.len() * RECORD_BYTES + bytes.len() - self.data_offset);
        let mut off = 0u32;
        for c in &self.chunks {
            for w in [c.offset, c.bits, off, c.out_len, c.state0, c.state_end] {
                out.extend_from_slice(&w.to_le_bytes());
            }
            off += c.out_len;
        }
        out.extend_from_slice(&bytes[self.data_offset..]);
        out
    }

    /// Byte offset of the data words in [`Frame::gpu_input`].
    pub fn gpu_data_offset(&self) -> u64 {
        (self.chunks.len() * RECORD_BYTES) as u64
    }

    /// CPU reference of the shader's decode (for harnesses checking an encoder): the output, or the first chunk whose
    /// status would not be [`STATUS_OK`].
    pub fn decode_reference(&self, bytes: &[u8], table: &[u32]) -> std::result::Result<Vec<u8>, usize> {
        let mask = (1u32 << self.log) - 1;
        let data = &bytes[self.data_offset..];
        let mut out = Vec::new();
        for (i, c) in self.chunks.iter().enumerate() {
            let (mut state, mut used, mut overrun) = (c.state0 & mask, 0u32, false);
            for _ in 0..c.out_len {
                let e = table.get(state as usize).copied().unwrap_or(0);
                out.push(e as u8);
                let mut n = ((e >> 8) & 0xFF).min(16);
                if n > c.bits - used {
                    (overrun, n) = (true, c.bits - used);
                }
                let mut r = 0u64;
                for k in 0..n {
                    let bit = u64::from(c.offset) * 32 + u64::from(used + k);
                    let w = word(data, (bit / 32) as usize).unwrap_or(0);
                    r |= u64::from((w >> (bit % 32)) & 1) << k;
                }
                used += n;
                state = ((e >> 16) + r as u32) & mask;
            }
            if overrun || used != c.bits || state != c.state_end {
                return Err(i);
            }
        }
        Ok(out)
    }
}

/// FNV-1a 64 over `log` and `entries` (little-endian): the id of a table set in reports.
pub fn table_id(log: u32, entries: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in std::iter::once(log).chain(entries.iter().copied()) {
        for b in w.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// A loaded table: its log and id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableInfo {
    /// Table log.
    pub log: u32,
    /// [`table_id`].
    pub id: u64,
}

/// Device addresses and counts of one dispatch.
#[derive(Clone, Copy, Debug)]
pub struct EntropyPush {
    /// Chunk records (the start of [`Frame::gpu_input`] in the staging span).
    pub chunks: u64,
    /// Data words.
    pub words: u64,
    /// Output byte 0.
    pub dst: u64,
    /// One status word per chunk (4-aligned).
    pub status: u64,
    /// Chunks.
    pub count: u32,
    /// Table slot.
    pub slot: u32,
    /// Table log.
    pub log: u32,
    /// Words in the data area.
    pub data_words: u32,
}

/// The entropy pipeline and its table buffer. Destroy with [`EntropyHook::destroy`] after the GPU finished every
/// dispatch recorded with it.
pub struct EntropyHook {
    _owner: Arc<DeviceOwner>,
    device: ash::Device,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    tables: BoundBuffer,
    loaded: [Option<TableInfo>; SLOTS],
}

impl EntropyHook {
    /// Builds the pipeline and an empty table buffer. Needs `shaderInt64`.
    pub fn new(dev: &Device) -> Result<Self> {
        if !dev.image_caps.shader_int64 {
            return Err(Error::Invalid("entropy hook needs shaderInt64"));
        }
        if SPV.len() % 4 != 0 {
            return Err(Error::Invalid("entropy SPIR-V is not a whole number of words"));
        }
        let code: Vec<u32> = SPV.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        type F = vk::MemoryPropertyFlags;
        let ty = pick(&dev.memory, u32::MAX, &[(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()), (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty())])
            .ok_or(Error::Invalid("no host-visible coherent memory for entropy tables"))?;
        let tables = BoundBuffer::new(dev, SLOTS as u64 * SLOT_ENTRIES * 4, ty)?;
        let d = &dev.device;
        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: PUSH_BYTES }];
        // SAFETY: valid create info; destroyed in `destroy`.
        let layout = match unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None) } {
            Ok(l) => l,
            Err(e) => {
                // SAFETY: unused buffer.
                unsafe { tables.destroy(dev) };
                return Err(e.into());
            }
        };
        let this = Self { _owner: dev.owner.clone(), device: d.clone(), layout, pipeline: vk::Pipeline::null(), tables, loaded: [None; SLOTS] };
        // SAFETY: validated SPIR-V (`cargo xtask check`); destroyed right after pipeline creation.
        let module = match unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) } {
            Ok(m) => m,
            Err(e) => {
                // SAFETY: nothing recorded.
                unsafe { this.destroy(dev) };
                return Err(e.into());
            }
        };
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(this.layout);
        // SAFETY: the create info outlives the call; the module is not needed afterwards.
        let created = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        // SAFETY: pipelines do not keep their module.
        unsafe { d.destroy_shader_module(module, None) };
        match created.map_err(|(_, e)| Error::from(e)).and_then(|p| p.first().copied().ok_or(Error::Invalid("no pipeline returned"))) {
            Ok(pipeline) => Ok(Self { pipeline, ..this }),
            Err(e) => {
                // SAFETY: nothing recorded.
                unsafe { this.destroy(dev) };
                Err(e)
            }
        }
    }

    /// The table loaded in `slot`.
    pub fn table(&self, slot: u32) -> Option<TableInfo> {
        self.loaded.get(slot as usize).copied().flatten()
    }

    /// Loads `entries` (`1 << log` of them) into `slot`; returns its [`table_id`].
    ///
    /// # Safety
    /// No pending GPU work reads `slot` (the caller tracks in-flight decodes per slot).
    pub unsafe fn set_table(&mut self, slot: u32, log: u32, entries: &[u32]) -> Result<u64> {
        if slot as usize >= SLOTS || log == 0 || log > MAX_LOG || entries.len() != 1 << log {
            return Err(Error::Invalid("entropy table slot, log or length out of range"));
        }
        let bytes: Vec<u8> = entries.iter().flat_map(|e| e.to_le_bytes()).collect();
        // SAFETY: caller contract (no GPU reader); the slot's range lies inside the buffer (checked above).
        unsafe { self.tables.write(u64::from(slot) * SLOT_ENTRIES * 4, &bytes)? };
        let id = table_id(log, entries);
        self.loaded[slot as usize] = Some(TableInfo { log, id });
        Ok(id)
    }

    /// Records one decode dispatch of `p.count` chunks.
    ///
    /// # Safety
    /// `cb` is a recording command buffer of this device on a compute-capable queue, outside a render pass. When it
    /// runs, the addresses of `p` lie in live BDA buffers and every other access to them is ordered by barriers.
    pub unsafe fn record(&self, cb: vk::CommandBuffer, p: &EntropyPush) -> Result<()> {
        let info = self.table(p.slot).filter(|t| t.log == p.log).ok_or(Error::Invalid("entropy table not loaded"))?;
        let words: [u64; 5] = [self.tables.address, p.chunks, p.words, p.dst, p.status];
        let mut bytes = Vec::with_capacity(PUSH_BYTES as usize);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        for w in [p.count, info.log, p.slot * SLOT_ENTRIES as u32, p.data_words] {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let d = &self.device;
        // SAFETY: caller contract; the push covers exactly the layout's range.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            d.cmd_dispatch(cb, p.count.div_ceil(GROUP), 1, 1);
        }
        Ok(())
    }

    /// Destroys the pipeline and the table buffer.
    ///
    /// # Safety
    /// No pending GPU work uses them.
    pub unsafe fn destroy(self, dev: &Device) {
        // SAFETY: caller contract.
        unsafe {
            dev.device.destroy_pipeline(self.pipeline, None);
            dev.device.destroy_pipeline_layout(self.layout, None);
            self.tables.destroy(dev);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One chunk of 3 outputs over the data word `0b01`, `bits` long, ending in `state_end`.
    fn frame(state_end: u32, bits: u32) -> Vec<u8> {
        [MAGIC, 0, 3, 1, 1, 3, 0, bits, 3, 0, state_end, 0b01].iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn frame_validation_and_reference_decode() -> std::result::Result<(), FrameError> {
        // log 1: state 0 emits 'a' and reads one bit, state 1 emits 'b' and reads none.
        let table = [u32::from(b'a') | 1 << 8, u32::from(b'b')];
        // 0 -> 'a', read 1 -> 1 -> 'b' -> 0 -> 'a', read 0 -> 0: exactly 2 bits, final state 0.
        let f = Frame::parse(&frame(0, 2), 3)?;
        assert_eq!((f.slot, f.chunks.len()), (3, 1));
        assert_eq!(f.decode_reference(&frame(0, 2), &table), Ok(b"aba".to_vec()));
        assert_eq!(Frame::parse(&frame(1, 2), 3)?.decode_reference(&frame(1, 2), &table), Err(0), "wrong final state");
        assert_eq!(f.gpu_input(&frame(0, 2)).len(), RECORD_BYTES + 4);
        assert!(Frame::parse(&frame(0, 2), 4).is_err(), "size differs from UncompressedSize");
        assert!(Frame::parse(&frame(2, 2), 3).is_err(), "state beyond the table");
        assert!(Frame::parse(&frame(0, 33), 3).is_err(), "chunk leaves the data area");
        assert_ne!(table_id(1, &table), table_id(2, &table));
        Ok(())
    }
}
