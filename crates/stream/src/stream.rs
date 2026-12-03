//! Streaming request coordinator over the Slice 1 staging ring (spec 12 §6). Pure state machine: it never waits
//! (I9) and never touches Vulkan; the caller polls timelines and records the GPU work.
//!
//! A request carries one (mip, slice) region ([`crate::tile::Surface::region_span`]) through
//! `Decoded → Staged(span) → Detiled(point) → Copied(point) → Resident(slot) → Evicted`.
//! - **R1** a staged span is closed with the `RetireAt` of the submission whose detile reads it
//!   ([`Streamer::submit_detile`]) and reused only after [`Streamer::poll`] retires that value.
//! - **R2** a full ring keeps the request `Decoded` (retried next poll) and counts `ring_full`; nothing waits.
//! - **R3** the W output retires behind the copy, the image slot behind the copy and the last sampling point;
//!   [`Streamer::poll`] hands both back only once their `RetireAt` is retired on polled values, never by host time.

use biscuit_mem::ring::{Ring, RingError, Span};
use biscuit_mem::timeline::{Completed, RetireAt};

/// Smallest span alignment (spec 12 §6); the non-coherent atom size raises it.
pub const MIN_SPAN_ALIGN: u64 = 256;

/// Why a streaming operation was refused. State is unchanged except where noted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamError {
    /// Ring size not a power of two of at least `ring::MIN_RING`, or the atom size not a power of two.
    BadRing,
    /// Zero-length span.
    ZeroLength,
    /// Span larger than a quarter of the ring.
    TooLarge,
    /// R2: no retired space. The request stays `Decoded` and `ring_full` was counted. `Some` names the retire
    /// condition that frees space; `None` means only unsubmitted spans fill the ring (submit first).
    RingFull(Option<RetireAt>),
    /// Unknown request, or a transition the request's current state does not allow.
    BadState,
}

impl std::fmt::Display for StreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRing => write!(f, "bad staging ring parameters"),
            Self::ZeroLength => write!(f, "zero-length span"),
            Self::TooLarge => write!(f, "span larger than a quarter of the ring"),
            Self::RingFull(at) => write!(f, "staging ring full ({at:?})"),
            Self::BadState => write!(f, "invalid request transition"),
        }
    }
}

impl std::error::Error for StreamError {}

/// The staging ring: `mem::ring::Ring` with span alignment, the quarter-ring span limit and the `ring_full` count.
pub struct StagingRing {
    ring: Ring,
    align: u64,
    ring_full: u64,
}

impl StagingRing {
    /// A ring of `size` bytes (power of two, at least `ring::MIN_RING`); spans aligned to
    /// `max(256, non_coherent_atom_size)` so each one flushes on its own.
    pub fn new(size: u64, non_coherent_atom_size: u64) -> Result<Self, StreamError> {
        if !non_coherent_atom_size.is_power_of_two() {
            return Err(StreamError::BadRing);
        }
        let ring = Ring::new(size).ok_or(StreamError::BadRing)?;
        let align = MIN_SPAN_ALIGN.max(non_coherent_atom_size);
        if align > size / 4 {
            return Err(StreamError::BadRing);
        }
        Ok(Self { ring, align, ring_full: 0 })
    }

    /// Span alignment in bytes.
    pub fn align(&self) -> u64 {
        self.align
    }

    /// Ring size in bytes.
    pub fn capacity(&self) -> u64 {
        self.ring.size()
    }

    /// Largest span (a quarter of the ring).
    pub fn max_span(&self) -> u64 {
        self.ring.size() / 4
    }

    /// Bytes not yet retired.
    pub fn used(&self) -> u64 {
        self.ring.used()
    }

    /// Times a reservation found the ring full (R2).
    pub fn ring_full_count(&self) -> u64 {
        self.ring_full
    }

    /// Reserves `len` bytes rounded up to the alignment. Never waits: a full ring counts `ring_full` (R2).
    pub fn reserve(&mut self, len: u64) -> Result<Span, StreamError> {
        if len == 0 {
            return Err(StreamError::ZeroLength);
        }
        let len = len.checked_next_multiple_of(self.align).ok_or(StreamError::TooLarge)?;
        if len > self.max_span() {
            return Err(StreamError::TooLarge);
        }
        self.ring.reserve(len, self.align).map_err(|e| match e {
            RingError::Full(at) => {
                self.ring_full += 1;
                StreamError::RingFull(Some(at))
            }
            RingError::FullOpen => {
                self.ring_full += 1;
                StreamError::RingFull(None)
            }
            RingError::BadRequest => StreamError::TooLarge,
        })
    }

    /// R1: gives every span reserved since the last close to the submission that reads them.
    pub fn close(&mut self, at: RetireAt) {
        self.ring.close(at);
    }

    /// R1: frees closed spans whose condition `done` (polled timeline values) has retired; returns bytes freed.
    pub fn retire(&mut self, done: &Completed) -> u64 {
        self.ring.retire(done)
    }

    /// Bytes reserved since the last close (spans not yet given to a submission).
    pub fn open_bytes(&self) -> u64 {
        self.ring.open_bytes()
    }

    /// `--plant-staging-reuse` only (spec 12 §10; feature `fault-injection`): retires against a forged `Completed`,
    /// so spans still read by the GPU become reusable. Production code calls [`StagingRing::retire`].
    #[cfg(any(test, feature = "fault-injection"))]
    pub fn retire_forged(&mut self, forged: &Completed) -> u64 {
        self.ring.retire(forged)
    }
}

/// Where a request is in its life.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestState {
    /// Decoded bytes ready on the CPU; no staging span yet.
    Decoded,
    /// Copied into this staging span; not yet submitted.
    Staged(Span),
    /// The detile reading the span was submitted; the span retires at this point.
    Detiled(RetireAt),
    /// The buffer-to-image copy was submitted; the W output retires at this point.
    Copied(RetireAt),
    /// Sampleable from this image slot.
    Resident(u32),
    /// Dropped; its image slot retires behind its copy and last sampling point.
    Evicted,
}

/// Handle of one request in a [`Streamer`]: an index and the generation of its record, so a handle whose record was
/// freed (and possibly reused) is refused instead of aliasing another request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RequestId {
    index: u32,
    generation: u32,
}

struct Request {
    state: RequestState,
    len: u64,
    /// Copy point merged with every sampling point (R3 image-slot condition).
    slot_retire: RetireAt,
}

/// One record: the live request, or a free entry; `generation` is bumped each time the entry is freed.
struct Entry {
    generation: u32,
    req: Option<Request>,
}

/// What a poll released.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Polled {
    /// Staging bytes freed (R1).
    pub ring_bytes: u64,
    /// Requests whose W detile output may be reused (R3: copy retired).
    pub w_outputs: Vec<RequestId>,
    /// Image slots that may be reused (R3: copy and last sampling retired), one entry per evicted request.
    pub slots: Vec<u32>,
}

/// Request state machine over one [`StagingRing`].
///
/// Memory stays bounded over any number of frames: a request's record is freed (and its handle invalidated) once
/// its image slot has been handed back by [`Streamer::poll`], or when it is cancelled; freed records are reused.
/// Every per-frame operation is proportional to the requests it touches, never to the run's history.
pub struct Streamer {
    ring: StagingRing,
    entries: Vec<Entry>,
    free: Vec<u32>,
    /// Requests in state `Staged`, in staging order: what the next [`Streamer::submit_detile`] moves.
    staged: Vec<RequestId>,
    w_pending: Vec<(RetireAt, RequestId)>,
    slot_pending: Vec<(RetireAt, RequestId, u32)>,
}

impl Streamer {
    /// A coordinator owning `ring` (no other user may reserve from it: [`Streamer::submit_detile`] closes it).
    pub fn new(ring: StagingRing) -> Self {
        Self { ring, entries: Vec::new(), free: Vec::new(), staged: Vec::new(), w_pending: Vec::new(), slot_pending: Vec::new() }
    }

    /// The staging ring.
    pub fn ring(&self) -> &StagingRing {
        &self.ring
    }

    /// Times staging found the ring full (R2).
    pub fn ring_full_count(&self) -> u64 {
        self.ring.ring_full_count()
    }

    /// Requests with a live record (any state up to an evicted request whose slot was not handed back yet).
    pub fn live(&self) -> usize {
        self.entries.len() - self.free.len()
    }

    /// Current state of `id`; `None` once its record was freed.
    pub fn state(&self, id: RequestId) -> Option<RequestState> {
        self.get(id).map(|r| r.state)
    }

    fn get(&self, id: RequestId) -> Option<&Request> {
        self.entries.get(id.index as usize).filter(|e| e.generation == id.generation)?.req.as_ref()
    }

    fn req(&mut self, id: RequestId) -> Result<&mut Request, StreamError> {
        self.entries.get_mut(id.index as usize).filter(|e| e.generation == id.generation).and_then(|e| e.req.as_mut()).ok_or(StreamError::BadState)
    }

    /// Frees the record of `id` (its handle becomes stale).
    fn release(&mut self, id: RequestId) {
        if let Some(e) = self.entries.get_mut(id.index as usize).filter(|e| e.generation == id.generation && e.req.is_some()) {
            e.req = None;
            e.generation = e.generation.wrapping_add(1);
            self.free.push(id.index);
        }
    }

    /// A new `Decoded` request whose region is `len` bytes; refused up front if it can never be staged.
    pub fn decoded(&mut self, len: u64) -> Result<RequestId, StreamError> {
        if len == 0 {
            return Err(StreamError::ZeroLength);
        }
        if len.checked_next_multiple_of(self.ring.align()).is_none_or(|l| l > self.ring.max_span()) {
            return Err(StreamError::TooLarge);
        }
        let req = Request { state: RequestState::Decoded, len, slot_retire: RetireAt::NOW };
        let index = match self.free.pop() {
            Some(i) => i,
            None => {
                let i = u32::try_from(self.entries.len()).map_err(|_| StreamError::BadState)?;
                self.entries.push(Entry { generation: 0, req: None });
                i
            }
        };
        let e = self.entries.get_mut(index as usize).ok_or(StreamError::BadState)?;
        e.req = Some(req);
        Ok(RequestId { index, generation: e.generation })
    }

    /// `Decoded → Staged(span)`. On [`StreamError::RingFull`] the request stays `Decoded` (R2); retry after a poll.
    pub fn stage(&mut self, id: RequestId) -> Result<Span, StreamError> {
        let len = match self.get(id) {
            Some(Request { state: RequestState::Decoded, len, .. }) => *len,
            _ => return Err(StreamError::BadState),
        };
        let span = self.ring.reserve(len)?;
        self.req(id)?.state = RequestState::Staged(span);
        self.staged.push(id);
        Ok(span)
    }

    /// Drops a request that never reached the GPU (`Decoded` or `Staged`). A staged span stays reserved while other
    /// staged spans share the open region (the next [`Streamer::submit_detile`] closes them all); when the cancel
    /// leaves nothing staged, the open region holds only cancelled spans and is closed at once with `RetireAt::NOW`
    /// (no GPU work reads it), so the next poll frees it instead of trapping it until an unrelated submit.
    pub fn cancel(&mut self, id: RequestId) -> Result<(), StreamError> {
        match self.state(id) {
            Some(RequestState::Decoded) => {}
            Some(RequestState::Staged(_)) => self.staged.retain(|&s| s != id),
            _ => return Err(StreamError::BadState),
        }
        self.release(id);
        if self.staged.is_empty() && self.ring.open_bytes() > 0 {
            self.ring.close(RetireAt::NOW);
        }
        Ok(())
    }

    /// One `Decoded` request per chunk length (e.g. the sizes of `Surface::region_chunks` for a region larger than
    /// [`StagingRing::max_span`]); all or nothing.
    pub fn decoded_chunks(&mut self, lens: impl IntoIterator<Item = u64>) -> Result<Vec<RequestId>, StreamError> {
        let mut ids = Vec::new();
        for len in lens {
            match self.decoded(len) {
                Ok(id) => ids.push(id),
                Err(e) => {
                    for &id in &ids {
                        self.release(id);
                    }
                    return Err(e);
                }
            }
        }
        Ok(ids)
    }

    /// R1: the submission that detiles every currently staged span retires at `at`. Closes the ring's open region
    /// and moves every `Staged` request to `Detiled(at)`; returns how many moved (O(staged), not O(history)).
    pub fn submit_detile(&mut self, at: RetireAt) -> usize {
        self.ring.close(at);
        let staged = std::mem::take(&mut self.staged);
        for &id in &staged {
            if let Ok(r) = self.req(id) {
                r.state = RequestState::Detiled(at);
            }
        }
        staged.len()
    }

    /// `Detiled → Copied(at)`: the copy from the W output to the image was submitted; the W output retires at `at`.
    pub fn copied(&mut self, id: RequestId, at: RetireAt) -> Result<(), StreamError> {
        let r = self.req(id)?;
        if !matches!(r.state, RequestState::Detiled(_)) {
            return Err(StreamError::BadState);
        }
        r.state = RequestState::Copied(at);
        r.slot_retire = at;
        self.w_pending.push((at, id));
        Ok(())
    }

    /// `Copied → Resident(slot)`: the image in `slot` may be sampled (behind the copy on the GPU).
    pub fn resident(&mut self, id: RequestId, slot: u32) -> Result<(), StreamError> {
        let r = self.req(id)?;
        if !matches!(r.state, RequestState::Copied(_)) {
            return Err(StreamError::BadState);
        }
        r.state = RequestState::Resident(slot);
        Ok(())
    }

    /// A submission sampling a resident request retires at `at` (R3: the slot outlives it).
    pub fn sampled(&mut self, id: RequestId, at: RetireAt) -> Result<(), StreamError> {
        let r = self.req(id)?;
        if !matches!(r.state, RequestState::Resident(_)) {
            return Err(StreamError::BadState);
        }
        r.slot_retire = r.slot_retire.merge(at);
        Ok(())
    }

    /// `Resident → Evicted`: the slot is handed back by a later poll, once its copy and last sampling retired; the
    /// record is freed then.
    pub fn evict(&mut self, id: RequestId) -> Result<(), StreamError> {
        let r = self.req(id)?;
        let RequestState::Resident(slot) = r.state else { return Err(StreamError::BadState) };
        r.state = RequestState::Evicted;
        let at = r.slot_retire;
        self.slot_pending.push((at, id, slot));
        Ok(())
    }

    /// Applies polled timeline values: retires staging spans (R1), W outputs and image slots (R3).
    pub fn poll(&mut self, done: &Completed) -> Polled {
        let ring_bytes = self.ring.retire(done);
        let mut w_outputs = Vec::new();
        self.w_pending.retain(|&(at, id)| {
            let keep = !at.is_retired(done);
            if !keep {
                w_outputs.push(id);
            }
            keep
        });
        let mut slots = Vec::new();
        let mut freed = Vec::new();
        self.slot_pending.retain(|&(at, id, slot)| {
            let keep = !at.is_retired(done);
            if !keep {
                slots.push(slot);
                freed.push(id);
            }
            keep
        });
        for id in freed {
            self.release(id);
        }
        Polled { ring_bytes, w_outputs, slots }
    }

    /// `--plant-staging-reuse` (spec 12 §10; feature `fault-injection`): retires staging spans against a forged
    /// `Completed`, letting a later request overwrite a span its detile has not read yet. Must be detected as a
    /// readback mismatch.
    #[cfg(any(test, feature = "fault-injection"))]
    pub fn plant_staging_reuse(&mut self, forged: &Completed) -> u64 {
        self.ring.retire_forged(forged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use biscuit_mem::ring::MIN_RING;
    use biscuit_mem::timeline::{Point, QueueId};

    fn at(v: u64) -> RetireAt {
        RetireAt::NOW.after(Point { queue: QueueId::MAIN, value: v })
    }

    fn done(v: u64) -> Completed {
        let mut c = Completed::default();
        c.observe(QueueId::MAIN, v);
        c
    }

    #[test]
    fn ring_alignment_and_limits() -> Result<(), StreamError> {
        assert_eq!(StagingRing::new(MIN_RING, 64)?.align(), 256);
        assert_eq!(StagingRing::new(MIN_RING, 1024)?.align(), 1024);
        assert_eq!(StagingRing::new(MIN_RING, 48).err(), Some(StreamError::BadRing));
        assert_eq!(StagingRing::new(MIN_RING + 1, 64).err(), Some(StreamError::BadRing));
        let mut r = StagingRing::new(MIN_RING, 128)?;
        assert_eq!(r.reserve(0), Err(StreamError::ZeroLength));
        assert_eq!(r.reserve(MIN_RING / 4 + 1), Err(StreamError::TooLarge));
        let a = r.reserve(1)?;
        let b = r.reserve(MIN_RING / 4)?;
        assert_eq!((a.offset, a.len, b.offset), (0, 256, 256));
        let mut s = Streamer::new(StagingRing::new(MIN_RING, 64)?);
        assert_eq!(s.decoded(MIN_RING / 4 + 1), Err(StreamError::TooLarge));
        assert_eq!(s.decoded(0), Err(StreamError::ZeroLength));
        Ok(())
    }

    #[test]
    fn huge_lengths_are_too_large_not_overflow() -> Result<(), StreamError> {
        let mut r = StagingRing::new(MIN_RING, 64)?;
        assert_eq!(r.reserve(u64::MAX), Err(StreamError::TooLarge));
        let mut s = Streamer::new(StagingRing::new(MIN_RING, 64)?);
        assert_eq!(s.decoded(u64::MAX), Err(StreamError::TooLarge));
        Ok(())
    }

    #[test]
    fn r1_r2_spans_retire_only_on_polled_values() -> Result<(), StreamError> {
        let mut s = Streamer::new(StagingRing::new(MIN_RING, 64)?);
        let quarter = MIN_RING / 4;
        let ids: Vec<RequestId> = (0..5).map(|_| s.decoded(quarter)).collect::<Result<_, _>>()?;
        for &id in &ids[..4] {
            s.stage(id)?;
        }
        // R2 with nothing submitted: full of open spans, request stays Decoded, counted.
        assert_eq!(s.stage(ids[4]), Err(StreamError::RingFull(None)));
        assert_eq!(s.state(ids[4]), Some(RequestState::Decoded));
        assert_eq!(s.submit_detile(at(1)), 4);
        assert_eq!(s.state(ids[0]), Some(RequestState::Detiled(at(1))));
        // R2 with a closed region: names its retire condition; still Decoded; never waits.
        assert_eq!(s.stage(ids[4]), Err(StreamError::RingFull(Some(at(1)))));
        assert_eq!((s.ring_full_count(), s.state(ids[4])), (2, Some(RequestState::Decoded)));
        // R1: an older polled value frees nothing.
        assert_eq!(s.poll(&done(0)).ring_bytes, 0);
        assert!(s.stage(ids[4]).is_err());
        assert_eq!(s.poll(&done(1)).ring_bytes, MIN_RING);
        let span = s.stage(ids[4])?;
        assert_eq!(span.len, quarter);
        assert_eq!(s.ring_full_count(), 3);
        // Transitions out of order are refused.
        assert_eq!(s.stage(ids[4]), Err(StreamError::BadState));
        assert_eq!(s.resident(ids[4], 0), Err(StreamError::BadState));
        assert_eq!(s.copied(ids[4], at(2)), Err(StreamError::BadState));
        Ok(())
    }

    #[test]
    fn r3_w_outputs_and_slots_retire_behind_copy_and_last_sample() -> Result<(), StreamError> {
        let mut s = Streamer::new(StagingRing::new(MIN_RING, 64)?);
        let id = s.decoded(4096)?;
        s.stage(id)?;
        s.submit_detile(at(1));
        s.copied(id, at(2))?;
        s.resident(id, 7)?;
        s.sampled(id, at(4))?;
        s.sampled(id, at(3))?;
        assert_eq!(s.state(id), Some(RequestState::Resident(7)));
        let p = s.poll(&done(1));
        assert_eq!((p.ring_bytes, p.w_outputs.len()), (256 * 16, 0));
        assert_eq!(s.poll(&done(2)).w_outputs, [id]);
        s.evict(id)?;
        assert_eq!(s.state(id), Some(RequestState::Evicted));
        assert!(s.poll(&done(3)).slots.is_empty());
        assert_eq!(s.poll(&done(4)).slots, [7]);
        assert!(s.poll(&done(5)) == Polled::default());
        assert_eq!(s.evict(id), Err(StreamError::BadState));
        // A never-sampled slot still waits for its copy.
        let id = s.decoded(256)?;
        s.stage(id)?;
        s.submit_detile(at(6));
        s.copied(id, at(8))?;
        s.resident(id, 3)?;
        s.evict(id)?;
        assert!(s.poll(&done(7)).slots.is_empty());
        assert_eq!(s.poll(&done(8)).slots, [3]);
        Ok(())
    }

    #[test]
    fn records_are_freed_and_reused_over_many_frames() -> Result<(), StreamError> {
        let mut s = Streamer::new(StagingRing::new(MIN_RING, 64)?);
        let mut stale = None;
        for f in 1..=2_000u64 {
            let ids: Vec<RequestId> = (0..3).map(|_| s.decoded(256)).collect::<Result<_, _>>()?;
            for &id in &ids {
                s.stage(id)?;
            }
            assert_eq!(s.submit_detile(at(f)), 3, "only this frame's staged requests move");
            for (k, &id) in ids.iter().enumerate() {
                s.copied(id, at(f))?;
                s.resident(id, k as u32)?;
                s.evict(id)?;
            }
            let p = s.poll(&done(f));
            assert_eq!((p.w_outputs.len(), p.slots.len()), (3, 3));
            assert!(ids.iter().all(|&id| s.state(id).is_none()), "records freed once the slot is handed back");
            if f == 1 {
                stale = ids.first().copied();
            }
        }
        // Three records serve the whole run; a freed handle stays stale even though its index was reused.
        assert_eq!((s.live(), s.entries.len()), (0, 3));
        let stale = stale.ok_or(StreamError::BadState)?;
        assert_eq!(s.evict(stale), Err(StreamError::BadState));
        // Cancel: Decoded and Staged only; a cancelled staged request no longer moves on submit.
        let (a, b) = (s.decoded(256)?, s.decoded(256)?);
        s.stage(b)?;
        s.cancel(a)?;
        s.cancel(b)?;
        assert_eq!(s.submit_detile(at(3000)), 0);
        let c = s.decoded(256)?;
        s.stage(c)?;
        s.submit_detile(at(3001));
        assert_eq!(s.cancel(c), Err(StreamError::BadState));
        Ok(())
    }

    /// P1-11: cancelling the last staged request closes its span at once, so it is never trapped in the open region.
    #[test]
    fn cancelled_staged_span_is_not_trapped() -> Result<(), StreamError> {
        let mut s = Streamer::new(StagingRing::new(MIN_RING, 64)?);
        let quarter = MIN_RING / 4;
        let ids: Vec<RequestId> = (0..4).map(|_| s.decoded(quarter)).collect::<Result<_, _>>()?;
        for &id in &ids {
            s.stage(id)?;
        }
        // Another staged span shares the open region: nothing is closed yet (it still needs its detile point).
        s.cancel(ids[0])?;
        assert_eq!(s.ring().open_bytes(), MIN_RING);
        for &id in &ids[1..] {
            s.cancel(id)?;
        }
        assert_eq!((s.ring().open_bytes(), s.ring().used()), (0, MIN_RING));
        assert_eq!(s.poll(&Completed::default()).ring_bytes, MIN_RING, "freed by the next poll, no submit needed");
        let again = s.decoded(quarter)?;
        assert_eq!(s.stage(again)?.len, quarter);
        assert_eq!(s.submit_detile(at(1)), 1);
        Ok(())
    }

    /// P1-11: a 64 MiB 4K RGBA8 mip 0 exceeds a 128 MiB ring's 32 MiB span limit; its region chunks stage one by one.
    #[test]
    fn large_mip_stages_in_chunks() -> Result<(), StreamError> {
        use crate::tile::{ChipCfg, Dim, Format, Surface, SwizzleMode};
        let ring = 128 << 20;
        let mut s = Streamer::new(StagingRing::new(ring, 64)?);
        let surf = Surface { mode: SwizzleMode::Sw64KbS, format: Format::R8G8B8A8Unorm, width_px: 4096, height_px: 4096, slices: 1, mips: 13, pbx: 0, chip: ChipCfg::NAVI21_0X444, dim: Dim::D2, samples: 1 };
        let region = surf.region_span(0, 0).map_err(|_| StreamError::BadState)?;
        assert_eq!((region.size, s.decoded(region.size)), (64 << 20, Err(StreamError::TooLarge)));
        let chunks = surf.region_chunks(0, 0, s.ring().max_span()).map_err(|_| StreamError::BadState)?;
        let ids = s.decoded_chunks(chunks.iter().map(|c| c.size))?;
        assert_eq!(ids.len(), 2);
        for &id in &ids {
            s.stage(id)?;
        }
        assert_eq!((s.submit_detile(at(1)), s.ring().used()), (2, 64 << 20));
        assert_eq!(s.decoded_chunks([256, ring]), Err(StreamError::TooLarge));
        assert_eq!(s.live(), 2, "a refused chunk list leaves no request behind");
        Ok(())
    }

    #[test]
    fn forged_retire_reuses_an_in_flight_span() -> Result<(), StreamError> {
        let mut s = Streamer::new(StagingRing::new(MIN_RING, 64)?);
        let quarter = MIN_RING / 4;
        let ids: Vec<RequestId> = (0..5).map(|_| s.decoded(quarter)).collect::<Result<_, _>>()?;
        let first = s.stage(ids[0])?;
        for &id in &ids[1..4] {
            s.stage(id)?;
        }
        s.submit_detile(at(10));
        assert!(s.stage(ids[4]).is_err());
        // Real polled value 9: nothing frees. Forged 10: the in-flight span is handed out again.
        assert_eq!(s.poll(&done(9)).ring_bytes, 0);
        assert_eq!(s.plant_staging_reuse(&done(10)), MIN_RING);
        assert_eq!(s.stage(ids[4])?.offset, first.offset);
        assert_eq!(s.state(ids[0]), Some(RequestState::Detiled(at(10))));
        Ok(())
    }
}
