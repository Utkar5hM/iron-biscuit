//! Part C: the write ring's allocator and timeline retire.
//!
//! The ring is one CPU-written, GPU-read buffer (device-local + host-visible where the device has it). This type
//! only does the arithmetic; the GPU layer owns the memory.
//!
//! Life of a span:
//! 1. [`Ring::reserve`] hands out a span in the **open region** (reserved since the last close). It never waits:
//!    if the space is still in use it returns [`RingError::Full`] with the condition that would free it.
//! 2. The CPU writes the span and records GPU commands that read it.
//! 3. [`Ring::close`] at submit time gives the whole open region to that submission's [`RetireAt`].
//! 4. [`Ring::retire`], called with polled completed values, frees closed regions **in order**, oldest first.
//!
//! Positions are monotonic virtual byte offsets (`head` ≥ `open` ≥ `tail`); a span's buffer offset is the
//! position modulo the ring size. Invariants:
//! - `head - tail <= size`: live bytes never exceed the ring;
//! - no span handed out overlaps a byte between `tail` and the span's start that is not yet retired;
//! - a span never crosses the end of the buffer (padding to the end is skipped and retired with its region);
//! - `closed` ends increase strictly; regions retire in close order (a later region on a faster queue waits for
//!   the earlier one: head-of-line, by design, so the tail is one number).
//!
//! The CPU must never read the ring: on ReBAR, CPU reads measured 0.08 GB/s (spec 05).

use crate::timeline::{Completed, RetireAt};
use std::collections::VecDeque;

/// Smallest ring: one 64 KiB page.
pub const MIN_RING: u64 = 1 << 16;

/// A reserved byte range of the ring buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Offset into the ring buffer (add the buffer's device address for the GPU, its mapping for the CPU).
    pub offset: u64,
    /// Length in bytes.
    pub len: u64,
}

/// Why a reservation was refused. The ring is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingError {
    /// Zero length, larger than the ring, or alignment not a power of two no larger than the ring.
    BadRequest,
    /// Not enough retired space; it frees once `retire` sees this condition met (the oldest closed region).
    Full(RetireAt),
    /// Not enough space and nothing closed: the open region itself fills the ring. Close and submit first.
    FullOpen,
}

impl std::fmt::Display for RingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest => write!(f, "bad ring request"),
            Self::Full(at) => write!(f, "ring full until {at:?}"),
            Self::FullOpen => write!(f, "ring full of unsubmitted data"),
        }
    }
}

impl std::error::Error for RingError {}

/// Allocator state of a write ring.
pub struct Ring {
    size: u64,
    /// Next free position.
    head: u64,
    /// Start of the open (not yet closed) region.
    open: u64,
    /// Oldest unretired position.
    tail: u64,
    /// Closed regions: (end position, retire condition), oldest first.
    closed: VecDeque<(u64, RetireAt)>,
}

impl Ring {
    /// A ring over `size` bytes; `size` must be a power of two of at least [`MIN_RING`].
    pub fn new(size: u64) -> Option<Self> {
        (size >= MIN_RING && size.is_power_of_two()).then(|| Self { size, head: 0, open: 0, tail: 0, closed: VecDeque::new() })
    }

    /// Reserves `len` bytes at an offset aligned to `align` (a power of two). Never waits.
    pub fn reserve(&mut self, len: u64, align: u64) -> Result<Span, RingError> {
        if len == 0 || len > self.size || !align.is_power_of_two() || align > self.size {
            return Err(RingError::BadRequest);
        }
        if self.head == self.tail {
            // Empty: restart at the beginning of the next lap so any request up to the full size fits.
            let lap = self.head.next_multiple_of(self.size);
            self.head = lap;
            self.open = lap;
            self.tail = lap;
        }
        let mask = self.size - 1;
        let phys = self.head & mask;
        let aligned = phys.next_multiple_of(align);
        let start = if aligned + len <= self.size {
            self.head + (aligned - phys)
        } else {
            self.head + (self.size - phys) // skip to the next lap; offset 0 is aligned to anything ≤ size
        };
        if start + len - self.tail > self.size {
            return Err(match self.closed.front() {
                Some(&(_, at)) => RingError::Full(at),
                None => RingError::FullOpen,
            });
        }
        self.head = start + len;
        Ok(Span { offset: start & mask, len })
    }

    /// Hands every span reserved since the last close to the submission described by `at`.
    /// Call once per submission that reads ring data, after recording and before (or with) the submit.
    pub fn close(&mut self, at: RetireAt) {
        if self.head > self.open {
            self.closed.push_back((self.head, at));
            self.open = self.head;
        }
    }

    /// Frees closed regions whose condition has retired, oldest first; returns the bytes freed.
    pub fn retire(&mut self, done: &Completed) -> u64 {
        let before = self.tail;
        while let Some(&(end, at)) = self.closed.front() {
            if !at.is_retired(done) {
                break;
            }
            self.tail = end;
            self.closed.pop_front();
        }
        self.tail - before
    }

    /// Ring size in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Bytes not yet retired (open + closed, including skipped padding).
    pub fn used(&self) -> u64 {
        self.head - self.tail
    }

    /// Bytes reserved since the last close.
    pub fn open_bytes(&self) -> u64 {
        self.head - self.open
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::{Point, QueueId};

    fn at(v: u64) -> RetireAt {
        RetireAt::NOW.after(Point { queue: QueueId::MAIN, value: v })
    }

    fn done(v: u64) -> Completed {
        let mut c = Completed::default();
        c.observe(QueueId::MAIN, v);
        c
    }

    #[test]
    fn wraps_without_crossing_the_end_and_respects_retire() -> Result<(), RingError> {
        let mut r = Ring::new(MIN_RING).ok_or(RingError::BadRequest)?;
        let a = r.reserve(40_000, 256)?;
        r.close(at(1));
        let b = r.reserve(20_000, 256)?;
        r.close(at(2));
        assert_eq!((a.offset, b.offset), (0, 40_192));
        // 30,000 bytes do not fit after b (ends at 60,192): needs a wrap to 0, which overlaps a until 1 retires.
        assert_eq!(r.reserve(30_000, 256), Err(RingError::Full(at(1))));
        r.retire(&done(1));
        let c = r.reserve(30_000, 256)?;
        assert_eq!(c.offset, 0);
        // Nothing left: b and c are live, and c's region is still open.
        assert_eq!(r.reserve(40_000, 256), Err(RingError::Full(at(2))));
        r.close(at(3));
        r.retire(&done(3));
        assert_eq!(r.used(), 0);
        assert_eq!(r.reserve(MIN_RING, 1)?.len, MIN_RING);
        Ok(())
    }

    #[test]
    fn open_region_alone_reports_full_open() -> Result<(), RingError> {
        let mut r = Ring::new(MIN_RING).ok_or(RingError::BadRequest)?;
        r.reserve(MIN_RING - 16, 16)?;
        assert_eq!(r.reserve(64, 16), Err(RingError::FullOpen));
        assert_eq!(r.reserve(0, 16), Err(RingError::BadRequest));
        assert_eq!(r.reserve(16, 3), Err(RingError::BadRequest));
        Ok(())
    }
}
