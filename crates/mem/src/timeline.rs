//! Timeline values and retire conditions, shared by the page pool (Part A), the write ring (Part C) and the remap
//! transaction (Part B).
//!
//! Every queue signals one timeline semaphore with strictly increasing values. "Retired" always means: the
//! semaphore's completed value has reached the value of the last use. These types hold values only; polling the
//! semaphores is the GPU layer's job, and nothing here ever waits.

/// Maximum number of queues whose timelines a retire condition can name.
pub const MAX_QUEUES: usize = 4;

/// Index of a queue timeline, below [`MAX_QUEUES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct QueueId(u8);

impl QueueId {
    /// The first queue (the one every device has).
    pub const MAIN: Self = Self(0);

    /// `Some` when `index < MAX_QUEUES`.
    pub const fn new(index: u8) -> Option<Self> {
        if (index as usize) < MAX_QUEUES { Some(Self(index)) } else { None }
    }

    /// The queue's index.
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// One point on one queue's timeline: the submission that signals `value` on `queue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    /// The queue.
    pub queue: QueueId,
    /// The value its timeline semaphore is signalled with when that submission completes.
    pub value: u64,
}

/// Completed values per queue, as last polled from the timeline semaphores. Values only ever grow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Completed([u64; MAX_QUEUES]);

impl Completed {
    /// Records a polled value; an older (smaller) value than already seen is ignored.
    pub fn observe(&mut self, queue: QueueId, value: u64) {
        let v = &mut self.0[queue.index()];
        *v = (*v).max(value);
    }

    /// The completed value of `queue`.
    pub fn get(&self, queue: QueueId) -> u64 {
        self.0[queue.index()]
    }
}

/// Condition for reusing a resource: every queue has completed at least its listed value (0 = no dependency).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RetireAt([u64; MAX_QUEUES]);

impl RetireAt {
    /// No dependency: retired immediately.
    pub const NOW: Self = Self([0; MAX_QUEUES]);

    /// Adds a use at `point` (keeps the larger value per queue).
    #[must_use]
    pub fn after(mut self, point: Point) -> Self {
        let v = &mut self.0[point.queue.index()];
        *v = (*v).max(point.value);
        self
    }

    /// The union of two conditions (per-queue maximum).
    #[must_use]
    pub fn merge(mut self, other: Self) -> Self {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a = (*a).max(b);
        }
        self
    }

    /// The value `queue` must reach.
    pub fn value(&self, queue: QueueId) -> u64 {
        self.0[queue.index()]
    }

    /// True when every queue has completed its listed value.
    pub fn is_retired(&self, done: &Completed) -> bool {
        self.0.iter().zip(done.0).all(|(need, have)| have >= *need)
    }
}
