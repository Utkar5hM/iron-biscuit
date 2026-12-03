//! Completion order of one queue (spec 21 S6, S8): status entries and fence signals are released by the count of
//! requests ahead of them that reached a terminal state, never by success, so a slow first request holds back a status
//! enqueued after a fast second one, and a failure is reported in enqueue order.
//!
//! Requests get consecutive sequence numbers when submitted; a marker remembers how many requests were submitted
//! before it (its barrier). [`Order::finish`] records one terminal transition (a second one for the same request is
//! ignored), then folds the terminal prefix: each request leaving it merges its GPU retire condition into the running
//! one (what a fence signal waits on) and, if it failed, becomes the first failure of the current status window. A
//! marker fires once the prefix reaches its barrier. Pure bookkeeping: no lock, no wait, no Vulkan.

use crate::abi::{Hresult, S_OK};
use crate::com::ComRef;
use crate::queue::StatusCore;
use biscuit_mem::timeline::RetireAt;
use std::collections::VecDeque;
use std::sync::Arc;

/// A completion marker.
pub enum Marker {
    /// `EnqueueStatus(array, index)`.
    Status(Arc<StatusCore>, u32),
    /// `EnqueueSignal(fence, value)`.
    Signal(ComRef, u64),
}

/// A marker whose predecessors all finished.
pub enum Fired {
    /// Write `hr` (the window's first failure, else `S_OK`) to the entry.
    Status(Arc<StatusCore>, u32, Hresult),
    /// Signal the fence once `after` completed.
    Signal(ComRef, u64, RetireAt),
}

/// The order state of one queue.
#[derive(Default)]
pub struct Order {
    /// Sequence number of `results[0]`: every request before it is terminal and folded.
    base: u64,
    /// Terminal results (`hr`, GPU retire) of the requests from `base` on; `None` while live.
    results: VecDeque<Option<(Hresult, RetireAt)>>,
    /// Unfired markers with their barrier, in enqueue order.
    markers: VecDeque<(u64, Marker)>,
    /// First failure since the previous status entry, in enqueue order.
    window: Hresult,
    /// Merged retire condition of the folded requests.
    acc: RetireAt,
    /// Device loss ([`Order::lose`]): what a status entry with no failure in its window reports; `S_OK` until then.
    lost: Hresult,
}

impl Order {
    /// Points of all terminal predecessors once the queue has retired its admitted entries.
    pub fn retire(&self) -> RetireAt {
        self.acc
    }

    /// A submitted request; returns its sequence number.
    pub fn push_request(&mut self) -> u64 {
        self.results.push_back(None);
        self.base + self.results.len() as u64 - 1
    }

    /// The device is lost (spec 21 T1): a status entry released from now on reports `hr` unless its window already
    /// holds an earlier failure, also when no request is ahead of it.
    pub fn lose(&mut self, hr: Hresult) {
        self.lost = hr;
    }

    /// A submitted marker; it fires at once when nothing ahead of it is live.
    pub fn push_marker(&mut self, m: Marker, fired: &mut Vec<Fired>) {
        self.markers.push_back((self.base + self.results.len() as u64, m));
        self.advance(fired);
    }

    /// Request `seq` reached a terminal state with `hr` (`S_OK` or a failure) and, for GPU work, `retire`. Returns
    /// false (and changes nothing) for an unknown or already terminal request.
    pub fn finish(&mut self, seq: u64, hr: Hresult, retire: RetireAt, fired: &mut Vec<Fired>) -> bool {
        let Some(slot) = seq.checked_sub(self.base).and_then(|i| self.results.get_mut(i as usize)) else { return false };
        if slot.is_some() {
            return false;
        }
        *slot = Some((hr, retire));
        self.advance(fired);
        true
    }

    fn advance(&mut self, fired: &mut Vec<Fired>) {
        loop {
            while self.markers.front().is_some_and(|(b, _)| *b <= self.base) {
                let Some((_, m)) = self.markers.pop_front() else { break };
                fired.push(match m {
                    Marker::Status(a, i) => {
                        let hr = std::mem::replace(&mut self.window, S_OK);
                        Fired::Status(a, i, if hr == S_OK { self.lost } else { hr })
                    }
                    Marker::Signal(f, v) => Fired::Signal(f, v, self.acc),
                });
            }
            let Some(Some((hr, retire))) = self.results.front().copied() else { return };
            self.results.pop_front();
            self.base += 1;
            self.acc = self.acc.merge(retire);
            if hr < 0 && self.window == S_OK {
                self.window = hr;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::E_ABORT;

    fn status_hr(f: &[Fired]) -> Vec<Hresult> {
        f.iter().filter_map(|f| if let Fired::Status(_, _, hr) = f { Some(*hr) } else { None }).collect()
    }

    /// A delayed first request holds back the markers behind it although the second finished first; a failure is
    /// reported by the next status entry only, and a signal fires on terminal predecessors, not on success.
    #[test]
    fn markers_wait_for_terminal_predecessors_in_enqueue_order() {
        let (mut o, mut f) = (Order::default(), Vec::new());
        let s = Arc::new(StatusCore::new(4));
        let (a, b) = (o.push_request(), o.push_request());
        o.push_marker(Marker::Status(s.clone(), 0), &mut f);
        // SAFETY: null takes no reference.
        o.push_marker(Marker::Signal(unsafe { ComRef::new(std::ptr::null_mut()) }, 1), &mut f);
        let c = o.push_request();
        o.push_marker(Marker::Status(s, 1), &mut f);
        assert!(f.is_empty());
        assert!(o.finish(b, S_OK, RetireAt::NOW, &mut f) && f.is_empty(), "the second finished early: nothing fires");
        assert!(o.finish(c, S_OK, RetireAt::NOW, &mut f) && f.is_empty());
        assert!(o.finish(a, E_ABORT, RetireAt::NOW, &mut f));
        assert_eq!(status_hr(&f), [E_ABORT, S_OK], "the failure lands in the first window only");
        assert_eq!(f.len(), 3, "the signal fired after a failed predecessor");
        assert!(!o.finish(a, S_OK, RetireAt::NOW, &mut f), "one terminal transition per request");
    }
}
