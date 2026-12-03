//! The tool-side encoder of the generic entropy hook (spec 21 §5, framing `IBE0`): synthetic tables built at run time
//! from authored symbol weights with the RFC 8878 §4.1 spread, and an encoder that walks the plaintext backwards. It
//! is not an encoder for, and claims no compatibility with, any proprietary texture codec.

use biscuit_storage::ENTROPY_MAGIC;

/// Output bytes of one chunk (one shader invocation).
pub const CHUNK: usize = 16 << 10;

/// One synthetic decode table.
pub struct Table {
    /// Table slot.
    pub slot: u32,
    /// Table log.
    pub log: u32,
    /// `symbol | bits << 8 | base << 16`, `1 << log` of them.
    pub entries: Vec<u32>,
    /// `[symbol << log | next state]` -> the state emitting `symbol` whose range holds `next state`.
    inverse: Vec<u16>,
}

impl Table {
    /// The table of `weights` (every byte value keeps at least one state, so any plaintext encodes).
    pub fn new(slot: u32, log: u32, weights: impl Fn(u32) -> u64) -> Self {
        let size = 1usize << log;
        let total: u64 = (0..256).map(&weights).sum::<u64>().max(1);
        let spare = (size - 256) as u64;
        let mut count: Vec<usize> = (0..256).map(|s| 1 + (weights(s) * spare / total) as usize).collect();
        let used: usize = count.iter().sum();
        let top = (0..256).max_by_key(|&s| count[s]).unwrap_or(0);
        count[top] += size - used;
        // Spread: an odd step visits every state once.
        let (step, mut at) = ((size >> 1) + (size >> 3) + 3, 0);
        let mut symbol = vec![0u8; size];
        for (s, &c) in count.iter().enumerate() {
            for _ in 0..c {
                symbol[at] = s as u8;
                at = (at + step) & (size - 1);
            }
        }
        let mut next = count.clone();
        let mut inverse = vec![0u16; 256 * size];
        let entries = (0..size)
            .map(|state| {
                let s = usize::from(symbol[state]);
                let x = next[s] as u32;
                next[s] += 1;
                let bits = log - (31 - x.leading_zeros());
                let base = (x << bits) - size as u32;
                for n in base..base + (1 << bits) {
                    inverse[(s << log) | n as usize] = state as u16;
                }
                s as u32 | bits << 8 | base << 16
            })
            .collect();
        Self { slot, log, entries, inverse }
    }

    /// Chunk words, bit count and initial state of `plain`, for a decoder that must end in `state_end`.
    fn chunk(&self, plain: &[u8], state_end: u32) -> (Vec<u32>, u32, u32) {
        let mut state = state_end;
        let mut steps = Vec::with_capacity(plain.len());
        for &s in plain.iter().rev() {
            let from = u32::from(self.inverse[(usize::from(s) << self.log) | state as usize]);
            let e = self.entries[from as usize];
            steps.push((state - (e >> 16), (e >> 8) & 0xFF));
            state = from;
        }
        let (mut words, mut bits) = (Vec::new(), 0u32);
        for &(value, n) in steps.iter().rev() {
            for k in 0..n {
                if bits % 32 == 0 {
                    words.push(0u32);
                }
                if let Some(w) = words.last_mut() {
                    *w |= ((value >> k) & 1) << (bits % 32);
                }
                bits += 1;
            }
        }
        (words, bits, state)
    }

    /// The `IBE0` frame of `plain`.
    pub fn frame(&self, plain: &[u8]) -> Vec<u8> {
        let (mut records, mut data) = (Vec::new(), Vec::<u32>::new());
        for (i, c) in plain.chunks(CHUNK).enumerate() {
            let state_end = (i as u32 * 37 + 5) & ((1 << self.log) - 1);
            let (words, bits, state0) = self.chunk(c, state_end);
            records.extend([data.len() as u32, bits, c.len() as u32, state0, state_end]);
            data.extend(words);
        }
        let header = [ENTROPY_MAGIC, 0, self.slot, self.log, (records.len() / 5) as u32, plain.len() as u32];
        header.iter().chain(&records).chain(&data).flat_map(|w| w.to_le_bytes()).collect()
    }
}
