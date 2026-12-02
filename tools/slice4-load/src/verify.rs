//! Byte-exact buffer / framebuffer comparator with a rich first-mismatch diagnostic.

use std::fmt;

/// First differing element of two equally sized buffers.
#[derive(Debug, PartialEq, Eq)]
pub struct Mismatch {
    /// Element column of the first mismatch.
    pub x: usize,
    /// Row of the first mismatch.
    pub y: usize,
    /// Expected element bytes.
    pub expected: Vec<u8>,
    /// Actual element bytes.
    pub actual: Vec<u8>,
    /// Total number of differing elements.
    pub count: u64,
}

/// Why two buffers are not equal.
#[derive(Debug, PartialEq, Eq)]
pub enum Diff {
    /// Different byte lengths.
    Length { expected: usize, actual: usize },
    /// `row_bytes` / `element_bytes` are zero or inconsistent.
    Layout,
    /// Same length, different content.
    Texel(Mismatch),
}

impl fmt::Display for Diff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Diff::Length { expected, actual } => write!(f, "length mismatch: expected {expected} B, actual {actual} B"),
            Diff::Layout => write!(f, "invalid comparison layout"),
            Diff::Texel(m) => write!(
                f,
                "first mismatch at (x={}, y={}): expected {:02x?}, actual {:02x?}; {} mismatching element(s)",
                m.x, m.y, m.expected, m.actual, m.count
            ),
        }
    }
}

/// Compares `expected` with `actual`, both `row_bytes` wide with `element_bytes` per element (pixel / block).
pub fn compare(expected: &[u8], actual: &[u8], row_bytes: usize, element_bytes: usize) -> Result<(), Diff> {
    if row_bytes == 0 || element_bytes == 0 || row_bytes % element_bytes != 0 {
        return Err(Diff::Layout);
    }
    if expected.len() != actual.len() {
        return Err(Diff::Length { expected: expected.len(), actual: actual.len() });
    }
    if expected == actual {
        return Ok(());
    }
    let mut first = None;
    let mut count = 0u64;
    for (i, (e, a)) in expected.chunks(element_bytes).zip(actual.chunks(element_bytes)).enumerate() {
        if e != a {
            count += 1;
            first.get_or_insert((i, e, a));
        }
    }
    // Unreachable in practice: unequal slices differ in at least one chunk.
    let Some((i, e, a)) = first else { return Err(Diff::Layout) };
    let offset = i * element_bytes;
    Err(Diff::Texel(Mismatch {
        x: (offset % row_bytes) / element_bytes,
        y: offset / row_bytes,
        expected: e.to_vec(),
        actual: a.to_vec(),
        count,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_buffers_pass() {
        let a = vec![7u8; 64];
        assert_eq!(compare(&a, &a.clone(), 16, 4), Ok(()));
    }

    #[test]
    fn single_byte_flip_is_located() {
        let a: Vec<u8> = (0..64).collect();
        let mut b = a.clone();
        b[4 * 4 + 4 * 2 + 1] ^= 0x80; // row 1 (16 B rows), element 2, byte 1
        let want = Diff::Texel(Mismatch { x: 2, y: 1, expected: a[24..28].to_vec(), actual: b[24..28].to_vec(), count: 1 });
        assert!(want.to_string().contains("x=2, y=1"));
        assert_eq!(compare(&a, &b, 16, 4), Err(want));
    }

    #[test]
    fn counts_elements_not_bytes_and_reports_length() {
        let a = vec![0u8; 32];
        let mut b = a.clone();
        b[0] = 1;
        b[1] = 1;
        b[31] = 1;
        assert!(matches!(compare(&a, &b, 8, 4), Err(Diff::Texel(Mismatch { count: 2, x: 0, y: 0, .. }))));
        assert_eq!(compare(&a, &a[..16], 8, 4), Err(Diff::Length { expected: 32, actual: 16 }));
        assert_eq!(compare(&a, &a, 6, 4), Err(Diff::Layout));
    }
}
