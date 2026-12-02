//! [`OperandVec`]: an inline small vector for instruction operand lists, so decoding an [`crate::Inst`] does not heap
//! allocate. Lists longer than the inline capacity (never produced by the gfx1030 decoder) spill to a `Vec` instead of
//! failing, so `push` stays infallible and panic-free.

use std::fmt;
use std::ops::{Deref, DerefMut};

/// Operand list with `N` inline slots. Derefs to `[T]`; compares equal by contents.
#[derive(Clone)]
pub struct OperandVec<T: Copy, const N: usize> {
    repr: Repr<T, N>,
}

#[derive(Clone)]
enum Repr<T: Copy, const N: usize> {
    /// No element yet (the inline array is filled from the first element, so `T` needs no `Default`).
    Empty,
    /// `buf[..len]` are the elements.
    Inline { len: usize, buf: [T; N] },
    /// Spilled past `N`.
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> OperandVec<T, N> {
    /// Empty list.
    pub const fn new() -> Self {
        Self { repr: Repr::Empty }
    }

    /// Appends `v`.
    pub fn push(&mut self, v: T) {
        match &mut self.repr {
            Repr::Empty if N > 0 => self.repr = Repr::Inline { len: 1, buf: [v; N] },
            Repr::Empty => self.repr = Repr::Heap(vec![v]),
            Repr::Inline { len, buf } if *len < N => {
                buf[*len] = v;
                *len += 1;
            }
            Repr::Inline { len, buf } => {
                let mut heap = Vec::with_capacity(*len + 1);
                heap.extend_from_slice(&buf[..*len]);
                heap.push(v);
                self.repr = Repr::Heap(heap);
            }
            Repr::Heap(h) => h.push(v),
        }
    }

    /// The elements.
    pub fn as_slice(&self) -> &[T] {
        match &self.repr {
            Repr::Empty => &[],
            Repr::Inline { len, buf } => &buf[..*len],
            Repr::Heap(h) => h,
        }
    }

    /// The elements, mutably.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.repr {
            Repr::Empty => &mut [],
            Repr::Inline { len, buf } => &mut buf[..*len],
            Repr::Heap(h) => h,
        }
    }
}

impl<T: Copy, const N: usize> Default for OperandVec<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy, const N: usize> Deref for OperandVec<T, N> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy, const N: usize> DerefMut for OperandVec<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy + PartialEq, const N: usize> PartialEq for OperandVec<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Eq, const N: usize> Eq for OperandVec<T, N> {}

impl<T: Copy + std::hash::Hash, const N: usize> std::hash::Hash for OperandVec<T, N> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

impl<T: Copy + fmt::Debug, const N: usize> fmt::Debug for OperandVec<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl<T: Copy, const N: usize> Extend<T> for OperandVec<T, N> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for v in iter {
            self.push(v);
        }
    }
}

impl<T: Copy, const N: usize> FromIterator<T> for OperandVec<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut v = Self::new();
        v.extend(iter);
        v
    }
}

impl<'a, T: Copy, const N: usize> IntoIterator for &'a OperandVec<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// By-value iterator of an [`OperandVec`].
#[derive(Debug, Clone)]
pub struct IntoIter<T: Copy, const N: usize> {
    v: OperandVec<T, N>,
    i: usize,
}

impl<T: Copy, const N: usize> Iterator for IntoIter<T, N> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        let r = self.v.as_slice().get(self.i).copied();
        self.i += usize::from(r.is_some());
        r
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.v.len() - self.i;
        (n, Some(n))
    }
}

impl<T: Copy, const N: usize> ExactSizeIterator for IntoIter<T, N> {}

impl<T: Copy, const N: usize> IntoIterator for OperandVec<T, N> {
    type Item = T;
    type IntoIter = IntoIter<T, N>;

    fn into_iter(self) -> Self::IntoIter {
        IntoIter { v: self, i: 0 }
    }
}

impl<T: Copy, const N: usize> From<Vec<T>> for OperandVec<T, N> {
    fn from(v: Vec<T>) -> Self {
        v.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::OperandVec;

    #[test]
    fn inline_then_spill() {
        let mut v: OperandVec<u32, 2> = OperandVec::new();
        assert!(v.is_empty());
        v.push(1);
        v.push(2);
        assert_eq!(v.as_slice(), &[1, 2]);
        v.push(3);
        assert_eq!(v.len(), 3);
        assert_eq!(v.first(), Some(&1));
        assert_eq!(v.get(2), Some(&3));
        v[0] = 9;
        assert_eq!(v.iter().copied().collect::<Vec<_>>(), vec![9, 2, 3]);
        let w: OperandVec<u32, 2> = vec![9, 2, 3].into();
        assert_eq!(v, w);
        let by_value: Vec<u32> = OperandVec::<u32, 4>::from(vec![5, 6]).into_iter().collect();
        assert_eq!(by_value, vec![5, 6]);
    }
}
