//! zlib inflate written from RFC 1950 (container, Adler-32) and RFC 1951 (DEFLATE) **[A]** (spec 21 S4).
//!
//! The output is exactly the request's `UncompressedSize` and never grows; anything else is a typed failure, never a
//! guess: header check, reserved block type, `LEN`/`NLEN` mismatch, over-subscribed or incomplete code lengths (RFC
//! 1951 permits only a code whose lengths are all 0 or a single 1), a distance before the output start, output
//! overrun, input exhausted, Adler-32 mismatch, or a final length other than `UncompressedSize`. A preset dictionary
//! (`FDICT`) is `Unsupported`. Canonical Huffman decoding by code-length counts, bit by bit (RFC 1951 §3.2.2).

/// Why inflate failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZlibError {
    /// The stream violates RFC 1950 / 1951 or the size contract (the reason, for logs).
    Corrupt(&'static str),
    /// A preset dictionary.
    Dictionary,
}

const MAX_BITS: usize = 15;

/// A canonical Huffman code: codes per length and the symbols in code order.
struct Huffman {
    count: [u16; MAX_BITS + 1],
    symbol: Vec<u16>,
}

impl Huffman {
    /// Builds the code of `lengths`; incomplete codes are refused unless every length is 0 or one length is 1.
    fn new(lengths: &[u8]) -> Result<Self, ZlibError> {
        let mut count = [0u16; MAX_BITS + 1];
        for &l in lengths {
            count[l as usize] += 1;
        }
        let mut left: i32 = 1;
        for &c in &count[1..] {
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err(ZlibError::Corrupt("over-subscribed code lengths"));
            }
        }
        if left > 0 && lengths.len() != usize::from(count[0]) + usize::from(count[1]) {
            return Err(ZlibError::Corrupt("incomplete code lengths"));
        }
        let mut offs = [0u16; MAX_BITS + 2];
        for l in 1..=MAX_BITS {
            offs[l + 1] = offs[l] + count[l];
        }
        let mut symbol = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbol[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Self { count, symbol })
    }
}

struct Bits<'a> {
    input: &'a [u8],
    pos: usize,
    buf: u64,
    have: u32,
}

impl Bits<'_> {
    fn need(&mut self, n: u32) -> Result<(), ZlibError> {
        while self.have < n {
            let b = *self.input.get(self.pos).ok_or(ZlibError::Corrupt("input exhausted"))?;
            self.pos += 1;
            self.buf |= u64::from(b) << self.have;
            self.have += 8;
        }
        Ok(())
    }

    fn bits(&mut self, n: u32) -> Result<u32, ZlibError> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.have -= n;
        Ok(v)
    }

    /// Drops the bits up to the next byte boundary.
    fn align(&mut self) {
        let drop = self.have % 8;
        self.buf >>= drop;
        self.have -= drop;
    }

    fn decode(&mut self, h: &Huffman) -> Result<u16, ZlibError> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..=MAX_BITS {
            code |= self.bits(1)? as i32;
            let count = i32::from(h.count[len]);
            if code - count < first {
                return Ok(h.symbol[(index + code - first) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(ZlibError::Corrupt("invalid Huffman code"))
    }
}

const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] =
    [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
/// Order of the code-length code lengths (RFC 1951 §3.2.7).
const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// Inflates the zlib stream `input` into exactly `size` bytes.
pub fn inflate(input: &[u8], size: usize) -> Result<Vec<u8>, ZlibError> {
    use ZlibError::Corrupt;
    let (&cmf, &flg) = (input.first().ok_or(Corrupt("input exhausted"))?, input.get(1).ok_or(Corrupt("input exhausted"))?);
    if cmf & 0x0F != 8 || cmf >> 4 > 7 || (u16::from(cmf) << 8 | u16::from(flg)) % 31 != 0 {
        return Err(Corrupt("header check"));
    }
    if flg & 0x20 != 0 {
        return Err(ZlibError::Dictionary);
    }
    let mut out = Vec::with_capacity(size);
    let mut s = Bits { input, pos: 2, buf: 0, have: 0 };
    let (fixed_len, fixed_dist) = {
        let mut l = [8u8; 288];
        l[144..256].fill(9);
        l[256..280].fill(7);
        // Distance symbols 30 and 31 take part in the fixed code but never occur (RFC 1951 §3.2.6).
        (Huffman::new(&l)?, Huffman::new(&[5u8; 32])?)
    };
    loop {
        let last = s.bits(1)? == 1;
        match s.bits(2)? {
            0 => {
                s.align();
                let len = s.bits(16)?;
                if s.bits(16)? != !len & 0xFFFF {
                    return Err(Corrupt("LEN/NLEN mismatch"));
                }
                for _ in 0..len {
                    push(&mut out, size, s.bits(8)? as u8)?;
                }
            }
            1 => codes(&mut s, &mut out, size, &fixed_len, &fixed_dist)?,
            2 => {
                let (nlen, ndist, ncode) = (s.bits(5)? as usize + 257, s.bits(5)? as usize + 1, s.bits(4)? as usize + 4);
                if nlen > 286 || ndist > 30 {
                    return Err(Corrupt("too many length or distance codes"));
                }
                let mut cl = [0u8; 19];
                for &i in &CL_ORDER[..ncode] {
                    cl[i] = s.bits(3)? as u8;
                }
                let clh = Huffman::new(&cl)?;
                let mut lengths = vec![0u8; nlen + ndist];
                let mut i = 0;
                while i < nlen + ndist {
                    let sym = s.decode(&clh)?;
                    let (value, repeat) = match sym {
                        0..=15 => (sym as u8, 1),
                        16 => (*lengths.get(i.wrapping_sub(1)).ok_or(Corrupt("repeat with no previous length"))?, 3 + s.bits(2)?),
                        17 => (0, 3 + s.bits(3)?),
                        _ => (0, 11 + s.bits(7)?),
                    };
                    let end = i + repeat as usize;
                    if end > nlen + ndist {
                        return Err(Corrupt("code lengths overrun"));
                    }
                    lengths[i..end].fill(value);
                    i = end;
                }
                if lengths[256] == 0 {
                    return Err(Corrupt("no end-of-block code"));
                }
                let (lh, dh) = (Huffman::new(&lengths[..nlen])?, Huffman::new(&lengths[nlen..])?);
                codes(&mut s, &mut out, size, &lh, &dh)?;
            }
            _ => return Err(Corrupt("reserved block type")),
        }
        if last {
            break;
        }
    }
    s.align();
    let mut adler = 0u32;
    for _ in 0..4 {
        adler = adler << 8 | s.bits(8)?; // big-endian (RFC 1950 §2.1)
    }
    if adler != adler32(&out) {
        return Err(Corrupt("Adler-32 mismatch"));
    }
    if out.len() != size {
        return Err(Corrupt("final length differs from UncompressedSize"));
    }
    Ok(out)
}

fn push(out: &mut Vec<u8>, size: usize, b: u8) -> Result<(), ZlibError> {
    if out.len() >= size {
        return Err(ZlibError::Corrupt("output overrun"));
    }
    out.push(b);
    Ok(())
}

/// One compressed block.
fn codes(s: &mut Bits, out: &mut Vec<u8>, size: usize, lh: &Huffman, dh: &Huffman) -> Result<(), ZlibError> {
    use ZlibError::Corrupt;
    loop {
        let sym = s.decode(lh)? as usize;
        match sym {
            0..=255 => push(out, size, sym as u8)?,
            256 => return Ok(()),
            _ => {
                let k = sym - 257;
                let len = *LEN_BASE.get(k).ok_or(Corrupt("invalid length symbol"))? as usize + s.bits(u32::from(LEN_EXTRA[k]))? as usize;
                let d = s.decode(dh)? as usize;
                let dist = *DIST_BASE.get(d).ok_or(Corrupt("invalid distance symbol"))? as usize + s.bits(u32::from(DIST_EXTRA[d]))? as usize;
                if dist > out.len() {
                    return Err(Corrupt("distance before the output start"));
                }
                if out.len() + len > size {
                    return Err(Corrupt("output overrun"));
                }
                let from = out.len() - dist;
                for i in 0..len {
                    out.push(out[from + i]);
                }
            }
        }
    }
}

/// Adler-32 (RFC 1950 §8).
pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += u32::from(x);
            b += a;
        }
        a %= 65_521;
        b %= 65_521;
    }
    b << 16 | a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stored block and a fixed-Huffman block with a back-reference, both from RFC 1951 encoding by hand.
    #[test]
    fn stored_and_fixed_blocks() {
        // "hello" stored: header 78 01, BFINAL=1 BTYPE=00, LEN 5, NLEN !5, data, Adler-32.
        let mut z = vec![0x78, 0x01, 0x01, 0x05, 0x00, 0xFA, 0xFF];
        z.extend_from_slice(b"hello");
        z.extend_from_slice(&adler32(b"hello").to_be_bytes());
        assert_eq!(inflate(&z, 5), Ok(b"hello".to_vec()));
        assert_eq!(inflate(&z, 4), Err(ZlibError::Corrupt("output overrun")));
        assert_eq!(inflate(&z, 6), Err(ZlibError::Corrupt("final length differs from UncompressedSize")));
        let mut bad = z.clone();
        bad[13] ^= 1;
        assert_eq!(inflate(&bad, 5), Err(ZlibError::Corrupt("Adler-32 mismatch")));
        // "aaaa" fixed Huffman: literal 'a', then length 3 at distance 1 (zlib's own output for "aaaa").
        let mut f = vec![0x78, 0x9C, 0x4B, 0x4C, 0x4C, 0x4C, 0x04, 0x00];
        f.extend_from_slice(&adler32(b"aaaa").to_be_bytes());
        assert_eq!(inflate(&f, 4), Ok(b"aaaa".to_vec()));
        assert_eq!(inflate(&[0x78, 0xBB], 1), Err(ZlibError::Dictionary));
        assert_eq!(inflate(&[0x78, 0x02], 1), Err(ZlibError::Corrupt("header check")));
    }
}
