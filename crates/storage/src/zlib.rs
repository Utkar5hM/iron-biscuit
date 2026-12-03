//! zlib inflate, written only from RFC 1950 (container, Adler-32) and RFC 1951 (DEFLATE) **[A]** through the
//! clean-room note `docs/specs/23-inflate-rfc1951-note.md` (spec 21 S4).
//!
//! The output is exactly the request's `UncompressedSize` and never grows past it; anything else is a typed failure,
//! never a guess or a panic (spec 23 §9). A preset dictionary (`FDICT`) is `Unsupported`. Huffman codes decode through a
//! primary lookup table indexed by the next peeked bits, with subtables for codes longer than its width (spec 23 §8).

/// Why inflate failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZlibError {
    /// The stream violates RFC 1950 / 1951 or the size contract (the reason, for logs).
    Corrupt(&'static str),
    /// A preset dictionary.
    Dictionary,
}

type Res<T> = Result<T, ZlibError>;

const fn bad(reason: &'static str) -> ZlibError {
    ZlibError::Corrupt(reason)
}

/// Longest Huffman code (RFC 1951 §3.2.2).
const MAX_LEN: usize = 15;
/// Index width of a primary lookup table.
const PRIMARY: u32 = 10;
/// Slot flag: the slot links to a subtable (offset in bits 0..16, index width in bits 16..20). A leaf slot holds the
/// symbol in bits 0..16 and the code length (1..=15) in bits 16..20; an empty slot is 0.
const LINK: u32 = 1 << 31;

/// `(base, extra bits)` of length symbols 257..=285 (RFC 1951 §3.2.5).
const LENGTHS: [(u16, u8); 29] = length_table();
/// `(base, extra bits)` of distance symbols 0..=29 (RFC 1951 §3.2.5).
const DISTANCES: [(u16, u8); 30] = distance_table();
/// Order of the code-length-code lengths in a dynamic header (RFC 1951 §3.2.7).
const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

const fn length_table() -> [(u16, u8); 29] {
    let mut table = [(0, 0); 29];
    let mut base = 3u16;
    let mut i = 0;
    while i < 28 {
        let extra = if i < 8 { 0 } else { (i - 4) / 4 };
        table[i] = (base, extra as u8);
        base += 1 << extra;
        i += 1;
    }
    table[28] = (258, 0);
    table
}

const fn distance_table() -> [(u16, u8); 30] {
    let mut table = [(0, 0); 30];
    let mut base = 1u16;
    let mut i = 0;
    while i < 30 {
        let extra = if i < 4 { 0 } else { (i - 2) / 2 };
        table[i] = (base, extra as u8);
        base += 1 << extra;
        i += 1;
    }
    table
}

/// LSB-first bit reader over the input slice (RFC 1951 §3.1.1).
struct Bits<'a> {
    src: &'a [u8],
    pos: usize,
    buf: u64,
    count: u32,
}

impl<'a> Bits<'a> {
    /// Tops the buffer up to at least 57 bits while input remains.
    fn refill(&mut self) {
        while self.count <= 56 {
            let Some(&byte) = self.src.get(self.pos) else {
                break;
            };
            self.buf |= u64::from(byte) << self.count;
            self.pos += 1;
            self.count += 8;
        }
    }

    fn consume(&mut self, n: u32) -> Res<()> {
        if n > self.count {
            return Err(bad("input exhausted"));
        }
        self.buf >>= n;
        self.count -= n;
        Ok(())
    }

    /// Reads an `n`-bit (at most 16) plain field.
    fn take(&mut self, n: u32) -> Res<u32> {
        self.refill();
        let value = (self.buf & ((1 << n) - 1)) as u32;
        self.consume(n)?;
        Ok(value)
    }

    /// Drops the partial byte and returns the whole buffered bytes to the input cursor.
    fn align(&mut self) {
        self.pos -= (self.count / 8) as usize;
        self.buf = 0;
        self.count = 0;
    }

    /// The next `n` raw bytes; only after `align`.
    fn bytes(&mut self, n: usize) -> Res<&'a [u8]> {
        let src = self.src;
        let slice = src.get(self.pos..).and_then(|rest| rest.get(..n)).ok_or(bad("input exhausted"))?;
        self.pos += n;
        Ok(slice)
    }
}

/// A canonical Huffman decoding table (spec 23 §4, §8).
struct Table {
    slots: Vec<u32>,
    width: u32,
}

impl Table {
    /// Builds the table for per-symbol code lengths (0 = unused), rejecting over-subscribed or incomplete lengths.
    fn new(lengths: &[u8]) -> Res<Self> {
        let mut count = [0u32; MAX_LEN + 1];
        for &len in lengths {
            count[usize::from(len)] += 1;
        }
        count[0] = 0;
        let kraft: u32 = (1..=MAX_LEN).map(|len| count[len] << (MAX_LEN - len)).sum();
        let used: u32 = count.iter().sum();
        if kraft > 1 << MAX_LEN {
            return Err(bad("over-subscribed code lengths"));
        }
        if kraft < 1 << MAX_LEN && used != 0 && !(used == 1 && count[1] == 1) {
            return Err(bad("incomplete code lengths"));
        }
        // First code of each length, then codes in symbol order (RFC 1951 §3.2.2).
        let mut next = [0u32; MAX_LEN + 1];
        for len in 1..=MAX_LEN {
            next[len] = (next[len - 1] + count[len - 1]) << 1;
        }
        let longest = (1..=MAX_LEN).rev().find(|&len| count[len] != 0).unwrap_or(0) as u32;
        let width = longest.min(PRIMARY);
        let mut slots = vec![0u32; 1 << width];
        let mut long = Vec::new();
        for (sym, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let len = u32::from(len);
            let code = next[len as usize];
            next[len as usize] += 1;
            let rev = code.reverse_bits() >> (32 - len);
            let leaf = sym as u32 | len << 16;
            if len <= width {
                for slot in slots.iter_mut().skip(rev as usize).step_by(1 << len) {
                    *slot = leaf;
                }
            } else {
                long.push((rev, len, leaf));
            }
        }
        if long.is_empty() {
            return Ok(Self { slots, width });
        }
        // Group longer codes by their low `width` bits; each group gets a subtable sized by its longest code.
        let mask = (1 << width) - 1;
        let mut need = vec![0u32; 1 << width];
        for &(rev, len, _) in &long {
            let group = &mut need[(rev & mask) as usize];
            *group = (*group).max(len - width);
        }
        for (prefix, &bits) in need.iter().enumerate().filter(|(_, bits)| **bits != 0) {
            slots[prefix] = LINK | bits << 16 | slots.len() as u32;
            slots.resize(slots.len() + (1 << bits), 0);
        }
        for (rev, len, leaf) in long {
            let link = slots[(rev & mask) as usize];
            let (offset, bits) = ((link & 0xFFFF) as usize, (link >> 16) & 0x1F);
            let sub = &mut slots[offset..offset + (1 << bits)];
            for slot in sub.iter_mut().skip((rev >> width) as usize).step_by(1 << (len - width)) {
                *slot = leaf;
            }
        }
        Ok(Self { slots, width })
    }

    /// Decodes one symbol.
    fn decode(&self, bits: &mut Bits) -> Res<u16> {
        bits.refill();
        let mut slot = self.slots[(bits.buf & ((1 << self.width) - 1)) as usize];
        if slot & LINK != 0 {
            let (offset, sub) = ((slot & 0xFFFF) as usize, (slot >> 16) & 0x1F);
            slot = self.slots[offset + ((bits.buf >> self.width) & ((1 << sub) - 1)) as usize];
        }
        let len = slot >> 16;
        if len == 0 {
            return Err(bad("invalid Huffman code"));
        }
        bits.consume(len)?;
        Ok(slot as u16)
    }
}

/// Output capped at the request's size.
struct Out {
    bytes: Vec<u8>,
    cap: usize,
}

impl Out {
    fn room(&self, n: usize) -> Res<()> {
        if n > self.cap - self.bytes.len() { Err(bad("output overrun")) } else { Ok(()) }
    }

    fn extend(&mut self, data: &[u8]) -> Res<()> {
        self.room(data.len())?;
        self.bytes.extend_from_slice(data);
        Ok(())
    }

    /// Copies `len` bytes from `dist` back; the source may overlap the bytes being written.
    fn copy(&mut self, dist: usize, len: usize) -> Res<()> {
        let start = self.bytes.len().checked_sub(dist).ok_or(bad("distance before output start"))?;
        self.room(len)?;
        if dist >= len {
            self.bytes.extend_from_within(start..start + len);
        } else {
            for i in start..start + len {
                self.bytes.push(self.bytes[i]);
            }
        }
        Ok(())
    }
}

/// Inflates the zlib stream `input` into exactly `size` bytes.
pub fn inflate(input: &[u8], size: usize) -> Result<Vec<u8>, ZlibError> {
    let [cmf, flg, ..] = *input else {
        return Err(bad("input exhausted"));
    };
    if cmf & 0x0F != 8 || cmf >> 4 > 7 || (u16::from(cmf) << 8 | u16::from(flg)) % 31 != 0 {
        return Err(bad("header check"));
    }
    if flg & 0x20 != 0 {
        return Err(ZlibError::Dictionary);
    }
    let mut bits = Bits { src: input, pos: 2, buf: 0, count: 0 };
    let mut out = Out { bytes: Vec::with_capacity(size), cap: size };
    let mut fixed = None;
    loop {
        let header = bits.take(3)?;
        match header >> 1 {
            0 => stored(&mut bits, &mut out)?,
            1 => {
                if fixed.is_none() {
                    fixed = Some(fixed_tables()?);
                }
                if let Some((lit, dist)) = &fixed {
                    block(&mut bits, &mut out, lit, dist)?;
                }
            }
            2 => {
                let (lit, dist) = dynamic_tables(&mut bits)?;
                block(&mut bits, &mut out, &lit, &dist)?;
            }
            _ => return Err(bad("reserved block type")),
        }
        if header & 1 == 1 {
            break;
        }
    }
    bits.align();
    let trailer = bits.bytes(4)?;
    if out.bytes.len() != size {
        return Err(bad("final length differs from UncompressedSize"));
    }
    if u32::from_be_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]) != adler32(&out.bytes) {
        return Err(bad("Adler-32 mismatch"));
    }
    Ok(out.bytes)
}

/// A stored block (RFC 1951 §3.2.4).
fn stored(bits: &mut Bits, out: &mut Out) -> Res<()> {
    bits.align();
    let header = bits.bytes(4)?;
    let len = u16::from_le_bytes([header[0], header[1]]);
    if len != !u16::from_le_bytes([header[2], header[3]]) {
        return Err(bad("LEN/NLEN mismatch"));
    }
    out.extend(bits.bytes(usize::from(len))?)
}

/// The fixed literal/length and distance codes (RFC 1951 §3.2.6).
fn fixed_tables() -> Res<(Table, Table)> {
    let mut lit = [8u8; 288];
    lit[144..256].fill(9);
    lit[256..280].fill(7);
    Ok((Table::new(&lit)?, Table::new(&[5; 32])?))
}

/// The dynamic header's literal/length and distance codes (RFC 1951 §3.2.7).
fn dynamic_tables(bits: &mut Bits) -> Res<(Table, Table)> {
    let hlit = bits.take(5)? as usize + 257;
    // HDIST + 1 is 1 to 32 (§3.2.7): distance symbols 30 and 31 may carry lengths, but `block` rejects either one
    // when it is decoded.
    let hdist = bits.take(5)? as usize + 1;
    let hclen = bits.take(4)? as usize + 4;
    if hlit > 286 {
        return Err(bad("too many length codes"));
    }
    let mut cl = [0u8; 19];
    for &sym in &CL_ORDER[..hclen] {
        cl[sym] = bits.take(3)? as u8;
    }
    let cl = Table::new(&cl)?;
    let total = hlit + hdist;
    let mut lens = [0u8; 286 + 32];
    let mut i = 0;
    while i < total {
        let (value, times) = match cl.decode(bits)? {
            sym @ 0..=15 => (sym as u8, 1),
            16 => {
                let prev = i.checked_sub(1).map(|p| lens[p]).ok_or(bad("repeat with no previous length"))?;
                (prev, 3 + bits.take(2)?)
            }
            17 => (0, 3 + bits.take(3)?),
            _ => (0, 11 + bits.take(7)?),
        };
        let end = i + times as usize;
        if end > total {
            return Err(bad("code lengths overrun"));
        }
        lens[i..end].fill(value);
        i = end;
    }
    if lens[256] == 0 {
        return Err(bad("missing end-of-block code"));
    }
    Ok((Table::new(&lens[..hlit])?, Table::new(&lens[hlit..total])?))
}

/// Decodes one compressed block's symbols up to end-of-block (RFC 1951 §3.2.5).
fn block(bits: &mut Bits, out: &mut Out, lit: &Table, dist: &Table) -> Res<()> {
    loop {
        let sym = lit.decode(bits)?;
        if sym < 256 {
            out.room(1)?;
            out.bytes.push(sym as u8);
            continue;
        }
        if sym == 256 {
            return Ok(());
        }
        let &(base, extra) = LENGTHS.get(usize::from(sym - 257)).ok_or(bad("invalid length symbol"))?;
        let len = usize::from(base) + bits.take(u32::from(extra))? as usize;
        let &(base, extra) = DISTANCES.get(usize::from(dist.decode(bits)?)).ok_or(bad("invalid distance symbol"))?;
        out.copy(usize::from(base) + bits.take(u32::from(extra))? as usize, len)?;
    }
}

/// Adler-32 (RFC 1950 §2.2, §8.2).
pub fn adler32(data: &[u8]) -> u32 {
    const MODULUS: u64 = 65521;
    let (mut a, mut b) = (1u64, 0u64);
    for chunk in data.chunks(1 << 16) {
        for &byte in chunk {
            a += u64::from(byte);
            b += a;
        }
        a %= MODULUS;
        b %= MODULUS;
    }
    (b << 16 | a) as u32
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

    /// Byte-exact against `miniz_oxide` as a black-box oracle (spec 23): stored, fixed and dynamic blocks over random
    /// data of several sizes; every truncation fails; a corrupted stream either fails or matches the oracle.
    #[test]
    fn matches_miniz_oracle() {
        use miniz_oxide::deflate::compress_to_vec_zlib;
        use miniz_oxide::inflate::decompress_to_vec_zlib;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut seen = [false; 3];
        for size in [0usize, 1, 7, 300, 4096, 70_000, 300_000] {
            // Uniform bytes, a 4-symbol alphabet, and geometric bytes whose rare symbols need codes over 10 bits.
            for kind in 0..3 {
                let data: Vec<u8> = (0..size)
                    .map(|_| match kind {
                        0 => next() as u8,
                        1 => (next() % 4) as u8,
                        _ => next().trailing_zeros() as u8,
                    })
                    .collect();
                for level in [0u8, 1, 6, 10] {
                    let z = compress_to_vec_zlib(&data, level);
                    seen[usize::from((z[2] >> 1) & 3)] = true;
                    let ours = inflate(&z, size);
                    assert_eq!(ours.as_deref(), Ok(&data[..]), "size {size} kind {kind} level {level}");
                    assert_eq!(ours.as_deref().ok(), decompress_to_vec_zlib(&z).as_deref().ok());
                    assert!(inflate(&z, size + 1).is_err() && (size == 0 || inflate(&z, size - 1).is_err()));
                    if size > 4096 {
                        continue;
                    }
                    for cut in 0..z.len() {
                        assert!(inflate(&z[..cut], size).is_err(), "truncated at {cut}");
                    }
                    for _ in 0..200 {
                        let mut bad = z.clone();
                        let at = (next() as usize) % bad.len();
                        bad[at] ^= 1 << (next() % 8);
                        if let Ok(bytes) = inflate(&bad, size) {
                            assert_eq!(decompress_to_vec_zlib(&bad).ok(), Some(bytes), "corrupt at {at}");
                        }
                    }
                }
            }
        }
        assert_eq!(seen, [true; 3], "stored, fixed and dynamic first blocks all exercised");

        // RFC 1951 §3.2.7: HDIST + 1 may be 31 or 32. The oracle, like zlib, refuses more than 30 distance lengths at
        // the header, so it anchors the hand-built stream at 30; the 31 and 32 streams differ only in the declared
        // count and the position of the second distance code (symbol 30 or 31), which decodes as an error.
        let z = dynamic_hdist(30, false);
        assert_eq!(inflate(&z, 4).ok(), decompress_to_vec_zlib(&z).ok(), "HDIST 30");
        for hdist in [31usize, 32] {
            assert_eq!(inflate(&dynamic_hdist(hdist, false), 4), Ok(b"aaaa".to_vec()), "HDIST {hdist}");
            assert_eq!(inflate(&dynamic_hdist(hdist, true), 4), Err(ZlibError::Corrupt("invalid distance symbol")), "HDIST {hdist}, symbol {}", hdist - 1);
        }
    }

    /// A zlib stream of one dynamic block with `hdist` distance code lengths: literal `a`, then length 3 at distance
    /// symbol 0 (distance 1), or at symbol `hdist - 1` when `high`. Codes: literal/length `a` 1 bit, 256 and 257 2 bits;
    /// distance 0 and `hdist - 1` 1 bit; code-length symbols 0, 1, 2 and 18 2 bits each.
    fn dynamic_hdist(hdist: usize, high: bool) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        let mut at = 0u32;
        let mut put = |v: u32, n: u32| {
            for i in 0..n {
                if at.is_multiple_of(8) {
                    out.push(0);
                }
                let last = out.len() - 1;
                out[last] |= (((v >> i) & 1) as u8) << (at % 8);
                at += 1;
            }
        };
        // Huffman codes go most significant bit first.
        let code = |put: &mut dyn FnMut(u32, u32), c: u32, len: u32| (0..len).rev().for_each(|i| put((c >> i) & 1, 1));
        put(1, 1);
        put(2, 2);
        put(258 - 257, 5);
        put(hdist as u32 - 1, 5);
        put(18 - 4, 4);
        for &sym in &CL_ORDER[..18] {
            put(if matches!(sym, 0 | 1 | 2 | 18) { 2 } else { 0 }, 3);
        }
        let mut lens = vec![0u32; 258 + hdist];
        (lens[97], lens[256], lens[257], lens[258], lens[257 + hdist]) = (1, 2, 2, 1, 1);
        let cl = |sym: u32| match sym {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => 3,
        };
        let mut i = 0;
        while i < lens.len() {
            let zeros = lens[i..].iter().take_while(|&&l| l == 0).count().min(138);
            if zeros >= 11 {
                code(&mut put, cl(18), 2);
                put(zeros as u32 - 11, 7);
                i += zeros;
            } else {
                code(&mut put, cl(lens[i]), 2);
                i += 1;
            }
        }
        // `a`, length 3 (symbol 257), distance symbol 0 (code 0) or the high one (code 1), end of block (code 10).
        code(&mut put, 0, 1);
        code(&mut put, 0b11, 2);
        code(&mut put, u32::from(high), 1);
        code(&mut put, 0b10, 2);
        out.extend_from_slice(&adler32(b"aaaa").to_be_bytes());
        out
    }
}
