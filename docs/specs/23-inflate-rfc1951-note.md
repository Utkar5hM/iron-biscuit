# Spec 23: zlib inflate from RFC 1950 and RFC 1951 (clean-room note)

Source of `crates/storage/src/zlib.rs`, from RFC 1950 and RFC 1951 only (no inflater source read); all facts **[A]**.
Interface: `inflate(input, size) -> Result<Vec<u8>, ZlibError>` (`Corrupt` or `Dictionary`) and `adler32(data)`.

## 1. zlib framing [A] RFC 1950 §2.2
- `CMF`: `CM` (low nibble) must be 8, `CINFO` (high nibble) at most 7. `FLG`: `(CMF * 256 + FLG) % 31 == 0`
  (`FCHECK`); bit 5 `FDICT` (preset dictionary) is `Dictionary`.
- Then the DEFLATE data, then `ADLER32` of the uncompressed bytes, 4 bytes, most significant byte first.
- Adler-32 [A] RFC 1950 §2.2, §8.2: `s1 = 1`, `s2 = 0`; per byte `s1 += b`, `s2 += s1`, both mod 65521;
  result `s2 << 16 | s1`. Reducing every 64 KiB in 64-bit accumulators cannot overflow.

## 2. Bit order [A] RFC 1951 §3.1.1
Bytes in order, bits from the least significant. Plain fields (header, extra bits, `HLIT`...) are LSB first; Huffman
codes start with their most significant bit, so an `L`-bit code sits bit-reversed in an LSB-first buffer.

## 3. Blocks [A] RFC 1951 §3.2.3
`BFINAL` (1 bit), `BTYPE` (2 bits): 0 stored, 1 fixed, 2 dynamic, 3 reserved (error). After the `BFINAL = 1` block,
skip to the byte boundary and read `ADLER32`.
- Stored [A] §3.2.4: to a byte boundary; `LEN`, `NLEN` (u16 little-endian), `NLEN == !LEN`; copy `LEN` raw bytes.
- Compressed: decode literal/length symbols until 256 (end of block). 0..=255 is a literal byte.

## 4. Canonical Huffman construction [A] RFC 1951 §3.2.2
Lengths per symbol (0 = unused, at most 15): count `bl_count[len]` with `bl_count[0] = 0`;
`next_code[len] = (next_code[len - 1] + bl_count[len - 1]) << 1`; symbols in increasing order get `next_code[len]++`.
Validity: the Kraft sum of `2^(15 - len)` over used symbols must not exceed `2^15` (else over-subscribed). It must equal
`2^15` (complete) except for the degenerate cases RFC §3.2.7 allows: no codes at all, or exactly one code of length 1.

## 5. Length and distance symbols [A] RFC 1951 §3.2.5
- Length 257..=264: base 3..=10, no extra bits. 265..=284: extra bits `(sym - 261) / 4`; each base is the previous base
  plus `2^previous_extra`. 285: length 258, no extra bits. 286, 287: invalid.
- Distance 0..=3: base 1..=4, no extra bits. 4..=29: extra bits `(sym - 2) / 2`, base = previous base plus
  `2^previous_extra` (largest 24577 + 8191 = 32768). 30, 31: invalid.
- A match copies `length` bytes from `distance` back; it may overlap its own output (copy byte by byte in order).

## 6. Fixed codes [A] RFC 1951 §3.2.6
Literal/length lengths: 0..=143 are 8, 144..=255 are 9, 256..=279 are 7, 280..=287 are 8. Distances: 5 bits each,
built over 32 symbols so 30 and 31 decode and are rejected.

## 7. Dynamic header [A] RFC 1951 §3.2.7
`HLIT` (5 bits) + 257 literal/length lengths (at most 286), `HDIST` (5 bits) + 1 distance lengths (1 to 32: 31 and
32 are valid, symbols 30 and 31 take part in the code and are rejected only when decoded, §5),
`HCLEN` (4 bits) + 4 code-length-code lengths, 3 bits each, in the order
16 17 18 0 8 7 9 6 10 5 11 4 12 3 13 2 14 1 15 (missing ones are 0). Build that code, then decode `HLIT + HDIST`
lengths as one sequence (repeats may cross from literal into distance lengths):
0..=15 the length itself; 16 repeats the previous length 3 + (2 bits) times (error with no previous);
17 writes 3 + (3 bits) zeros; 18 writes 11 + (7 bits) zeros. Running past `HLIT + HDIST` is an error.
Symbol 256 must have a nonzero length. One distance code of length 0 means the block has no matches.

## 8. Decoder design (ours)
- Bit buffer: a `u64` refilled bytewise to at least 57 bits; peeking past the end reads zeros, consuming unbuffered
  bits is `input exhausted`. Aligning drops the partial byte and returns whole buffered bytes to the input cursor.
- Table: primary slots indexed by the next `min(maxlen, 10)` peeked bits; a code of length `L` within that width fills
  every slot whose low `L` bits equal its reversed code. Longer codes group by their low bits into a subtable indexed
  by the following bits, sized by the group's longest code. An empty slot is `invalid Huffman code`.
## 9. Errors and bounds
Typed failure, never a panic or unbounded loop: header check, reserved block type, `LEN`/`NLEN` mismatch, too many
codes, over-subscribed or incomplete lengths, repeat with no previous length, lengths overrun, missing end-of-block,
invalid Huffman code, invalid length or distance symbol, distance before output start, output overrun (capped at
`size`), input exhausted, Adler-32 mismatch, final length other than `size`. Bytes after `ADLER32` are ignored.
Every loop step consumes input bits or output space, so decoding terminates.

## 10. Oracle limit
The test oracle (`miniz_oxide`), like zlib, refuses more than 30 distance lengths at the header, stricter than
§3.2.7. The 31 and 32 cases are hand-built streams anchored by the same stream at 30, which the oracle decodes.
