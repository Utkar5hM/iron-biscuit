"""Regenerates the `slice5.oracle` fixture from the pinned LLVM (spec 15 §2 ISA gate). CPU only, no GPU.

    python -I crates/isa/tests/fixtures/regen.py [--llvm-bin DIR]

Oracle: `llc` (its MC assembler parses `module asm`) and `llvm-objdump --mcpu=gfx1030` from rustup's `llvm-tools`
component, LLVM 23.1.5 (`rustup component add llvm-tools`; `llvm-mc` is not shipped there, `llc` assembles instead).

1. Round trip (= `oracle roundtrip`): every line of `slice5.s` is assembled and disassembled; the text must come back
   unchanged. Its words and text become the `@roundtrip` section.
2. Sweep: the words of every other data line are disassembled again and the text column is rewritten. `#` comments
   and `@section` headers are kept. A text of `.long ...` means LLVM refuses the words.

`tests/slice5_oracle.rs` then checks our decoder against the file offline.
"""
import os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "slice5.oracle")
ASM = os.path.join(HERE, "slice5.s")


def llvm_bin():
    if "--llvm-bin" in sys.argv:
        return sys.argv[sys.argv.index("--llvm-bin") + 1]
    sysroot = subprocess.run(["rustc", "--print", "sysroot"], capture_output=True, text=True, check=True).stdout.strip()
    host = re.search(r"host: (\S+)", subprocess.run(["rustc", "-vV"], capture_output=True, text=True).stdout).group(1)
    return os.path.join(sysroot, "lib", "rustlib", host, "bin")


def disassemble(bodies):
    """Assembles each body (asm text) into its own section; returns `(words, text)` per body."""
    bin_ = llvm_bin()
    ll = []
    for i, body in enumerate(bodies):
        ll.append('module asm ".section .text.c%d,\\22ax\\22,@progbits"' % i)
        ll.append('module asm "%s"' % body.replace("\\", "\\5C").replace('"', "\\22"))
    with tempfile.TemporaryDirectory() as tmp:
        src, obj = os.path.join(tmp, "t.ll"), os.path.join(tmp, "t.o")
        open(src, "w", encoding="utf-8").write("\n".join(ll) + "\n")
        subprocess.run([os.path.join(bin_, "llc"), "-mtriple=amdgcn", "-mcpu=gfx1030", "-filetype=obj", src, "-o", obj], check=True)
        dump = subprocess.run([os.path.join(bin_, "llvm-objdump"), "-d", "--mcpu=gfx1030", obj], capture_output=True, text=True, check=True).stdout
    sections, cur = [], None
    for line in dump.splitlines():
        if line.startswith("Disassembly of section"):
            cur = [[], []]
            sections.append(cur)
        elif line.startswith("\t") and cur is not None and "//" in line:
            text, _, enc = line.partition("//")
            cur[0].append(enc.split(":", 1)[1].strip())
            cur[1].append(" ".join(text.split()))
    assert len(sections) == len(bodies), "objdump returned %d sections for %d inputs" % (len(sections), len(bodies))
    return [(" ;; ".join(w), " ;; ".join(t)) for w, t in sections]


def main():
    asm = [l.split(";")[0].strip() for l in open(ASM, encoding="utf-8")]
    asm = [l for l in asm if l]
    rt = disassemble(asm)
    bad = [(a, t) for a, (_, t) in zip(asm, rt) if " ".join(a.split()) != t]
    for a, t in bad:
        print("roundtrip mismatch: `%s` -> `%s`" % (a, t))
    print("roundtrip gfx1030: %d instructions, %d mismatches" % (len(asm), len(bad)))
    head, rows, section = [], [], None
    for line in open(FIXTURE, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("@"):
            section = line
        if section == "@roundtrip" and not line.startswith(("@", "#")):
            continue
        rows.append(line if (not line or line.startswith(("#", "@"))) else line.split("|")[0].strip())
    data = [r for r in rows if r and not r.startswith(("#", "@"))]
    texts = dict(zip(data, (t for _, t in disassemble([".long " + ", ".join("0x" + w for w in d.split()) for d in data]))))
    lines = []
    for r in rows:
        lines.append(r if (not r or r.startswith(("#", "@"))) else "%s | %s" % (r, texts[r]))
        if r == "@roundtrip":
            lines.extend("%s | %s" % (w.replace(" ;; ", " "), t) for w, t in rt)
    open(FIXTURE, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("wrote %s: %d sweep lines" % (FIXTURE, len(data)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
