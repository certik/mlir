#!/usr/bin/env python3
"""Development aid (NOT part of the bootstrap chain).

Assemble an aarch64 .s file with clang and print an annotated listing in which
every instruction of the source appears as its 4 machine code bytes followed by
the source line as a comment. The listing is accepted by hex0 (and by hex1).
Anyone can re-run this script to check that the committed *.hex0 files match
their assembly sources, using an assembler independent from the bootstrap.

usage: asmlisting.py FILE.s            -> listing on stdout
       asmlisting.py --bytes FILE.s    -> raw machine code on stdout
"""
import os, re, struct, subprocess, sys, tempfile

def text_bytes(path):
    with tempfile.TemporaryDirectory() as d:
        obj = os.path.join(d, 'a.o')
        subprocess.run(['clang', '-c', '-arch', 'arm64', path, '-o', obj], check=True)
        data = open(obj, 'rb').read()
    ncmds = struct.unpack_from('<I', data, 16)[0]
    off = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from('<II', data, off)
        if cmd == 0x19:
            nsect = struct.unpack_from('<I', data, off + 64)[0]
            for i in range(nsect):
                s = off + 72 + i * 80
                if data[s:s + 16].rstrip(b'\0') == b'__text':
                    sz = struct.unpack_from('<Q', data, s + 40)[0]
                    fo = struct.unpack_from('<I', data, s + 48)[0]
                    nrel = struct.unpack_from('<I', data, s + 60)[0]
                    assert nrel == 0, 'unexpected relocations'
                    return data[fo:fo + sz]
        off += size
    raise SystemExit('no __text')

def listing(path):
    code = text_bytes(path)
    out, pc = [], 0
    for line in open(path).read().splitlines():
        s = line.strip()
        if not s:
            out.append('')
        elif s.startswith('//'):
            out.append('#' + s[2:])
        elif re.match(r'^[A-Za-z_][A-Za-z0-9_]*:$', s):
            out.append('#%-11s ; offset 0x%04x' % (s, pc))
        else:
            w = code[pc:pc + 4]
            out.append('%s   ; %04x: %s' % (' '.join('%02x' % b for b in w), pc, line.rstrip()))
            pc += 4
    assert pc == len(code), (pc, len(code))
    return '\n'.join(out) + '\n'

if __name__ == '__main__':
    if sys.argv[1] == '--bytes':
        sys.stdout.buffer.write(text_bytes(sys.argv[2]))
    else:
        sys.stdout.write(listing(sys.argv[1]))
