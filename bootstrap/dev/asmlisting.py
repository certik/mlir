#!/usr/bin/env python3
"""Development aid (NOT part of the bootstrap chain).

Assemble an aarch64 .s file with clang and print an annotated listing in which
every instruction of the source appears as its 4 machine code bytes followed by
the source line as a comment. The listing is accepted by hex0 (and by hex1).
Anyone can re-run this script to check that the committed *.hex0 / *.hex1
files match their assembly sources, using an assembler independent from the
bootstrap.

With --hex1 the listing uses hex1's labels instead of fixed offsets: each
label of the source becomes `:N`, and an instruction that refers to a label
is listed with that field zeroed, followed by the fixup `>kN` (k = B for
b/bl, C for b.cond/cbz/cbnz, A for adr) that hex1 fills in.

usage: asmlisting.py FILE.s            -> hex0 listing on stdout
       asmlisting.py --hex1 FILE.s     -> hex1 listing on stdout
       asmlisting.py --bytes FILE.s    -> raw machine code on stdout
"""
import ast, os, re, struct, subprocess, sys, tempfile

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

LABEL = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*):$')

def listing_hex1(path):
    code = text_bytes(path)
    lines = open(path).read().splitlines()
    labels = {}
    for line in lines:
        m = LABEL.match(line.split('//')[0].strip())
        if m:
            labels[m.group(1)] = len(labels) + 1
    out, pc = [], 0
    for line in lines:
        s = line.strip()
        body = s.split('//')[0].strip()
        if not s:
            out.append('')
        elif s.startswith('//'):
            out.append('#' + s[2:])
        elif LABEL.match(body):
            name = LABEL.match(body).group(1)
            out.append(':%-10d # %s (offset 0x%04x)' % (labels[name], name, pc))
        elif body.startswith('.p2align'):
            n = 1 << int(body.split()[1])
            pad = (-pc) % n
            for k in range(0, pad, 4):
                w = code[pc:pc + 4]
                assert w == bytes.fromhex('1f2003d5'), w
                out.append('%s   ; %04x: nop (padding to %d bytes)' % (' '.join('%02x' % b for b in w), pc, n))
                pc += 4
        elif body.startswith('.asci') or (body.startswith('.word') and ',' in body):
            # data: listed 16 bytes to a line, the source line on the first
            if body.startswith('.word'):
                n = 4 * len(body[5:].split(','))
            else:
                n = len(ast.literal_eval(body.split(None, 1)[1])) + body.startswith('.asciz')
            first = True
            for k in range(pc, pc + n, 16):
                hx = ' '.join('%02x' % b for b in code[k:min(k + 16, pc + n)])
                out.append('%-47s ; %04x: %s' % (hx, k, line.strip() if first else ''))
                first = False
            pc += n
        else:
            w = bytearray(code[pc:pc + 4])
            fix = ''
            if not body.startswith('.'):
                mnem = body.split()[0]
                ops = [o.strip() for o in body[len(mnem):].split(',')]
                refs = [o for o in ops if o in labels]
                if refs:
                    assert len(refs) == 1, line
                    v = struct.unpack('<I', w)[0]
                    if mnem in ('b', 'bl'):
                        kind, v = 'B', v & ~0x3ffffff
                    elif mnem.startswith('b.') or mnem in ('cbz', 'cbnz'):
                        kind, v = 'C', v & ~(0x7ffff << 5)
                    elif mnem == 'adr':
                        kind, v = 'A', v & ~(0x7ffff << 5) & ~(3 << 29)
                    else:
                        raise SystemExit('hex1 has no fixup for: ' + line)
                    w = struct.pack('<I', v)
                    fix = ' >%s%d' % (kind, labels[refs[0]])
            out.append('%s%-8s; %04x: %s' % (' '.join('%02x' % b for b in w), fix, pc, line.rstrip()))
            pc += 4
    assert pc == len(code), (pc, len(code))
    return '\n'.join(out) + '\n'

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
    elif sys.argv[1] == '--hex1':
        sys.stdout.write(listing_hex1(sys.argv[2]))
    else:
        sys.stdout.write(listing(sys.argv[1]))
