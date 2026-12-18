#!/usr/bin/env python3
"""Development aid (NOT part of the bootstrap chain).

Assemble an aarch64 .s file with clang and print an annotated listing in which
every instruction of the source appears as its 4 machine code bytes, its
offset and the source line as a comment; a branch also shows the offset it
goes to. dev/mkseed.py uses it for the hex files of seed0, so anyone can re-run
it to check that the committed hex matches the .s files, using an assembler independent
from the bootstrap.

usage: asmlisting.py FILE.s            -> listing on stdout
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

def data_size(body):
    if body.startswith('.word'):
        return 4 * len(body[5:].split(','))
    if body.startswith('.byte'):
        return len(body[5:].split(','))
    return len(ast.literal_eval(body.split(None, 1)[1])) + body.startswith('.asciz')

def listing(path):
    """Plain listing: fixed offsets; a branch shows the offset it goes to."""
    code = text_bytes(path)
    lines = open(path).read().splitlines()
    labels, pc = {}, 0
    for line in lines:
        body = line.split('//')[0].strip()
        m = LABEL.match(body)
        if m:
            labels[m.group(1)] = pc
        elif body.startswith('.'):
            pc += data_size(body)
        elif body:
            pc += 4
    out, pc = [], 0
    for line in lines:
        s = line.strip()
        body = s.split('//')[0].strip()
        if not s:
            out.append('')
        elif s.startswith('//'):
            out.append('#' + s[2:])
        elif LABEL.match(body):
            out.append('#%-11s ; offset 0x%04x' % (body, pc))
        elif body.startswith('.'):
            n = data_size(body)
            first = True
            for k in range(pc, pc + n, 16):
                hx = ' '.join('%02x' % b for b in code[k:min(k + 16, pc + n)])
                out.append('%-47s ; %04x: %s' % (hx, k, line.strip() if first else ''))
                first = False
            pc += n
        else:
            w = code[pc:pc + 4]
            ops = [o.strip() for o in body.split(None, 1)[1].split(',')] if ' ' in body else []
            refs = [o for o in ops if o in labels]
            to = ' (-> %04x)' % labels[refs[0]] if refs else ''
            out.append('%s   ; %04x: %s%s' % (' '.join('%02x' % b for b in w), pc, line.rstrip(), to))
            pc += 4
    assert pc == len(code), (pc, len(code))
    return '\n'.join(out) + '\n'

if __name__ == '__main__':
    if sys.argv[1] == '--bytes':
        sys.stdout.buffer.write(text_bytes(sys.argv[2]))
    else:
        sys.stdout.write(listing(sys.argv[1]))
