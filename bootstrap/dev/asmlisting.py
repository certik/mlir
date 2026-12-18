#!/usr/bin/env python3
"""Development aid (NOT part of the bootstrap chain).

Assemble an aarch64 or x86_64 .s file and print an annotated listing in which
every instruction of the source appears as its machine code bytes, its offset
and the source line as a comment; a branch also shows the offset it goes to.
dev/mkseed.py uses it for the hex files of seed0, so anyone can re-run it to
check that the committed hex matches the .s files, using an assembler
independent from the bootstrap.

usage: asmlisting.py [--arch arm64|x86_64] FILE.s         -> listing on stdout
       asmlisting.py [--arch arm64|x86_64] --bytes FILE.s -> raw machine code on stdout
"""
import ast, os, re, struct, subprocess, sys, tempfile

def detect_arch(path, arch=None):
    if arch:
        return arch
    p = os.path.abspath(path)
    if 'x86_64' in p or 'x64' in p:
        return 'x86_64'
    return 'arm64'

def elf_text_bytes(data):
    assert data[:4] == b'\x7fELF' and data[4] == 2, 'not ELF64'
    e_shoff = struct.unpack_from('<Q', data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHH', data, 58)
    shstr_off = struct.unpack_from('<Q', data, e_shoff + e_shstrndx * e_shentsize + 24)[0]
    text = None
    for i in range(e_shnum):
        s = e_shoff + i * e_shentsize
        sh_name, sh_type = struct.unpack_from('<II', data, s)
        sh_offset, sh_size = struct.unpack_from('<QQ', data, s + 24)
        end = data.index(b'\0', shstr_off + sh_name)
        name = data[shstr_off + sh_name:end]
        if name == b'.text':
            text = data[sh_offset:sh_offset + sh_size]
        elif name in (b'.rela.text', b'.rel.text') and sh_size != 0:
            raise AssertionError('unexpected relocations in .text')
    if text is None:
        raise SystemExit('no .text')
    return text

def text_bytes(path, arch=None):
    arch = detect_arch(path, arch)
    with tempfile.TemporaryDirectory() as d:
        obj = os.path.join(d, 'a.o')
        if arch == 'x86_64':
            subprocess.run(['as', '--64', path, '-o', obj], check=True)
            return elf_text_bytes(open(obj, 'rb').read())
        cc = os.environ.get('CC', 'clang')
        if sys.platform == 'darwin':
            subprocess.run([cc, '-c', '-arch', 'arm64', path, '-o', obj], check=True)
        else:
            subprocess.run([cc, '--target=arm64-apple-darwin', '-c', path, '-o', obj], check=True)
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

def listing_x86_64(path):
    """Variable-length x86_64 listing using GNU as -al for per-line offsets and ELF .text for final bytes."""
    with tempfile.TemporaryDirectory() as d:
        obj = os.path.join(d, 'a.o')
        res = subprocess.run(['as', '--64', '-al', '-o', obj, path], capture_output=True, text=True, check=True)
        code = elf_text_bytes(open(obj, 'rb').read())
    # Parse line -> start_off from GAS listing; byte count is delta to next emitting line.
    line_off = {}  # 1-based lineno -> start_off
    for raw in res.stdout.splitlines():
        m = re.match(r'^\s*(\d+)\s+([0-9A-Fa-f]{4})\s+([0-9A-Fa-f]+)\b', raw)
        if m:
            ln = int(m.group(1))
            if ln not in line_off:
                line_off[ln] = int(m.group(2), 16)
    emit_lines = sorted(line_off.keys())
    line_spans = {}
    for i, ln in enumerate(emit_lines):
        off = line_off[ln]
        end = line_off[emit_lines[i + 1]] if i + 1 < len(emit_lines) else len(code)
        line_spans[ln] = (off, end - off)
    lines = open(path).read().splitlines()
    labels, pc = {}, 0
    for idx, line in enumerate(lines, 1):
        if idx in line_spans:
            pc = line_spans[idx][0]
        body = line.split('#')[0].strip()
        m = LABEL.match(body)
        if m:
            labels[m.group(1)] = pc
        if idx in line_spans:
            pc = line_spans[idx][0] + line_spans[idx][1]
    out, pc = [], 0
    for idx, line in enumerate(lines, 1):
        s = line.strip()
        body = s.split('#')[0].strip()
        if not s:
            out.append('')
        elif s.startswith('#'):
            out.append(s)
        elif LABEL.match(body):
            out.append('#%-11s ; offset 0x%04x' % (body, pc))
        elif idx not in line_spans:
            if body.startswith('.'):
                out.append('# ' + s)
        else:
            off, nb = line_spans[idx]
            assert off == pc, (idx, off, pc, line)
            if body.startswith('.'):
                first = True
                for k in range(pc, pc + nb, 16):
                    hx = ' '.join('%02x' % b for b in code[k:min(k + 16, pc + nb)])
                    out.append('%-47s ; %04x: %s' % (hx, k, line.strip() if first else ''))
                    first = False
            else:
                w = code[pc:pc + nb]
                ops = [o.strip() for o in re.split(r'[,\s+\-\[\]]+', body.split(None, 1)[1])] if ' ' in body else []
                refs = [o for o in ops if o in labels]
                to = ' (-> %04x)' % labels[refs[0]] if refs else ''
                out.append('%-23s ; %04x: %s%s' % (' '.join('%02x' % b for b in w), pc, line.rstrip(), to))
            pc += nb
    assert pc == len(code), (pc, len(code))
    return '\n'.join(out) + '\n'

def listing(path, arch=None):
    """Plain listing: fixed offsets; a branch shows the offset it goes to."""
    arch = detect_arch(path, arch)
    if arch == 'x86_64':
        return listing_x86_64(path)
    code = text_bytes(path, arch)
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
    args = sys.argv[1:]
    arch = None
    if len(args) >= 2 and args[0] == '--arch':
        arch = args[1]
        args = args[2:]
    if args[0] == '--bytes':
        sys.stdout.buffer.write(text_bytes(args[1], arch))
    else:
        sys.stdout.write(listing(args[0], arch))
