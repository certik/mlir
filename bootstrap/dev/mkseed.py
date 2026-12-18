#!/usr/bin/env python3
"""Development aid (NOT part of the bootstrap chain).

Writes stage0/seed0.hex and stage0/seed0-sig.hex: the annotated hexadecimal
source of the only Mach-O executable of the bootstrap. The chain itself only
runs `sed` and `xxd -r -p` on these files (see bootstrap.sh). This script
documents how every byte was chosen and lets anyone regenerate and diff them.

File layout of seed0 (16384 + 256 bytes):
  0x0000  mach_header_64 + load commands
  0x0300  __TEXT,__text : the loader (seed0.s)
  ....    zero padding up to 0x4000 (done by `dd conv=sync` in bootstrap.sh)
  0x4000  __LINKEDIT    : the ad-hoc code signature (seed0-sig.hex)
macOS on Apple silicon only runs this if: it is code signed (ad-hoc is
enough), loaded by dyld (LC_LOAD_DYLINKER + LC_MAIN + libSystem), PIE, has
a 4 GiB __PAGEZERO, has LC_SYMTAB + LC_DYSYMTAB, and every segment starts at
a 16 KiB aligned file offset.
"""
import hashlib, os, struct, sys
sys.path.insert(0, os.path.dirname(__file__))
import asmlisting

HERE = os.path.dirname(os.path.abspath(__file__))
S0 = os.path.join(HERE, '..', 'stage0', 'macos-arm64')
PAGE = 0x4000
BASE = 0x100000000
CODE_OFF = 0x300

rows = []   # (bytes, comment)
def f(fmt, val, comment):
    rows.append((struct.pack(fmt, val), comment))
def u32(v, c): f('<I', v, c)
def u64(v, c): f('<Q', v, c)
def name(s, n, c): rows.append((s.encode().ljust(n, b'\0'), c))
def section(title): rows.append((None, title))

code = asmlisting.text_bytes(os.path.join(S0, 'seed0.s'))
code_len = len(code)
SIG_SIZE = 256  # SuperBlob(12) + index(8) + CodeDirectory(88 + 6 + 4*32) = 242, padded

section('mach_header_64')
u32(0xfeedfacf, 'magic MH_MAGIC_64')
u32(0x0100000c, 'cputype CPU_TYPE_ARM64')
u32(0, 'cpusubtype ARM64_ALL')
u32(2, 'filetype MH_EXECUTE')
u32(9, 'ncmds')
u32(0x210, 'sizeofcmds (72 + 152 + 72 + 24 + 80 + 32 + 24 + 56 + 16)')
u32(0x200085, 'flags MH_NOUNDEFS|MH_DYLDLINK|MH_TWOLEVEL|MH_PIE')
u32(0, 'reserved')

section('LC_SEGMENT_64 __PAGEZERO: 4 GiB of inaccessible memory at address 0')
u32(0x19, 'cmd LC_SEGMENT_64'); u32(72, 'cmdsize')
name('__PAGEZERO', 16, 'segname')
u64(0, 'vmaddr'); u64(BASE, 'vmsize 4 GiB'); u64(0, 'fileoff'); u64(0, 'filesize')
u32(0, 'maxprot'); u32(0, 'initprot'); u32(0, 'nsects'); u32(0, 'flags')

section('LC_SEGMENT_64 __TEXT: file bytes 0..0x4000 mapped read+execute')
u32(0x19, 'cmd LC_SEGMENT_64'); u32(152, 'cmdsize (72 + 1 section)')
name('__TEXT', 16, 'segname')
u64(BASE, 'vmaddr'); u64(PAGE, 'vmsize'); u64(0, 'fileoff'); u64(PAGE, 'filesize')
u32(5, 'maxprot r-x'); u32(5, 'initprot r-x'); u32(1, 'nsects'); u32(0, 'flags')
name('__text', 16, '  sectname'); name('__TEXT', 16, '  segname')
u64(BASE + CODE_OFF, '  addr'); u64(code_len, '  size')
u32(CODE_OFF, '  offset'); u32(2, '  align 2^2'); u32(0, '  reloff'); u32(0, '  nreloc')
u32(0x80000400, '  flags S_ATTR_PURE_INSTRUCTIONS|S_ATTR_SOME_INSTRUCTIONS')
u32(0, '  reserved1'); u32(0, '  reserved2'); u32(0, '  reserved3')

section('LC_SEGMENT_64 __LINKEDIT: holds the code signature')
u32(0x19, 'cmd LC_SEGMENT_64'); u32(72, 'cmdsize')
name('__LINKEDIT', 16, 'segname')
u64(BASE + PAGE, 'vmaddr'); u64(PAGE, 'vmsize'); u64(PAGE, 'fileoff'); u64(SIG_SIZE, 'filesize')
u32(1, 'maxprot r--'); u32(1, 'initprot r--'); u32(0, 'nsects'); u32(0, 'flags')

section('LC_SYMTAB (empty, required by dyld)')
u32(0x2, 'cmd LC_SYMTAB'); u32(24, 'cmdsize')
u32(0, 'symoff'); u32(0, 'nsyms'); u32(0, 'stroff'); u32(0, 'strsize')

section('LC_DYSYMTAB (empty, required by dyld)')
u32(0xb, 'cmd LC_DYSYMTAB'); u32(80, 'cmdsize')
rows.append((b'\0' * 72, '18 zero fields'))

section('LC_LOAD_DYLINKER /usr/lib/dyld')
u32(0xe, 'cmd LC_LOAD_DYLINKER'); u32(32, 'cmdsize'); u32(12, 'name offset')
name('/usr/lib/dyld', 20, '"/usr/lib/dyld"')

section('LC_MAIN: dyld calls file offset 0x300 like main(argc, argv)')
u32(0x80000028, 'cmd LC_MAIN'); u32(24, 'cmdsize')
u64(CODE_OFF, 'entryoff'); u64(0, 'stacksize (default)')

section('LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib (dyld insists on it; nothing is imported)')
u32(0xc, 'cmd LC_LOAD_DYLIB'); u32(56, 'cmdsize'); u32(24, 'name offset')
u32(2, 'timestamp'); u32(0x10000, 'current_version'); u32(0x10000, 'compatibility_version')
name('/usr/lib/libSystem.B.dylib', 32, '"/usr/lib/libSystem.B.dylib"')

section('LC_CODE_SIGNATURE: the signature is at file offset 0x4000')
u32(0x1d, 'cmd LC_CODE_SIGNATURE'); u32(16, 'cmdsize'); u32(PAGE, 'dataoff'); u32(SIG_SIZE, 'datasize')

hdr = b''.join(b for b, _ in rows if b is not None)
assert len(hdr) == 32 + 0x210, hex(len(hdr))
rows.append((b'\0' * (CODE_OFF - len(hdr)), 'zero padding up to the code at 0x300'))
image = bytearray(b''.join(b for b, _ in rows if b is not None))
assert len(image) == CODE_OFF
image += code
image += b'\0' * (PAGE - len(image))

# ---- the code signature --------------------------------------------------
be = lambda fmt, *v: struct.pack('>' + fmt, *v)
ident = b'seed0\0'
nslots = PAGE // 4096
hash_off = 88 + len(ident)
cd_len = hash_off + 32 * nslots
hashes = [hashlib.sha256(bytes(image[i * 4096:(i + 1) * 4096])).digest() for i in range(nslots)]
sig = []
def s(b, c): sig.append((b, c))
s(be('I', 0xfade0cc0), 'SuperBlob magic CSMAGIC_EMBEDDED_SIGNATURE (big endian from here on)')
s(be('I', 12 + 8 + cd_len), 'SuperBlob length')
s(be('I', 1), 'count: 1 blob')
s(be('II', 0, 20), 'index[0]: type CSSLOT_CODEDIRECTORY, offset 20')
s(be('I', 0xfade0c02), '  CodeDirectory magic')
s(be('I', cd_len), '  length')
s(be('I', 0x20400), '  version')
s(be('I', 0x2), '  flags CS_ADHOC')
s(be('I', hash_off), '  hashOffset')
s(be('I', 88), '  identOffset')
s(be('I', 0), '  nSpecialSlots')
s(be('I', nslots), '  nCodeSlots: 4 pages of 4096 bytes')
s(be('I', PAGE), '  codeLimit: everything before the signature')
s(bytes([32, 2, 0, 12]), '  hashSize 32, hashType SHA-256, platform 0, pageSize 2^12')
s(be('IIII', 0, 0, 0, 0), '  spare2, scatterOffset, teamOffset, spare3')
s(be('Q', 0), '  codeLimit64')
s(be('QQQ', 0, PAGE, 1), '  execSegBase 0, execSegLimit 0x4000, execSegFlags CS_EXECSEG_MAIN_BINARY')
s(ident, '  identifier "seed0"')
for i, h in enumerate(hashes):
    s(h, '  SHA-256 of file bytes 0x%04x..0x%04x: check with\n#     head -c %d seed0 | tail -c 4096 | shasum -a 256' % (i * 4096, (i + 1) * 4096, (i + 1) * 4096))
sigb = b''.join(b for b, _ in sig)
assert len(sigb) <= SIG_SIZE
s(b'\0' * (SIG_SIZE - len(sigb)), 'zero padding')

def write(path, title, rows):
    with open(path, 'w') as fp:
        fp.write(title)
        for b, c in rows:
            if b is None:
                fp.write('\n# ---- %s\n' % c)
                continue
            if not b:                   # a label or a comment of seed0.s
                fp.write(('#%s\n' % c).rstrip() + '\n')
                continue
            for k in range(0, len(b), 16):
                chunk = b[k:k + 16]
                fp.write('%-48s' % ' '.join('%02x' % x for x in chunk))
                fp.write(' # %s\n' % c if k == 0 else '\n')

seed_title = '''# seed0.hex -- the Mach-O header and code of seed0, the bootstrap seed.
#
# Build (bootstrap.sh):  sed 's/[#;].*//' seed0.hex | xxd -r -p | dd bs=16384 conv=sync
# i.e. these bytes, zero padded to 16384 bytes, followed by seed0-sig.hex.
# Every byte is explained by the comment next to it. The code is listed
# instruction by instruction with its offset and assembly, with the labels
# and comments of seed0.s; a branch also shows the offset it goes to.
'''
code_rows = [(None, '__TEXT,__text at file offset 0x300: the loader, the host functions and the T interpreter (seed0.s); offsets are from 0x300')]
for line in asmlisting.listing(os.path.join(S0, 'seed0.s')).splitlines():
    if line and line[0] in '0123456789abcdef':
        hx, c = line.split(';', 1)
        code_rows.append((bytes.fromhex(hx), c.strip()))
    elif line.startswith('#'):
        code_rows.append((b'', line[1:].rstrip()))
    elif not line and code_rows[-1][0] != b'':
        code_rows.append((b'', ''))
write(os.path.join(S0, 'seed0.hex'), seed_title, rows + code_rows)
write(os.path.join(S0, 'seed0-sig.hex'), '''# seed0-sig.hex -- the ad-hoc code signature of seed0, at file offset 0x4000.
#
# It only holds SHA-256 hashes of the four 4096-byte pages that precede it,
# so that the kernel agrees to run seed0. Each hash can be checked with the
# command shown next to it. (Pages 1-3 are all zeros.)
''', sig)
if len(sys.argv) > 1:   # optionally write the expected seed0 for comparison
    with open(sys.argv[1], 'wb') as fp:
        fp.write(bytes(image) + sigb + b'\0' * (SIG_SIZE - len(sigb)))
print('seed0: %d code bytes, signature %d bytes' % (code_len, len(sigb)))
