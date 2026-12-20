#!/usr/bin/env python3
"""Development aid (NOT part of the bootstrap chain).

Writes the annotated hexadecimal source of seed0 from the assembly sources:

  macos-arm64:
    stage0/macos-arm64/loader.hex      Mach-O header and loader (loader.s)
    stage0/arm64/kernel.hex            kernel (kernel.s)
    stage0/macos-arm64/sig.hex         ad-hoc code signature of seed0

  linux-x86_64:
    stage0/linux-x86_64/loader.hex     ELF64 header and loader (loader.s)
    stage0/x86_64/kernel.hex           kernel (kernel.s)

  windows-x86_64:
    stage0/windows-x86_64/loader.hex   PE32+ header, imports and loader (loader.s)
    stage0/x86_64/kernel.hex           kernel (kernel.s)

The chain itself only runs `sed`, `xxd -r -p` and `dd` on these files (see
bootstrap.sh). This script documents how every byte was chosen and lets
anyone regenerate and diff them.

usage: mkseed.py [--target macos-arm64|linux-x86_64|windows-x86_64] [OUTDIR]
"""
import hashlib, os, platform, struct, sys
sys.path.insert(0, os.path.dirname(__file__))
import asmlisting

HERE = os.path.dirname(os.path.abspath(__file__))

def write_hex(path, title, rows):
    with open(path, 'w') as fp:
        fp.write(title)
        for b, c in rows:
            if b is None:
                fp.write('\n# ---- %s\n' % c)
                continue
            if not b:                   # a label or a comment of the .s
                fp.write(('#%s\n' % c).rstrip() + '\n')
                continue
            for k in range(0, len(b), 16):
                chunk = b[k:k + 16]
                fp.write('%-48s' % ' '.join('%02x' % x for x in chunk))
                fp.write(' # %s\n' % c if k == 0 else '\n')

def listing_rows(path, arch):
    out = []
    for line in asmlisting.listing(path, arch).splitlines():
        if line and line[0] in '0123456789abcdef':
            hx, c = line.split(';', 1)
            out.append((bytes.fromhex(hx), c.strip()))
        elif line.startswith('#'):
            out.append((b'', line[1:].rstrip()))
        elif not line and out and out[-1][0] != b'':
            out.append((b'', ''))
    return out

def build_macos_arm64(out):
    S0 = os.path.join(HERE, '..', 'stage0', 'macos-arm64')
    CPU = os.path.join(HERE, '..', 'stage0', 'arm64')
    PAGE = 0x4000
    BASE = 0x100000000
    CODE_OFF = 0x300
    SIG_SIZE = 256

    rows = []
    def f(fmt, val, comment): rows.append((struct.pack(fmt, val), comment))
    def u32(v, c): f('<I', v, c)
    def u64(v, c): f('<Q', v, c)
    def name(s, n, c): rows.append((s.encode().ljust(n, b'\0'), c))
    def section(title): rows.append((None, title))

    loader = asmlisting.text_bytes(os.path.join(S0, 'loader.s'), 'arm64')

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
    u64(BASE + CODE_OFF, '  addr'); u64(PAGE - CODE_OFF, '  size: the rest of the page')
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
    header = b''.join(b for b, _ in rows if b is not None)
    assert len(header) == CODE_OFF

    def signature(image):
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
        return sig, sigb

    write_hex(os.path.join(S0, 'loader.hex'), '''# loader.hex -- the Mach-O header and the loader of seed0, the bootstrap seed.
#
# Build (bootstrap.sh):
#     sed 's/[#;].*//' loader.hex ../arm64/kernel.hex | xxd -r -p | dd bs=16384 conv=sync
# then append sig.hex the same way. Every byte is explained by the
# comment next to it. The code is listed instruction by instruction with its
# offset and assembly, with the labels and comments of loader.s; a branch
# also shows the offset it goes to.
''', rows + [(None, '__TEXT,__text at file offset 0x300: the loader and the host functions (loader.s); offsets are from 0x300')]
          + listing_rows(os.path.join(S0, 'loader.s'), 'arm64'))

    src = os.path.join(CPU, 'kernel.s')
    code = asmlisting.text_bytes(src, 'arm64')
    write_hex(os.path.join(CPU, 'kernel.hex'), '''# kernel.hex -- the stage0 kernel of seed0 for aarch64, from kernel.s. The loader
# (stage0/<os>/loader.hex) comes before it in seed0 and jumps to its first
# byte. The code is listed instruction by instruction with its offset (from
# the start of the kernel) and assembly, with the labels and comments of
# kernel.s; a branch also shows the offset it goes to.
''', listing_rows(src, 'arm64'))
    image = bytearray(header + loader + code)
    assert len(image) <= PAGE
    image += b'\0' * (PAGE - len(image))
    sig, sigb = signature(image)
    write_hex(os.path.join(S0, 'sig.hex'), '''# sig.hex -- the ad-hoc code signature of seed0, at file offset 0x4000.
#
# It only holds SHA-256 hashes of the four 4096-byte pages that precede it,
# so that the kernel agrees to run seed0. Each hash can be checked with the
# command shown next to it.
''', sig)
    if out:
        with open(os.path.join(out, 'seed0'), 'wb') as fp:
            fp.write(bytes(image) + sigb + b'\0' * (SIG_SIZE - len(sigb)))
    print('macos-arm64 seed0: %d loader + %d kernel code bytes, signature %d bytes' % (len(loader), len(code), len(sigb)))

def build_linux_x86_64(out):
    S0 = os.path.join(HERE, '..', 'stage0', 'linux-x86_64')
    CPU = os.path.join(HERE, '..', 'stage0', 'x86_64')
    PAGE = 0x1000
    BASE = 0x400000
    CODE_OFF = 64 + 56  # Elf64_Ehdr (64) + Elf64_Phdr (56) = 0x78

    rows = []
    def f(fmt, val, comment): rows.append((struct.pack(fmt, val), comment))
    def u16(v, c): f('<H', v, c)
    def u32(v, c): f('<I', v, c)
    def u64(v, c): f('<Q', v, c)
    def section(title): rows.append((None, title))

    loader = asmlisting.text_bytes(os.path.join(S0, 'loader.s'), 'x86_64')

    section('Elf64_Ehdr (64 bytes)')
    rows.append((b'\x7fELF\x02\x01\x01\x00' + b'\x00' * 8, 'e_ident: ELF64 little-endian'))
    u16(2, 'e_type ET_EXEC')
    u16(62, 'e_machine EM_X86_64')
    u32(1, 'e_version EV_CURRENT')
    u64(BASE + CODE_OFF, 'e_entry 0x400078 (right after the headers)')
    u64(64, 'e_phoff 64')
    u64(0, 'e_shoff 0')
    u32(0, 'e_flags 0')
    u16(64, 'e_ehsize 64')
    u16(56, 'e_phentsize 56')
    u16(1, 'e_phnum 1')
    u16(0, 'e_shentsize 0')
    u16(0, 'e_shnum 0')
    u16(0, 'e_shstrndx 0')

    section('Elf64_Phdr (56 bytes): PT_LOAD file bytes 0..0x1000 mapped read+execute')
    u32(1, 'p_type PT_LOAD')
    u32(5, 'p_flags PF_R|PF_X')
    u64(0, 'p_offset 0')
    u64(BASE, 'p_vaddr 0x400000')
    u64(BASE, 'p_paddr 0x400000')
    u64(PAGE, 'p_filesz 4096')
    u64(PAGE, 'p_memsz 4096')
    u64(PAGE, 'p_align 4096')

    header = b''.join(b for b, _ in rows if b is not None)
    assert len(header) == CODE_OFF, len(header)

    write_hex(os.path.join(S0, 'loader.hex'), '''# loader.hex -- the ELF64 header and the loader of seed0 on Linux x86_64.
#
# Build (bootstrap.sh):
#     sed 's/[#;].*//' loader.hex ../x86_64/kernel.hex | xxd -r -p | dd bs=4096 conv=sync
# Every byte is explained by the comment next to it. The code is listed
# instruction by instruction with its offset and assembly, with the labels
# and comments of loader.s; a branch also shows the offset it goes to.
''', rows + [(None, 'code at file offset 0x78: the loader and the host functions (loader.s); offsets are from 0x78')]
          + listing_rows(os.path.join(S0, 'loader.s'), 'x86_64'))

    src = os.path.join(CPU, 'kernel.s')
    code = asmlisting.text_bytes(src, 'x86_64')
    write_hex(os.path.join(CPU, 'kernel.hex'), '''# kernel.hex -- the stage0 kernel of seed0 for x86_64, from kernel.s. The loader
# (stage0/<os>/loader.hex) comes before it in seed0 and jumps to its first
# byte. The code is listed instruction by instruction with its offset (from
# the start of the kernel) and assembly, with the labels and comments of
# kernel.s; a branch also shows the offset it goes to.
''', listing_rows(src, 'x86_64'))
    image = bytearray(header + loader + code)
    assert len(image) <= PAGE, len(image)
    image += b'\0' * (PAGE - len(image))
    if out:
        p = os.path.join(out, 'seed0')
        with open(p, 'wb') as fp:
            fp.write(bytes(image))
        os.chmod(p, 0o755)
    print('linux-x86_64 seed0: %d header + %d loader + %d kernel = %d bytes (padded to %d)' % (
        len(header), len(loader), len(code), len(header) + len(loader) + len(code), PAGE))

def build_windows_x86_64(out):
    S0 = os.path.join(HERE, '..', 'stage0', 'windows-x86_64')
    CPU = os.path.join(HERE, '..', 'stage0', 'x86_64')
    PAGE = 0x1000
    FILE_ALIGN = 0x200
    BASE = 0x140000000
    TEXT_RVA = 0x1000
    IMP_SIZE = 0x180
    ENTRY_RVA = TEXT_RVA + IMP_SIZE   # 0x1180
    RAW_SIZE = PAGE - FILE_ALIGN      # 0xE00 -> total file = 4096 bytes

    IMPORTS = [
        'ExitProcess',
        'GetStdHandle',
        'ReadFile',
        'WriteFile',
        'CreateFileA',
        'CloseHandle',
        'VirtualAlloc',
        'GetCommandLineA',
    ]
    ILT_RVA = TEXT_RVA + 40                           # 0x1028
    IAT_RVA = ILT_RVA + (len(IMPORTS) + 1) * 8        # 0x1070
    DLL_RVA = IAT_RVA + (len(IMPORTS) + 1) * 8        # 0x10B8
    dll_bytes = b'KERNEL32.dll\0'
    if len(dll_bytes) % 2:
        dll_bytes += b'\0'
    hn_rvas = []
    hn_chunks = []
    cur_rva = DLL_RVA + len(dll_bytes)
    for fn in IMPORTS:
        hn_rvas.append(cur_rva)
        entry = b'\0\0' + fn.encode() + b'\0'
        if len(entry) % 2:
            entry += b'\0'
        hn_chunks.append((entry, 'Hint/Name: %s' % fn))
        cur_rva += len(entry)
    assert cur_rva - TEXT_RVA <= IMP_SIZE, cur_rva - TEXT_RVA

    rows = []
    def f(fmt, val, comment): rows.append((struct.pack(fmt, val), comment))
    def u16(v, c): f('<H', v, c)
    def u32(v, c): f('<I', v, c)
    def u64(v, c): f('<Q', v, c)
    def section(title): rows.append((None, title))

    loader = asmlisting.text_bytes(os.path.join(S0, 'loader.s'), 'x86_64')

    section('DOS header (64 bytes)')
    rows.append((b'MZ' + b'\0' * 58, 'e_magic "MZ" + zeroed DOS stub'))
    u32(0x40, 'e_lfanew 0x40 (PE header offset)')

    section('PE signature + COFF File Header (24 bytes)')
    rows.append((b'PE\0\0', 'PE signature'))
    u16(0x8664, 'Machine IMAGE_FILE_MACHINE_AMD64')
    u16(1, 'NumberOfSections 1 (.text)')
    u32(0, 'TimeDateStamp')
    u32(0, 'PointerToSymbolTable')
    u32(0, 'NumberOfSymbols')
    u16(0xF0, 'SizeOfOptionalHeader 240 (PE32+)')
    u16(0x0022, 'Characteristics EXECUTABLE_IMAGE|LARGE_ADDRESS_AWARE')

    section('PE32+ Optional Header (240 bytes)')
    u16(0x020B, 'Magic PE32+')
    rows.append((b'\0\0', 'Major/MinorLinkerVersion'))
    u32(RAW_SIZE, 'SizeOfCode')
    u32(0, 'SizeOfInitializedData')
    u32(0, 'SizeOfUninitializedData')
    u32(ENTRY_RVA, 'AddressOfEntryPoint 0x1180 (_start)')
    u32(TEXT_RVA, 'BaseOfCode 0x1000')
    u64(BASE, 'ImageBase 0x140000000')
    u32(PAGE, 'SectionAlignment 4096')
    u32(FILE_ALIGN, 'FileAlignment 512')
    u16(6, 'MajorOperatingSystemVersion'); u16(0, 'MinorOperatingSystemVersion')
    u16(0, 'MajorImageVersion'); u16(0, 'MinorImageVersion')
    u16(6, 'MajorSubsystemVersion'); u16(0, 'MinorSubsystemVersion')
    u32(0, 'Win32VersionValue')
    u32(0x2000, 'SizeOfImage 8192 (headers + .text)')
    u32(FILE_ALIGN, 'SizeOfHeaders 512')
    u32(0, 'CheckSum')
    u16(3, 'Subsystem IMAGE_SUBSYSTEM_WINDOWS_CUI (console)')
    u16(0, 'DllCharacteristics')
    u64(0x1000000, 'SizeOfStackReserve 16 MiB')
    u64(0x100000, 'SizeOfStackCommit 1 MiB')
    u64(0x100000, 'SizeOfHeapReserve 1 MiB')
    u64(0x1000, 'SizeOfHeapCommit 4 KiB')
    u32(0, 'LoaderFlags')
    u32(16, 'NumberOfRvaAndSizes 16')
    # 16 DataDirectory entries (128 bytes): [1] Import Table, [12] IAT
    for i in range(16):
        if i == 1:
            u32(TEXT_RVA, 'DataDirectory[1] Import Table RVA 0x1000')
            u32(40, 'DataDirectory[1] Import Table Size 40')
        elif i == 12:
            u32(IAT_RVA, 'DataDirectory[12] IAT RVA 0x1070')
            u32((len(IMPORTS) + 1) * 8, 'DataDirectory[12] IAT Size 72')
        else:
            rows.append((b'\0' * 8, 'DataDirectory[%d] (unused)' % i))

    section('Section Header: .text (40 bytes)')
    rows.append((b'.text\0\0\0', 'Name ".text"'))
    u32(RAW_SIZE, 'VirtualSize 0xE00')
    u32(TEXT_RVA, 'VirtualAddress 0x1000')
    u32(RAW_SIZE, 'SizeOfRawData 0xE00')
    u32(FILE_ALIGN, 'PointerToRawData 0x200')
    u32(0, 'PointerToRelocations')
    u32(0, 'PointerToLinenumbers')
    u16(0, 'NumberOfRelocations'); u16(0, 'NumberOfLinenumbers')
    u32(0xE0000020, 'Characteristics CNT_CODE|MEM_EXECUTE|MEM_READ|MEM_WRITE')

    hdr_len = sum(len(b) for b, _ in rows if b is not None)
    assert hdr_len == 0x170, hdr_len
    rows.append((b'\0' * (FILE_ALIGN - hdr_len), 'pad PE headers to 0x200'))

    section('Import Directory at RVA 0x1000 (file offset 0x200)')
    u32(ILT_RVA, 'OriginalFirstThunk (ILT RVA 0x1028)')
    u32(0, 'TimeDateStamp')
    u32(0, 'ForwarderChain')
    u32(DLL_RVA, 'Name ("KERNEL32.dll" RVA 0x10B8)')
    u32(IAT_RVA, 'FirstThunk (IAT RVA 0x1070)')
    rows.append((b'\0' * 20, 'null terminator IMAGE_IMPORT_DESCRIPTOR'))

    section('Import Lookup Table (ILT) at RVA 0x1028')
    for fn, rva in zip(IMPORTS, hn_rvas):
        u64(rva, 'ILT: %s (RVA 0x%x)' % (fn, rva))
    u64(0, 'ILT terminator')

    section('Import Address Table (IAT) at RVA 0x1070 (patched by Windows loader)')
    for fn, rva in zip(IMPORTS, hn_rvas):
        u64(rva, 'IAT: %s (RVA 0x%x)' % (fn, rva))
    u64(0, 'IAT terminator')

    section('DLL name + Hint/Name table at RVA 0x10B8')
    rows.append((dll_bytes, '"KERNEL32.dll"'))
    for entry, c in hn_chunks:
        rows.append((entry, c))
    imp_pad = IMP_SIZE - (cur_rva - TEXT_RVA)
    if imp_pad:
        rows.append((b'\0' * imp_pad, 'pad import block to RVA 0x1180'))

    header = b''.join(b for b, _ in rows if b is not None)
    assert len(header) == FILE_ALIGN + IMP_SIZE, len(header)

    write_hex(os.path.join(S0, 'loader.hex'), '''# loader.hex -- the PE32+ header, KERNEL32.dll imports, and loader of seed0.exe
# on Windows x86_64.
#
# Build (bootstrap.sh):
#     sed 's/[#;].*//' loader.hex ../x86_64/kernel.hex | xxd -r -p | dd bs=4096 conv=sync
# Every byte is explained by the comment next to it. The code is listed
# instruction by instruction with its offset and assembly, with the labels
# and comments of loader.s; a branch also shows the offset it goes to.
''', rows + [(None, 'code at file offset 0x380 (RVA 0x1180): the loader and host functions (loader.s)')]
          + listing_rows(os.path.join(S0, 'loader.s'), 'x86_64'))

    src = os.path.join(CPU, 'kernel.s')
    code = asmlisting.text_bytes(src, 'x86_64')
    image = bytearray(header + loader + code)
    assert len(image) <= PAGE, len(image)
    image += b'\0' * (PAGE - len(image))
    if out:
        p = os.path.join(out, 'seed0.exe')
        with open(p, 'wb') as fp:
            fp.write(bytes(image))
    print('windows-x86_64 seed0.exe: %d header+imports + %d loader + %d kernel = %d bytes (padded to %d)' % (
        len(header), len(loader), len(code), len(header) + len(loader) + len(code), PAGE))

if __name__ == '__main__':
    args = sys.argv[1:]
    target = None
    if len(args) >= 2 and args[0] == '--target':
        target = args[1]
        args = args[2:]
    if target is None:
        sysname = platform.system()
        mach = platform.machine()
        if sysname == 'Darwin' and mach == 'arm64':
            target = 'macos-arm64'
        elif sysname == 'Linux' and mach in ('x86_64', 'AMD64'):
            target = 'linux-x86_64'
        else:
            raise SystemExit('unknown target %s/%s; pass --target' % (sysname, mach))
    out = args[0] if args else None
    if target == 'macos-arm64':
        build_macos_arm64(out)
    elif target == 'linux-x86_64':
        build_linux_x86_64(out)
    elif target == 'windows-x86_64':
        build_windows_x86_64(out)
    else:
        raise SystemExit('unknown target: ' + target)
