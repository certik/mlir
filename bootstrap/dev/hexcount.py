#!/usr/bin/env python3
"""Development aid: count what a listing (dev/asmlisting.py) makes a reader check:
instructions, data words (in .word/.ascii lines) and the lines of the file."""
import re, sys
for path in sys.argv[1:]:
    ins = dat = pad = 0
    for line in open(path):
        code, _, src = line.partition(';')
        m = re.match(r'\s*[0-9a-f]{4}:\s*(.*)', src)
        if not m or not code.strip() or code.lstrip().startswith((':', '#')):
            continue
        if m.group(1).startswith('.') or not m.group(1):
            dat += len(code.split('>')[0].split())
        elif 'padding' in m.group(1):
            pad += 1
        else:
            ins += 1
    print('%-28s %4d instructions %4d padding nops %5d data bytes %5d lines' % (path, ins, pad, dat, sum(1 for _ in open(path))))
