#!/bin/sh
# Development aid: build cc1 with the host C compiler (clang).
set -e
D=$(cd "$(dirname "$0")/.." && pwd)
if [ $# -ge 1 ]; then
    case "$1" in
        /*) OUT=$1 ;;
        *)  OUT="$PWD/$1" ;;
    esac
else
    OUT="$D/out/cc1_host"
fi
mkdir -p "$(dirname "$OUT")"
CC=${CC:-clang}
if [ -z "${ARCH:-}" ]; then
    case "$(uname -m)" in
        arm64|aarch64) ARCH=arm64 ;;
        x86_64|AMD64)  ARCH=x64 ;;
        *) printf 'unknown arch %s\n' "$(uname -m)" >&2; exit 1 ;;
    esac
fi
python3 "$D/dev/mkproto.py"
cd "$D/stage2"
cat cc1_defs.c cc1_proto.c cc1_util.c cc1_lex.c cc1_pp.c cc1_type.c cc1_parse.c cc1_gen.c "cc1_$ARCH.c" cc1_main.c > "$OUT.c"
"$CC" -fwrapv -w -g -O1 -o "$OUT" "$OUT.c" "$D/stage1/host_libc.c"
rm "$OUT.c"
