#!/usr/bin/env python3
"""Compile-time (-O0) and runtime (-O2 vs clang/gcc -O3) benchmark runner.

Runs the 5 small C kernels (fib, interp, matmul, qsort, sieve) and 3 corpus
programs (CoreMark, Lua 5.4.7, SQLite 3.46.1) as standalone whole-program
unity TUs linked against corec + corec-stdlib (no glibc).

Supports both:
  - Linux x86-64:  `tinyc --emit=elf` vs `clang`/`gcc -O3 -march=native -static`
  - macOS arm64:   `tinyc --emit=macho --macho-backend=llvm --lowering=native`
                   vs Apple `clang -O3 -march=native` and optional GNU `gcc -O3 -mcpu=native`

Usage:
    # Linux x86-64:
    pixi run build_tinyc_native_opt
    python3 bench/bench_opt.py

    # macOS arm64 (Apple Silicon):
    pixi run -e upstream build_tinyc_release
    python3 bench/bench_opt.py --hw
    python3 bench/bench_opt.py --only coremark,lua,sqlite --runs 5 --hw
    python3 bench/bench_opt.py --gcc /path/to/gcc --only coremark,lua,sqlite --hw
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

from corpus import CORPUS  # noqa: E402
import run as bench_run  # noqa: E402

IS_DARWIN = sys.platform == "darwin"

WORK = ROOT / "bench" / "_work"
UDIR = WORK / ("unity_macos" if IS_DARWIN else "unity")
OUTDIR = WORK / ("opt_bench_macos" if IS_DARWIN else "opt_bench")
COMMON_INC = [f"-I{ROOT / 'corec-stdlib' / 'stdlib'}", f"-I{ROOT / 'corec'}"]

KERNELS = ["fib", "interp", "matmul", "qsort", "sieve"]
NICE_NAMES = {
    "fib": "fib",
    "interp": "interp",
    "matmul": "matmul",
    "qsort": "qsort",
    "sieve": "sieve",
    "coremark": "CoreMark",
    "lua": "Lua 5.4.7",
    "sqlite": "SQLite 3.46.1",
}

MACOS_STDLIB = ["string_impl", "stdlib", "stdio", "printf"]


def find_tool(explicit: str | None, name: str, fallbacks: list[Path]) -> str | None:
    if explicit:
        return explicit
    for cand in fallbacks:
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)
    p = shutil.which(name)
    if p:
        return p
    return None


def is_real_gcc(path: str) -> bool:
    """Reject macOS /usr/bin/gcc shims that actually invoke Apple Clang."""
    try:
        r = subprocess.run([path, "--version"], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=10)
        out = (r.stdout + r.stderr).lower()
        return r.returncode == 0 and "clang" not in out
    except Exception:
        return False


def find_gcc_darwin(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    for name in ("gcc-16", "gcc-15", "gcc-14", "arm64-apple-darwin20.0.0-gcc"):
        p = shutil.which(name)
        if p and is_real_gcc(p):
            return p
    return None


def darwin_sdk_path() -> str:
    return subprocess.check_output(["xcrun", "--show-sdk-path"], text=True, timeout=10).strip()


def rel(path: Path, base: Path) -> str:
    return os.path.relpath(path, base)


def macos_runtime_tail(base: Path, argv: list[str], entry: str) -> str:
    """Emit corec + corec-stdlib + platform_macos and a main() calling platform_init.

    The Mach-O llvm backend's _start invokes main() directly without platform_init
    or dyld argc/argv forwarding, so both tinyc and clang/gcc compile the same TU
    with benchmark argv baked in.
    """
    lines = [
        "#define PLATFORM_SKIP_ENTRY 1",
        "#define COREC_STDLIB_PROVIDES_MEM 1",
        "#define isdigit corec_format_isdigit",
    ]
    for name in ("assert", "exit", "mem", "string", "numconv"):
        lines.append(f'#include "{rel(ROOT / "corec/base" / (name + ".c"), base)}"')
    lines.append(f'#include "{rel(ROOT / "corec/base/format.c", base)}"')
    lines.append("#undef isdigit")
    for name in ("strbuf", "io", "buddy", "arena", "scratch"):
        lines.append(f'#include "{rel(ROOT / "corec/base" / (name + ".c"), base)}"')
    for name in MACOS_STDLIB:
        lines.append(f'#include "{rel(ROOT / "corec-stdlib/stdlib" / (name + ".c"), base)}"')
    lines.append(f'#include "{rel(ROOT / "corec/platform/platform_macos.c", base)}"')
    lines.append(f"int {entry}(int argc, char **argv);")
    lines.append("int main(void) {")
    for i, a in enumerate(argv):
        esc = a.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'    static char a{i}[] = "{esc}";')
    inits = ", ".join(f"a{i}" for i in range(len(argv))) + ", 0"
    lines.append(f"    char *av[] = {{{inits}}};")
    lines.append(f"    platform_init({len(argv)}, av, 0);")
    lines.append("#ifdef BENCH_INIT_GLOBALS")
    lines.append("    BENCH_INIT_GLOBALS();")
    lines.append("#endif")
    lines.append(f"    return {entry}({len(argv)}, av);")
    lines.append("}")
    return "\n".join(lines) + "\n"


def macos_kernel_unity(name: str) -> Path:
    prog = ROOT / "bench" / "programs" / f"{name}.c"
    u = UDIR / f"{name}.c"
    lines = [
        "/* macos bench unity */",
        "#define COREC_STDLIB_PROVIDES_MEM 1",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdarg.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "#define main user_main",
        f'#include "{rel(prog, UDIR)}"',
        "#undef main",
    ]
    body = "\n".join(lines) + "\n"
    tail = macos_runtime_tail(UDIR, ["prog"], "user_main_unused")
    tail = tail.replace("int user_main_unused(int argc, char **argv);\n",
                        "int user_main(void);\n")
    tail = tail.replace("return user_main_unused(1, av);", "return user_main();")
    u.write_text(body + tail)
    return u


def macos_corpus_unity(entry: dict, src: Path) -> Path:
    raw = entry["unity"](src, UDIR, True)
    text = raw.read_text()
    old = '#include "tinyc_rt.c"'
    if old not in text:
        raise SystemExit(f"{raw}: missing {old}")
    argv = ["prog", *entry["argv"](src)]
    text = text.replace(old, macos_runtime_tail(raw.parent, argv, "bench_main"))
    out = UDIR / f"{entry['name']}_u.c"
    out.write_text(text)
    return out


def run_once(cmd: list[str], hw: bool = False) -> tuple[float, str, int | None, int | None]:
    full = ["/usr/bin/time", "-l", *cmd] if (hw and IS_DARWIN) else cmd
    t0 = time.perf_counter()
    r = subprocess.run(full, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    if IS_DARWIN and r.returncode == -9:
        # Freshly written Mach-O binaries can occasionally hit a transient codesign SIGKILL on first exec.
        t0 = time.perf_counter()
        r = subprocess.run(full, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-2000:] + r.stderr[-2000:])
        raise subprocess.CalledProcessError(r.returncode, full)
    cyc = ins = None
    if hw and IS_DARWIN:
        mc = re.search(r"(\d+)\s+cycles elapsed", r.stderr)
        mi = re.search(r"(\d+)\s+instructions retired", r.stderr)
        if mc:
            cyc = int(mc.group(1))
        if mi:
            ins = int(mi.group(1))
    return dt, r.stdout, cyc, ins


def compile_timed(cmd: list[str], runs: int, env: dict[str, str] | None = None) -> float:
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, env=env)
        dt = time.perf_counter() - t0
        if r.returncode != 0:
            sys.stderr.write(r.stderr[-4000:])
            raise subprocess.CalledProcessError(r.returncode, cmd)
        ts.append(dt)
    return statistics.median(ts)


def cc_cmd_and_env(cc_path: str, opt_flags: list[str], unity: Path, out_bin: Path,
                   incs: list[str], defs: list[str], is_gcc: bool,
                   sdk: str | None) -> tuple[list[str], dict[str, str] | None]:
    if IS_DARWIN:
        env = None
        extra: list[str] = []
        if is_gcc:
            if sdk:
                extra += ["-isysroot", sdk]
            env = dict(os.environ, PATH=f"{Path(cc_path).parent}:{os.environ.get('PATH', '')}")
        cmd = [
            cc_path, *opt_flags, *extra, "-nostdlib", "-nostdinc",
            "-fno-builtin", "-fno-stack-protector", "-w",
            *incs, *defs, "-o", str(out_bin), str(unity), "-lSystem",
        ]
        return cmd, env
    cmd = [
        cc_path, *opt_flags, "-static", "-nostdlib", "-nostdinc",
        "-fno-builtin", "-fno-stack-protector", "-w",
        *incs, *defs, "-o", str(out_bin), str(unity),
    ]
    if is_gcc:
        cmd.append("-lgcc")
    return cmd, None


def cc_o3_flags(is_gcc: bool) -> list[str]:
    if IS_DARWIN and is_gcc:
        return ["-O3", "-mcpu=native"]
    return ["-O3", "-march=native"]


def tinyc_emit_flags(it: dict) -> list[str]:
    if IS_DARWIN:
        return ["--emit=macho", "--macho-backend=llvm", "--lowering=native"]
    return ["--emit=elf", *it["tinyc_flags"]]


def ensure_kernel_unity(k: str, for_tinyc: bool) -> Path:
    prog = ROOT / "bench" / "programs" / f"{k}.c"
    return bench_run.unity_source(prog, for_tinyc=for_tinyc)


def prepare_items(only: set[str] | None) -> list[dict]:
    items: list[dict] = []
    stub_dir = UDIR / "stubs"
    if IS_DARWIN:
        stub_dir.mkdir(parents=True, exist_ok=True)
        (stub_dir / "TargetConditionals.h").write_text("#define TARGET_OS_IPHONE 0\n")

    for k in KERNELS:
        if only and k not in only:
            continue
        if IS_DARWIN:
            u = macos_kernel_unity(k)
            u_tinyc = u_cc = u
        else:
            u_tinyc = ensure_kernel_unity(k, True)
            u_cc = ensure_kernel_unity(k, False)
        items.append({
            "name": k,
            "is_corpus": False,
            "u_tinyc": u_tinyc,
            "u_cc": u_cc,
            "incs": list(COMMON_INC),
            "defs": [],
            "tinyc_flags": [],
            "argv": [],
            "check": None,
        })
    for e in CORPUS:
        nm = e["name"]
        if only and nm not in only:
            continue
        src = bench_run.fetch(e)
        incs = [f"-I{d}" for d in e["inc"](src)] + COMMON_INC
        defs = [f"-D{d}" for d in e["defines"]]
        if IS_DARWIN:
            if nm == "sqlite":
                incs.append(f"-I{stub_dir}")
                defs.append("-DSQLITE_WITHOUT_ZONEMALLOC")
            u = macos_corpus_unity(e, src)
            u_tinyc = u_cc = u
            argv: list[str] = []
        else:
            u_tinyc = e["unity"](src, UDIR, True)
            u_cc = e["unity"](src, UDIR, False)
            argv = list(e["argv"](src))
        items.append({
            "name": nm,
            "is_corpus": True,
            "u_tinyc": u_tinyc,
            "u_cc": u_cc,
            "incs": incs,
            "defs": defs,
            "tinyc_flags": list(e["tinyc_flags"]),
            "argv": argv,
            "check": e["check"],
        })
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tinyc", default=None,
                    help="Path to tinyc binary (default: ./tinyc_release on macOS, ./tinyc_native_opt on Linux)")
    ap.add_argument("--clang", default=None, help="Path to clang binary")
    ap.add_argument("--gcc", default=None, help="Path to gcc binary (on macOS, real GNU gcc only)")
    ap.add_argument("--opt", default="-O2", help="tinyc optimization flag for runtime table (default: -O2)")
    ap.add_argument("--only", default=None, help="Comma-separated subset (e.g. coremark,lua,sqlite)")
    ap.add_argument("--runs", type=int, default=3, help="Timed runs per measurement (default: 3)")
    ap.add_argument("--warmup", type=int, default=1, help="Warmup runs before timing (default: 1)")
    ap.add_argument("--no-o0", action="store_true", help="Skip tinyc -O0 compile/runtime measurements")
    ap.add_argument("--reuse-cc", action="store_true", help="Reuse cached clang/gcc -O3 binaries (skips -O0 compile timing for cc)")
    ap.add_argument("--hw", action="store_true",
                    help="macOS only: collect hardware cycles/instructions via `/usr/bin/time -l`")
    ap.add_argument("--json", default=None, help="Optional path to write raw JSON results")
    args = ap.parse_args()

    if args.hw and not IS_DARWIN:
        print("warning: --hw uses macOS `/usr/bin/time -l` counters; ignoring on non-Darwin", file=sys.stderr)
        args.hw = False

    if IS_DARWIN:
        tinyc_fallbacks = [ROOT / "tinyc_release", ROOT / "tinyc_native_opt", ROOT / "tinyc_native"]
        build_hint = "pixi run -e upstream build_tinyc_release"
    else:
        tinyc_fallbacks = [ROOT / "tinyc_native_opt", ROOT / "tinyc_release", ROOT / "tinyc_native"]
        build_hint = "pixi run build_tinyc_native_opt"

    tinyc = find_tool(args.tinyc, tinyc_fallbacks[0].name, tinyc_fallbacks)
    if not tinyc:
        print(f"error: tinyc binary not found; run `{build_hint}` first", file=sys.stderr)
        return 1
    if Path(tinyc).name == "tinyc_native":
        print(f"warning: using unoptimized debug ./tinyc_native; run `{build_hint}` for fair compile-time numbers",
              file=sys.stderr)

    if IS_DARWIN:
        clang = find_tool(args.clang, "clang", [])
        gcc = find_gcc_darwin(args.gcc)
        sdk = darwin_sdk_path() if gcc else None
    else:
        clang = find_tool(args.clang, "clang", [
            ROOT / ".pixi/envs/linux/bin/clang",
            ROOT / ".pixi/envs/wasm/bin/clang",
        ])
        gcc = find_tool(args.gcc, "gcc", [
            ROOT / ".pixi/envs/upstream/bin/gcc",
        ])
        sdk = None

    OUTDIR.mkdir(parents=True, exist_ok=True)
    UDIR.mkdir(parents=True, exist_ok=True)
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    items = prepare_items(only)
    if not items:
        print("error: no benchmarks matched --only", file=sys.stderr)
        return 1

    plat = "macOS arm64 (--emit=macho --macho-backend=llvm)" if IS_DARWIN else "Linux x86-64 (--emit=elf)"
    print(f"platform: {plat}")
    print(f"tinyc:    {tinyc}")
    if clang:
        print(f"clang:    {clang}")
    if gcc:
        print(f"gcc:      {gcc}")
    print(flush=True)

    results: dict = {
        "platform": sys.platform,
        "tinyc_O0": {"compile": {}, "runtime": {}, "cycles": {}, "insns": {}, "ok": {}},
        "tinyc_opt": {"flag": args.opt, "compile": {}, "runtime": {}, "cycles": {}, "insns": {}, "ok": {}},
        "clang": {"compile_O0": {}, "runtime_O3": {}, "cycles_O3": {}, "insns_O3": {}},
        "gcc": {"compile_O0": {}, "runtime_O3": {}, "cycles_O3": {}, "insns_O3": {}},
    }
    ref_outputs: dict[str, str] = {}

    # 1. Compile all reference and tinyc binaries
    modes = ([("tinyc_O0", [])] if not args.no_o0 else []) + [("tinyc_opt", [args.opt])]
    for cc_name, cc_path, is_gcc in [("clang", clang, False), ("gcc", gcc, True)]:
        if not cc_path:
            continue
        for it in items:
            nm = it["name"]
            out_o3 = OUTDIR / f"{nm}.{cc_name}_O3"
            if not (args.reuse_cc and out_o3.exists()):
                out_o0 = OUTDIR / f"{nm}.{cc_name}_O0"
                c0_cmd, c0_env = cc_cmd_and_env(cc_path, ["-O0"], it["u_cc"], out_o0,
                                                it["incs"], it["defs"], is_gcc, sdk)
                results[cc_name]["compile_O0"][nm] = compile_timed(c0_cmd, runs=args.runs, env=c0_env)
                o3_cmd, o3_env = cc_cmd_and_env(cc_path, cc_o3_flags(is_gcc), it["u_cc"], out_o3,
                                                it["incs"], it["defs"], is_gcc, sdk)
                r = subprocess.run(o3_cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                   timeout=120, env=o3_env)
                if r.returncode != 0:
                    sys.stderr.write(r.stderr[-4000:])
                    raise subprocess.CalledProcessError(r.returncode, o3_cmd)

    for key, opt_flags in modes:
        for it in items:
            nm = it["name"]
            out_bin = OUTDIR / f"{nm}.{key}"
            cmd = [tinyc, *opt_flags, *tinyc_emit_flags(it),
                   *it["incs"], *it["defs"], "-o", str(out_bin), str(it["u_tinyc"])]
            results[key]["compile"][nm] = compile_timed(cmd, runs=args.runs)

    # 2. Interleaved runtime benchmarking per benchmark (eliminates drift / background-load bias)
    for it in items:
        nm = it["name"]
        runners: list[tuple[str, list[str]]] = []
        if clang:
            runners.append(("clang", [str(OUTDIR / f"{nm}.clang_O3"), *it["argv"]]))
        if gcc:
            runners.append(("gcc", [str(OUTDIR / f"{nm}.gcc_O3"), *it["argv"]]))
        for key, _ in modes:
            runners.append((key, [str(OUTDIR / f"{nm}.{key}"), *it["argv"]]))

        outputs: dict[str, str] = {}
        for _ in range(args.warmup):
            for tag, cmd in runners:
                _, out, _, _ = run_once(cmd, hw=False)
                outputs[tag] = out

        times: dict[str, list[float]] = {tag: [] for tag, _ in runners}
        cycs: dict[str, list[int]] = {tag: [] for tag, _ in runners}
        inss: dict[str, list[int]] = {tag: [] for tag, _ in runners}
        for _ in range(args.runs):
            for tag, cmd in runners:
                dt, out, cyc, ins = run_once(cmd, hw=args.hw)
                times[tag].append(dt)
                if cyc is not None:
                    cycs[tag].append(cyc)
                if ins is not None:
                    inss[tag].append(ins)
                outputs[tag] = out

        for cc_name in ("clang", "gcc"):
            if cc_name not in times:
                continue
            out = outputs[cc_name]
            if it["check"]:
                assert it["check"] in out, f"{cc_name} -O3 failed check on {nm}"
            results[cc_name]["runtime_O3"][nm] = statistics.median(times[cc_name])
            if cycs[cc_name]:
                results[cc_name]["cycles_O3"][nm] = min(cycs[cc_name])
            if inss[cc_name]:
                results[cc_name]["insns_O3"][nm] = int(statistics.median(inss[cc_name]))
            if nm not in ref_outputs:
                ref_outputs[nm] = out

        for key, _ in modes:
            out = outputs[key]
            ok = True
            if it["check"]:
                ok = (it["check"] in out)
                if nm != "coremark" and nm in ref_outputs:
                    ok = ok and (out == ref_outputs[nm])
            elif nm in ref_outputs:
                ok = (out == ref_outputs[nm])
            results[key]["runtime"][nm] = statistics.median(times[key])
            if cycs[key]:
                results[key]["cycles"][nm] = min(cycs[key])
            if inss[key]:
                results[key]["insns"][nm] = int(statistics.median(inss[key]))
            results[key]["ok"][nm] = ok
            if not ok:
                print(f"WARNING: output mismatch on {nm} ({key})", file=sys.stderr)

    # 3. Print compile-time table (default -O0 in all compilers + tinyc opt)
    if not args.no_o0 and not args.reuse_cc:
        print("### Compile Time (default `-O0` in all compilers, median s)\n")
        hdr = ["Benchmark", "`tinyc -O0`"]
        if clang:
            hdr += ["`clang -O0`", "vs clang"]
        if gcc:
            hdr += ["`gcc -O0`", "vs gcc"]
        hdr.append(f"`tinyc {args.opt}`")
        print("| " + " | ".join(hdr) + " |")
        print("|---" + "|---:" * (len(hdr) - 1) + "|")
        for it in items:
            nm = it["name"]
            c0 = results["tinyc_O0"]["compile"][nm]
            row = [NICE_NAMES[nm], f"{c0:.3f}s"]
            if clang:
                cl = results["clang"]["compile_O0"][nm]
                row += [f"{cl:.3f}s", f"{cl / c0:.1f}x"]
            if gcc:
                gc = results["gcc"]["compile_O0"][nm]
                row += [f"{gc:.3f}s", f"{gc / c0:.1f}x"]
            row.append(f"{results['tinyc_opt']['compile'][nm]:.3f}s")
            print("| " + " | ".join(row) + " |")
        print()

    # 4. Print wall-clock runtime table
    cc_label = "`clang -O3 -march=native` / `gcc -O3 -mcpu=native`" if IS_DARWIN else "`clang`/`gcc -O3 -march=native`"
    print(f"### Runtime (`tinyc {args.opt}` vs {cc_label}, median s)\n")
    hdr = ["Benchmark"]
    if not args.no_o0:
        hdr.append("`tinyc -O0`")
    hdr.append(f"**`tinyc {args.opt}`**")
    if clang:
        hdr += ["`clang -O3`", f"{args.opt} / clang"]
    if gcc:
        hdr += ["`gcc -O3`", f"{args.opt} / gcc"]
    hdr.append("Status")
    print("| " + " | ".join(hdr) + " |")
    print("|---" + "|---:" * (len(hdr) - 2) + "|:---:|")
    for it in items:
        nm = it["name"]
        rt = results["tinyc_opt"]["runtime"][nm]
        ok = results["tinyc_opt"]["ok"][nm]
        row = [NICE_NAMES[nm]]
        if not args.no_o0:
            row.append(f"{results['tinyc_O0']['runtime'][nm]:.4f}s")
        row.append(f"**{rt:.4f}s**")
        if clang:
            cl = results["clang"]["runtime_O3"][nm]
            r = rt / cl
            row += [f"{cl:.4f}s", f"**{r:.3f}x**" if r <= 1.005 else f"{r:.3f}x"]
        if gcc:
            gc = results["gcc"]["runtime_O3"][nm]
            r = rt / gc
            row += [f"{gc:.4f}s", f"**{r:.3f}x**" if r <= 1.005 else f"{r:.3f}x"]
        row.append("OK" if ok else "MISMATCH")
        print("| " + " | ".join(row) + " |")

    # 5. Optional hardware counters table (macOS `/usr/bin/time -l`)
    if args.hw and results["tinyc_opt"]["cycles"]:
        print(f"\n### Hardware Counters (`tinyc {args.opt}`, min Mcyc / median Mins)\n")
        hdr = ["Benchmark", f"**`tinyc {args.opt}` Mcyc**"]
        if clang:
            hdr += ["`clang` Mcyc", f"{args.opt} / clang"]
        if gcc:
            hdr += ["`gcc` Mcyc", f"{args.opt} / gcc"]
        hdr.append("`tinyc` Mins")
        if clang:
            hdr.append("`clang` Mins")
        print("| " + " | ".join(hdr) + " |")
        print("|---" + "|---:" * (len(hdr) - 1) + "|")
        for it in items:
            nm = it["name"]
            tc = results["tinyc_opt"]["cycles"].get(nm)
            ti = results["tinyc_opt"]["insns"].get(nm)
            if tc is None:
                continue
            row = [NICE_NAMES[nm], f"**{tc / 1e6:.1f}**"]
            if clang:
                cc = results["clang"]["cycles_O3"].get(nm)
                if cc:
                    r = tc / cc
                    row += [f"{cc / 1e6:.1f}", f"**{r:.3f}x**" if r <= 1.005 else f"{r:.3f}x"]
                else:
                    row += ["-", "-"]
            if gcc:
                gc = results["gcc"]["cycles_O3"].get(nm)
                if gc:
                    r = tc / gc
                    row += [f"{gc / 1e6:.1f}", f"**{r:.3f}x**" if r <= 1.005 else f"{r:.3f}x"]
                else:
                    row += ["-", "-"]
            row.append(f"{ti / 1e6:.1f}" if ti is not None else "-")
            if clang:
                ci = results["clang"]["insns_O3"].get(nm)
                row.append(f"{ci / 1e6:.1f}" if ci is not None else "-")
            print("| " + " | ".join(row) + " |")

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved raw JSON to {args.json}")

    all_ok = all(results["tinyc_opt"]["ok"].values()) and all(results["tinyc_O0"]["ok"].values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
