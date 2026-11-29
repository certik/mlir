#!/usr/bin/env python3
"""Compile-time (-O0) and runtime (-O2 vs clang/gcc -O3 -march=native) benchmark runner.

Runs the 5 small C kernels (fib, interp, matmul, qsort, sieve) and 3 corpus
programs (CoreMark, Lua 5.4.7, SQLite 3.46.1) as standalone whole-program
unity TUs linked against corec + corec-stdlib (no glibc).

Usage:
    pixi run build_tinyc_native_opt
    python3 bench/bench_opt.py                    # full suite vs clang & gcc
    python3 bench/bench_opt.py --only coremark,lua,sqlite
    python3 bench/bench_opt.py --only fib --runs 5 --reuse-cc
"""
from __future__ import annotations

import argparse
import json
import os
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

WORK = ROOT / "bench" / "_work"
UDIR = WORK / "unity"
OUTDIR = WORK / "opt_bench"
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


def find_tool(explicit: str | None, name: str, fallbacks: list[Path]) -> str | None:
    if explicit:
        return explicit
    p = shutil.which(name)
    if p:
        return p
    for cand in fallbacks:
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def run_timed(cmd: list[str], warmup: int, runs: int) -> tuple[float, str]:
    out = ""
    for _ in range(warmup):
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
        out = r.stdout
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
        ts.append(time.perf_counter() - t0)
        out = r.stdout
    return statistics.median(ts), out


def compile_timed(cmd: list[str], runs: int) -> float:
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def cc_cmd(cc_path: str, opt_flags: list[str], unity: Path, out_bin: Path,
           incs: list[str], defs: list[str], is_gcc: bool) -> list[str]:
    cmd = [
        cc_path, *opt_flags, "-static", "-nostdlib", "-nostdinc",
        "-fno-builtin", "-fno-stack-protector", "-w",
        *incs, *defs, "-o", str(out_bin), str(unity),
    ]
    if is_gcc:
        cmd.append("-lgcc")
    return cmd


def ensure_kernel_unity(k: str, for_tinyc: bool) -> Path:
    prog = ROOT / "bench" / "programs" / f"{k}.c"
    return bench_run.unity_source(prog, for_tinyc=for_tinyc)


def prepare_items(only: set[str] | None) -> list[dict]:
    items: list[dict] = []
    for k in KERNELS:
        if only and k not in only:
            continue
        items.append({
            "name": k,
            "is_corpus": False,
            "u_tinyc": ensure_kernel_unity(k, True),
            "u_cc": ensure_kernel_unity(k, False),
            "incs": COMMON_INC,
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
        items.append({
            "name": nm,
            "is_corpus": True,
            "u_tinyc": e["unity"](src, UDIR, True),
            "u_cc": e["unity"](src, UDIR, False),
            "incs": incs,
            "defs": defs,
            "tinyc_flags": list(e["tinyc_flags"]),
            "argv": list(e["argv"](src)),
            "check": e["check"],
        })
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tinyc", default=None, help="Path to tinyc binary (default: ./tinyc_native_opt)")
    ap.add_argument("--clang", default=None, help="Path to clang binary")
    ap.add_argument("--gcc", default=None, help="Path to gcc binary")
    ap.add_argument("--opt", default="-O2", help="tinyc optimization flag for runtime table (default: -O2)")
    ap.add_argument("--only", default=None, help="Comma-separated subset (e.g. coremark,lua,sqlite)")
    ap.add_argument("--runs", type=int, default=3, help="Timed runs per measurement (default: 3)")
    ap.add_argument("--warmup", type=int, default=1, help="Warmup runs before timing (default: 1)")
    ap.add_argument("--no-o0", action="store_true", help="Skip tinyc -O0 compile/runtime measurements")
    ap.add_argument("--reuse-cc", action="store_true", help="Reuse cached clang/gcc -O3 binaries (skips -O0 compile timing for cc)")
    ap.add_argument("--json", default=None, help="Optional path to write raw JSON results")
    args = ap.parse_args()

    tinyc = find_tool(args.tinyc, "tinyc_native_opt", [ROOT / "tinyc_native_opt", ROOT / "tinyc_native"])
    if not tinyc:
        print("error: tinyc binary not found; run `pixi run build_tinyc_native_opt` first", file=sys.stderr)
        return 1
    if Path(tinyc).name == "tinyc_native":
        print("warning: using unoptimized debug ./tinyc_native; run `pixi run build_tinyc_native_opt` for fair compile-time numbers",
              file=sys.stderr)

    clang = find_tool(args.clang, "clang", [
        ROOT / ".pixi/envs/linux/bin/clang",
        ROOT / ".pixi/envs/wasm/bin/clang",
    ])
    gcc = find_tool(args.gcc, "gcc", [
        ROOT / ".pixi/envs/upstream/bin/gcc",
    ])

    OUTDIR.mkdir(parents=True, exist_ok=True)
    UDIR.mkdir(parents=True, exist_ok=True)
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    items = prepare_items(only)
    if not items:
        print("error: no benchmarks matched --only", file=sys.stderr)
        return 1

    print(f"tinyc: {tinyc}")
    if clang:
        print(f"clang: {clang}")
    if gcc:
        print(f"gcc:   {gcc}")
    print(flush=True)

    results: dict = {"tinyc_O0": {"compile": {}, "runtime": {}, "ok": {}},
                     "tinyc_opt": {"flag": args.opt, "compile": {}, "runtime": {}, "ok": {}},
                     "clang": {"compile_O0": {}, "runtime_O3": {}},
                     "gcc": {"compile_O0": {}, "runtime_O3": {}}}
    ref_outputs: dict[str, str] = {}

    # 1. Reference compilers (clang, gcc)
    for cc_name, cc_path, is_gcc in [("clang", clang, False), ("gcc", gcc, True)]:
        if not cc_path:
            continue
        for it in items:
            nm = it["name"]
            out_o3 = OUTDIR / f"{nm}.{cc_name}_O3"
            if not (args.reuse_cc and out_o3.exists()):
                out_o0 = OUTDIR / f"{nm}.{cc_name}_O0"
                c0 = compile_timed(cc_cmd(cc_path, ["-O0"], it["u_cc"], out_o0, it["incs"], it["defs"], is_gcc),
                                   runs=args.runs)
                results[cc_name]["compile_O0"][nm] = c0
                subprocess.run(cc_cmd(cc_path, ["-O3", "-march=native"], it["u_cc"], out_o3,
                                      it["incs"], it["defs"], is_gcc),
                               stdin=subprocess.DEVNULL, check=True)
            rt, out = run_timed([str(out_o3), *it["argv"]], warmup=args.warmup, runs=args.runs)
            if it["check"]:
                assert it["check"] in out, f"{cc_name} -O3 failed check on {nm}"
            results[cc_name]["runtime_O3"][nm] = rt
            if nm not in ref_outputs:
                ref_outputs[nm] = out

    # 2. tinyc (-O0 and --opt)
    modes = ([("tinyc_O0", [])] if not args.no_o0 else []) + [("tinyc_opt", [args.opt])]
    for key, opt_flags in modes:
        for it in items:
            nm = it["name"]
            out_bin = OUTDIR / f"{nm}.{key}"
            cmd = [tinyc, *opt_flags, "--emit=elf", *it["tinyc_flags"],
                   *it["incs"], *it["defs"], "-o", str(out_bin), str(it["u_tinyc"])]
            ct = compile_timed(cmd, runs=args.runs)
            rt, out = run_timed([str(out_bin), *it["argv"]], warmup=args.warmup, runs=args.runs)
            ok = True
            if it["check"]:
                ok = (it["check"] in out)
                if nm != "coremark" and nm in ref_outputs:
                    ok = ok and (out == ref_outputs[nm])
            elif nm in ref_outputs:
                ok = (out == ref_outputs[nm])
            results[key]["compile"][nm] = ct
            results[key]["runtime"][nm] = rt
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

    # 4. Print runtime table
    print(f"### Runtime (`tinyc {args.opt}` vs `clang`/`gcc -O3 -march=native`, median s)\n")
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
            row += [f"{cl:.4f}s", f"**{r:.2f}x**" if r <= 1.005 else f"{r:.2f}x"]
        if gcc:
            gc = results["gcc"]["runtime_O3"][nm]
            r = rt / gc
            row += [f"{gc:.4f}s", f"**{r:.2f}x**" if r <= 1.005 else f"{r:.2f}x"]
        row.append("OK" if ok else "MISMATCH")
        print("| " + " | ".join(row) + " |")

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved raw JSON to {args.json}")

    all_ok = all(results["tinyc_opt"]["ok"].values()) and all(results["tinyc_O0"]["ok"].values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
