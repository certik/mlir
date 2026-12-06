# Benchmarks & x86-64 Optimization Guide

This directory contains the benchmark suite for `tinyc`'s native x86-64 (`--emit=elf` / `--emit=x64`) backend, covering both **compile speed** (default `-O0`) and **generated-code speed** (`-O2` vs `clang -O3 -march=native` and `gcc -O3 -march=native`).

All benchmarks are compiled as standalone single-TU ("unity") C programs linked against `corec` + `corec-stdlib` (no glibc), so every compiler (`tinyc`, `clang`, `gcc`) compiles the exact same C code including the C library.

## 1. Prerequisites

Build the release-optimized `tinyc` binary (`-O3 -flto`) before benchmarking — using the debug `./tinyc_native` binary (`-g -DMLIR_API_CHECKS`) skews compile-time numbers:

```bash
pixi run build_tinyc_native_opt
```

Reference compilers in this repo's Pixi environments (auto-discovered by `bench/bench_opt.py`):
- `clang`: `.pixi/envs/linux/bin/clang` (clang 20.1.8)
- `gcc`: `.pixi/envs/upstream/bin/gcc` (gcc 14.3.0)

Pinned corpus sources (CoreMark, Lua 5.4.7, SQLite 3.46.1) are automatically downloaded and sha256-verified into `$TINYC_BENCH_CACHE` (default `~/.cache/tinyc-bench`) by `bench/run.py` and `bench/bench_opt.py`.

## 2. Running All Benchmarks

### A. Compile-Time (`-O0`) + Optimized Runtime (`-O2` vs `clang`/`gcc -O3 -march=native`)

```bash
# Full suite: 5 small kernels (fib, interp, matmul, qsort, sieve) +
#             3 corpus benchmarks (CoreMark, Lua 5.4.7, SQLite 3.46.1)
python3 bench/bench_opt.py
```

Common flags for fast iteration:

```bash
# Run only the 3 corpus benchmarks (or any comma-separated subset):
python3 bench/bench_opt.py --only coremark,lua,sqlite

# Fast inner loop when iterating on tinyc -O2 (reuses cached clang/gcc -O3
# binaries and skips tinyc -O0):
python3 bench/bench_opt.py --only lua --reuse-cc --no-o0 --runs 5

# Save raw JSON measurements:
python3 bench/bench_opt.py --json /tmp/bench.json
```

`bench/bench_opt.py` automatically:
- Times compile speed at default `-O0` across `tinyc`, `clang`, and `gcc` (plus `tinyc -O2`), taking the median of `--runs` (default 3).
- Times runtime after `--warmup` (default 1) warmup runs, comparing `tinyc -O0` and `tinyc -O2` against `clang -O3 -march=native` and `gcc -O3 -march=native`.
- Verifies that every benchmark's stdout matches `clang`/`gcc` (and passes the corpus check string).
- Always passes `stdin=DEVNULL` and the corpus `argv` (important for Lua, which otherwise waits on stdin).

### B. Full `-O0` Self-Compile & Baseline Suite

To run the full `-O0` self-compile + per-stage timing + kernel + corpus report (as archived in `bench/results/baseline-linux-x86_64.md`):

```bash
python3 bench/run.py
```

### C. Manual Compiler Invocations (for Profiling / Disassembly)

When invoking `clang` or `gcc` manually on the generated unity TUs in `bench/_work/unity/`:

```bash
# clang (-O0 for compile time, or -O3 -march=native for runtime):
.pixi/envs/linux/bin/clang -O3 -march=native -static -nostdlib -nostdinc \
    -fno-builtin -fno-stack-protector -w \
    -Icorec-stdlib/stdlib -Icorec -o /tmp/fib.clang bench/_work/unity/fib.cc.c

# gcc (same flags + -lgcc):
.pixi/envs/upstream/bin/gcc -O3 -march=native -static -nostdlib -nostdinc \
    -fno-builtin -fno-stack-protector -w \
    -Icorec-stdlib/stdlib -Icorec -o /tmp/fib.gcc bench/_work/unity/fib.cc.c -lgcc

# tinyc (-O0 default or -O2):
./tinyc_native_opt -O2 --emit=elf -Icorec-stdlib/stdlib -Icorec \
    -o /tmp/fib.tinyc bench/_work/unity/fib.tinyc.c
```

> **Note:** `tinyc --emit=elf` synthesizes its own `_start`, so `*.tinyc.c` unity files define `PLATFORM_SKIP_ENTRY=1`. `clang`/`gcc` use `platform_linux.c`'s `_start -> app_main`, so `*.cc.c` unity files `#define main app_main`.

### D. Correctness Verification (Including Debug API Checks)

Always verify changes against both the unit test suite and the debug build (`-DMLIR_API_CHECKS`):

```bash
pixi run test_tinyc_elf         # 294/294 native x86-64 ELF tests (with -DMLIR_API_CHECKS)
pixi run build_tinyc_upstream   # upstream LLVM/MLIR backend build check
pixi run -e wasm env TINYC=./tinyc_native TINYC_TARGET=wasm TINYC_LOWERING=native \
    python examples/tinyc/run_tinyc_tests.py   # wasm + AArch64 lift tests

# Verify -O2 under -DMLIR_API_CHECKS on the full benchmark suite:
python3 bench/bench_opt.py --tinyc ./tinyc_native --reuse-cc --runs 1 --warmup 0
```

### E. Useful Inspection & Ablation Knobs

- `--emit=x64-mlir`: Print the `x64.*` MLIR dialect IR emitted by the x86-64 backend.
- `--time-stages`: Print per-stage compile time breakdown (lex, parse, emit, mem2reg, lower, opt passes, regalloc, x64 codegen).
- `TINYC_DUMP_LOWERED=1`: Print the LLVM-dialect IR after all `-O2` passes, right before x86-64 lowering.
- Pass ablation env vars (set to `1` to disable individual passes):
  `TINYC_NO_MEM2REG`, `TINYC_NO_INLINE`, `TINYC_NO_OUTLINE_COLD`, `TINYC_NO_TRE`, `TINYC_NO_IPCP`, `TINYC_NO_IF_CONVERT`, `TINYC_NO_LOAD_CSE`, `TINYC_NO_ARITH_GVN`, `TINYC_NO_DCE`, `TINYC_X64_NO_PEEP`, `TINYC_X64_NOREGALLOC`, `TINYC_X64_GLOBAL_RA`.

---

## 3. Current Baseline on `main` (Linux x86-64)

Measured with `tinyc_native_opt` (`-O3 -flto`), `clang` 20.1.8, and `gcc` 14.3.0 (median of 3 runs):

### Compile Time (default `-O0` in all three compilers)

| Benchmark | `tinyc -O0` | `clang -O0` | `gcc -O0` | Speedup vs clang | Speedup vs gcc | `tinyc -O2` |
|---|---:|---:|---:|---:|---:|---:|
| CoreMark | **0.005s** | 0.087s | 0.126s | **17.9×** | **26.1×** | 0.044s |
| Lua 5.4.7 | **0.043s** | 0.240s | 0.712s | **5.6×** | **16.4×** | 0.833s |
| SQLite 3.46.1 | **0.107s** | 0.570s | 2.000s | **5.3×** | **18.7×** | 1.026s |

### Runtime (`tinyc -O2` vs `clang`/`gcc -O3 -march=native`)

| Benchmark | `tinyc -O0` | **`tinyc -O2`** | `clang -O3 -march=native` | `gcc -O3 -march=native` | `-O2` / clang | `-O2` / gcc |
|---|---:|---:|---:|---:|---:|---:|
| fib | 0.0615s | **0.0276s** | 0.0294s | 0.0124s | **0.94×** | 2.23× |
| interp | 0.0723s | **0.0299s** | 0.0316s | 0.0332s | **0.95×** | **0.90×** |
| matmul | 0.1693s | **0.0605s** | 0.0631s | 0.0652s | **0.96×** | **0.93×** |
| qsort | 0.2333s | **0.1740s** | 0.1778s | 0.1706s | **0.98×** | 1.02× |
| sieve | 0.1164s | **0.0468s** | 0.0497s | 0.0526s | **0.94×** | **0.89×** |
| CoreMark | 0.6361s | **0.2288s** | 0.2250s | 0.1987s | 1.02× | 1.15× |
| Lua 5.4.7 | 2.6328s | **0.5505s** | 0.4836s | 0.5054s | 1.14× | 1.09× |
| SQLite 3.46.1 | 1.3340s | **0.6690s** | 0.5998s | 0.6046s | 1.12× | 1.11× |

### Where the Remaining ~2–14% Gap Lives
- **CoreMark (1.02× clang):** `core_list_mergesort` and `core_state_transition` hot loop spills and branch layout.
- **SQLite 3.46.1 (1.12× clang):** `sqlite3VdbeExec` giant switch dispatch, register pressure in large functions, and alias-aware load/store forwarding.
- **Lua 5.4.7 (1.14× clang):** `luaV_execute` interpreter dispatch loop (register pressure around `pc`/`base`/`ci`/`k`, indirect jump overhead, `TValue` field accesses).

---

## 4. Why the `x64.*` MLIR Dialect Has ~0% `-O0` Compile-Time Overhead

An earlier prototype (PR #433) saw an ~8–10% `-O0` compile-time slowdown when lowering through the `x64.*` MLIR dialect instead of emitting bytes directly. On `main`, **every function still lowers through the `x64.*` MLIR dialect even at default `-O0`** (emitting `x64.*` ops into `F.x64_blk` and then encoding them to machine bytes), yet default `-O0` compile times match pre-dialect `main` within measurement noise:

| Benchmark | Pre-dialect `main` (`-O0`) | Current `main` with `x64.*` (`-O0`) |
|---|---:|---:|
| CoreMark | 0.0048s | 0.0048s |
| Lua 5.4.7 | 0.0438s | 0.0433s |
| SQLite 3.46.1 | 0.1052s | 0.1069s |

Four design choices eliminated the overhead:

1. **Inline `int64_t` payload on `IR_Op` (`mlir_api_impl.c`, `mlir_llvm_to_x64.c`):**
   In the original prototype, every `x64.*` instruction allocated an `MLIR_AttributeInteger` and a `MLIR_NamedAttr` array in the arena, then looked it up by key during encoding. Now 95%+ of `x64.*` ops pack their fields (`reg`, `w`, `disp`, `op`, etc.) directly into an inline `int64_t` slot on `IR_Op` via `MLIR_BuildVoidInlineI64` / `MLIR_GetOpInlineI64` (`x64_emit1`) — zero attribute allocation and zero attribute lookup per instruction.
2. **Reusable per-function `x64_blk` + op-pool checkpointing (`mlir_llvm_to_x64_emit.inc`):**
   Instead of allocating a fresh `MLIR_Block` and growing the `IR_Op` pool for every function in a large TU (SQLite has 2,000+ functions), the backend reuses a single pre-reserved `g_x64_reusable_blk` (`MLIR_ReserveBlockOps(ctx, g_x64_reusable_blk, 8192)`) and rewinds the `IR_Op` pool back to `MLIR_GetOpCheckpoint(ctx)` via `MLIR_ResetOpsToCheckpoint` after each function is encoded. All `x64.*` ops stay hot in L1/L2 cache with zero arena growth across functions (only `--emit=x64-mlir` retains the blocks).
3. **Optimization passes gated on `g_x64_opt_level >= 1`:**
   At default `-O0`, `x64_peephole`, `mem2reg`, global linear-scan RA, XMM RA, jump-table analysis, and all LLVM IR passes in `mlir_llvm_opt.c` are skipped. The `-O0` path simply emits `x64.*` ops into the hot reusable block and streams them straight to bytes.
4. **Tighter `-O0` instruction selection:**
   Direct `alloca_slot` `[rbp - off]` loads/stores, constant-offset GEP folding, and `LEA_SIB` emit fewer `x64.*` ops and fewer machine bytes at `-O0` than the pre-dialect backend did (which also improved `-O0` runtime on Lua from 2.99s → 2.63s and SQLite from 1.44s → 1.33s), offsetting the small remaining cost of the intermediate `x64.*` pass.

## 5. Simple Runtime Benchmarks (macOS / AArch64): `bench/simple/`

`bench/simple/` is a small, self-contained runtime-comparison suite for the
`tinyc` **Mach-O backends on Apple Silicon** (`bench_opt.py` above targets
the Linux x86-64 ELF backend). It contains four tiny kernels:

| Kernel       | What it exercises                                |
|---|---|
| `collatz`    | integer control flow, `%` / `/`                   |
| `matmul`     | 120x120 double matmul, 200 reps (FLOPs)          |
| `particles`  | 20k particles x 2k steps, double math + `__builtin_sqrt` |
| `primes`     | sieve of Eratosthenes to 5e6, 20 rounds          |

Run everything with (after `pixi run build_tinyc_native_opt`):

```bash
python3 bench/simple/bench_simple.py --runs 7            # llvm backend (default)
python3 bench/simple/bench_simple.py --tinyc-backend=wasm # wasm-lifting backend
```

The runner generates one unity TU per program (benchmark + corec +
corec-stdlib, no libc), compiles it with `tinyc -O2 --emit=macho` and with
`clang -O3 -march=native` (plus a `-ffast-math` clang build, since tinyc
`-O2`'s vecdot pass reassociates FP reductions the way `-ffast-math` lets
clang do), verifies stdout is identical across builds, then reports median
wall times of 1 warmup + N timed runs. Recorded numbers and analysis live in
[`bench/simple/RESULTS.md`](simple/RESULTS.md).

### tinyc Mach-O backends on macOS

`--emit=macho` has two backends, selected with `--macho-backend=`:

- **`llvm`** (fast, benchmark default): the dedicated
  `llvm -> AArch64 -> Mach-O` pipeline (`mlir_llvm_to_aarch64.c` ->
  `mlir_aarch64_asm.c` -> `mlir_aarch64_to_macho.c`), native LP64/Darwin,
  and the only path that runs `mlir_llvm_vecdot`.
- **`wasm`** (driver default, matches `TINYC_MACHO_BACKEND` default in
  `run_tinyc_tests.py`): routes through the wasm pipeline and lifts the
  module to native code; ~4-47x slower than `llvm` on the kernels above and
  produces much larger binaries (embeds the wasm image).

Note `-O3` is accepted but identical to `-O2` (the driver only branches on
`opt_level >= 2`).

### Compiling a single program by hand

tinyc compiles one translation unit and has no libc, so the TU must bundle
the program + corec + corec-stdlib + `corec/platform/platform_macos.c`.
Quoted `#include`s resolve relative to the *including file's directory*
first, then the `-I` dirs — so the corec includes are written relative to
the `-I` roots. See [`bench/simple/myprog.unity.c`](simple/myprog.unity.c)
for a ready-made example (uses `platform_macos.c`'s `PLATFORM_SKIP_ENTRY`
plus a synthesized `main` wrapper, mirroring the
`TINYC_MACHO_BACKEND=llvm` path in `run_tinyc_tests.py`):

```bash
./tinyc_native_opt -O2 --emit=macho --macho-backend=llvm \
    -I corec-stdlib/stdlib -I corec-stdlib/corec \
    -o collatz bench/simple/myprog.unity.c
./collatz
```

For the `wasm` backend instead, drop `PLATFORM_SKIP_ENTRY` / the `main`
wrapper and include `platform/platform_wasm.c` (its `_start` ->
`app_main` flow is lifted to native syscalls) — that is exactly what
`bench_simple.py --tinyc-backend=wasm` generates.
