# Benchmarks & Optimization Guide (macOS arm64 & Linux x86-64)

This directory contains the benchmark suite for `tinyc`'s native backends:
- **macOS arm64 (Apple Silicon):** `--emit=macho --macho-backend=llvm --lowering=native`
- **Linux x86-64:** `--emit=elf` / `--emit=x64`

It covers both **compile speed** (default `-O0`) and **generated-code speed** (`-O2` vs `clang -O3 -march=native` and `gcc -O3 -mcpu=native` / `-march=native`).

All benchmarks are compiled as standalone single-TU ("unity") C programs linked against `corec` + `corec-stdlib` (no glibc / no host libc), so every compiler (`tinyc`, `clang`, `gcc`) compiles the exact same C code including the C library.

## 1. Prerequisites

Build a release-optimized `tinyc` binary before benchmarking — using the debug `./tinyc_native` binary (`-g -DMLIR_API_CHECKS`) skews compile-time numbers:

```bash
# macOS arm64 (single-TU -O3 -march=native):
pixi run -e upstream build_tinyc_release

# Linux x86-64 (-O3 -flto):
pixi run build_tinyc_native_opt
```

Reference compilers (auto-discovered by `bench/bench_opt.py`):
- **macOS arm64:**
  - `clang`: system Apple `clang` (`-O3 -march=native -nostdlib -nostdinc -lSystem`)
  - `gcc`: optional real GNU GCC (`gcc-16`, `gcc-15`, `gcc-14`, `arm64-apple-darwin20.0.0-gcc`, or pass `--gcc /path/to/gcc`; Apple's `/usr/bin/gcc` shim is ignored automatically). Compiled with `-O3 -mcpu=native -isysroot $(xcrun --show-sdk-path)`.
- **Linux x86-64:**
  - `clang`: `.pixi/envs/linux/bin/clang` (clang 20.1.8)
  - `gcc`: `.pixi/envs/upstream/bin/gcc` (gcc 14.3.0)

Pinned corpus sources (CoreMark, Lua 5.4.7, SQLite 3.46.1) are automatically downloaded and sha256-verified into `$TINYC_BENCH_CACHE` (default `~/.cache/tinyc-bench`) by `bench/run.py` and `bench/bench_opt.py`.

## 2. Running All Benchmarks

### A. Compile-Time (`-O0`) + Optimized Runtime (`-O2` vs `clang`/`gcc -O3`)

`bench/bench_opt.py` auto-detects macOS arm64 vs Linux x86-64:

```bash
# Full suite: 5 small kernels (fib, interp, matmul, qsort, sieve) +
#             3 corpus benchmarks (CoreMark, Lua 5.4.7, SQLite 3.46.1)
python3 bench/bench_opt.py

# On macOS arm64, add --hw to also report hardware cycles (min Mcyc) and
# retired instructions (median Mins) via `/usr/bin/time -l` (much less noisy
# than wall-clock time when other processes are active):
python3 bench/bench_opt.py --runs 5 --hw
```

Common flags for fast iteration:

```bash
# Run only the 3 corpus benchmarks (or any comma-separated subset):
python3 bench/bench_opt.py --only coremark,lua,sqlite --runs 5 --hw

# Fast inner loop when iterating on tinyc -O2 (reuses cached clang/gcc -O3
# binaries and skips tinyc -O0):
python3 bench/bench_opt.py --only sqlite --reuse-cc --no-o0 --runs 5 --hw

# Compare against a specific GNU GCC binary on macOS arm64:
python3 bench/bench_opt.py --gcc /path/to/arm64-apple-darwin20.0.0-gcc --runs 5 --hw

# Save raw JSON measurements:
python3 bench/bench_opt.py --json /tmp/bench.json
```

`bench/bench_opt.py` automatically:
- Times compile speed at default `-O0` across `tinyc`, `clang`, and `gcc` (plus `tinyc -O2`), taking the median of `--runs` (default 3).
- Runs **interleaved** runtime iterations across all active compilers (after `--warmup`, default 1) to eliminate thermal/background-load drift between compilers.
- Verifies that every benchmark's stdout matches `clang`/`gcc` (and passes the corpus check string).
- Always passes `stdin=DEVNULL` and the corpus `argv` (on macOS, argv is baked into the unity TU's `main()` wrapper so both `tinyc` and `clang`/`gcc` compile the identical TU).

### B. Full `-O0` Self-Compile & Baseline Suite (Linux x86-64)

To run the full `-O0` self-compile + per-stage timing + kernel + corpus report (as archived in `bench/results/baseline-linux-x86_64.md`):

```bash
python3 bench/run.py
```

### C. Manual Compiler Invocations (for Profiling / Disassembly)

**macOS arm64** (generated unity TUs live in `bench/_work/unity_macos/`):

```bash
# tinyc -O2 (set A64_LOCAL_SYMS=1 to preserve local function symbols for objdump / sample):
A64_LOCAL_SYMS=1 ./tinyc_release -O2 --emit=macho --macho-backend=llvm --lowering=native \
    -Icorec-stdlib/stdlib -Icorec -o /tmp/fib.tinyc bench/_work/unity_macos/fib.c

# Apple clang (-O0 for compile time, or -O3 -march=native for runtime):
clang -O3 -march=native -nostdlib -nostdinc -fno-builtin -fno-stack-protector -w \
    -Icorec-stdlib/stdlib -Icorec -o /tmp/fib.clang bench/_work/unity_macos/fib.c -lSystem

# Hardware cycle / instruction count on Apple Silicon:
/usr/bin/time -l /tmp/fib.tinyc
```

**Linux x86-64** (generated unity TUs live in `bench/_work/unity/`):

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

> **Note (Linux):** `tinyc --emit=elf` synthesizes its own `_start`, so `*.tinyc.c` unity files define `PLATFORM_SKIP_ENTRY=1`. `clang`/`gcc` use `platform_linux.c`'s `_start -> app_main`, so `*.cc.c` unity files `#define main app_main`.

### D. Correctness Verification (Including Debug API Checks & Self-Host)

Always verify optimization changes against both the debug build (`-DMLIR_API_CHECKS`) and self-hosting fixed-point checks:

```bash
# macOS arm64:
pixi run -e upstream check_tu_hygiene             # 214/214 single-TU hygiene checks
pixi run -e upstream build_tinyc_release          # release binary build
pixi run -e upstream test_tinyc_macho_llvm        # 287/287 native Mach-O tests (-DMLIR_API_CHECKS)
pixi run -e wasm verify_tinyc_wasm_selfhost       # stage2 == stage3 WASM bit-identity
pixi run -e wasm verify_tinyc_macho_llvm_selfhost # stage2 == stage3 Mach-O bit-identity

# Verify -O2 under -DMLIR_API_CHECKS on the full benchmark suite:
python3 bench/bench_opt.py --tinyc ./tinyc_native --reuse-cc --no-o0 --runs 1 --warmup 0

# Linux x86-64:
pixi run test_tinyc_elf                           # 294/294 native x86-64 ELF tests (-DMLIR_API_CHECKS)
pixi run build_tinyc_upstream                     # upstream LLVM/MLIR backend build check
pixi run -e wasm env TINYC=./tinyc_native TINYC_TARGET=wasm TINYC_LOWERING=native \
    python examples/tinyc/run_tinyc_tests.py      # wasm + AArch64 lift tests
```

### E. Useful Inspection & Ablation Knobs

- `--emit=aarch64` / `--emit=x64-mlir`: Print the backend MLIR dialect IR (`aarch64.*` or `x64.*`).
- `--time-stages`: Print per-stage compile time breakdown (lex, parse, emit, mem2reg, lower, opt passes, regalloc, codegen).
- `TINYC_DUMP_LOWERED=1`: Print the LLVM-dialect IR after all `-O2` passes, right before backend lowering.
- `A64_LOCAL_SYMS=1` (macOS): Keep local function symbols in the Mach-O symbol table for `objdump --disassemble-symbols=...` and `sample`.
- Pass ablation env vars (set to `1` to disable individual passes):
  `TINYC_NO_MEM2REG`, `TINYC_NO_INLINE`, `TINYC_NO_OUTLINE_COLD`, `TINYC_NO_TRE`, `TINYC_NO_IPCP`, `TINYC_NO_IF_CONVERT`, `TINYC_NO_LOAD_CSE`, `TINYC_NO_ARITH_GVN`, `TINYC_NO_DCE`, `TINYC_NO_UNROLL`, `TINYC_NO_VECDOT`, `TINYC_NO_THREAD_JTAB`, `TINYC_NO_TAILDUP`, `TINYC_X64_NO_PEEP`, `TINYC_X64_NOREGALLOC`, `TINYC_X64_GLOBAL_RA`.

---

## 3. Current Baseline on `main` (macOS arm64, Apple M4 Max)

Measured on Apple M4 Max (arm64) with `tinyc_release` (`-O3 -march=native` single-TU), Apple Clang 17 (`-O3 -march=native`), and GNU GCC 16.2 (`-O3 -mcpu=native`), 5 interleaved runs (`python3 bench/bench_opt.py --runs 5 --hw`):

### Compile Time (default `-O0` in all compilers, median s)

| Benchmark | `tinyc -O0` | `clang -O0` | Speedup vs clang | `gcc -O0` | Speedup vs gcc | `tinyc -O2` |
|---|---:|---:|---:|---:|---:|---:|
| fib | **0.007s** | 0.052s | **7.5×** | 0.142s | **20.5×** | 0.038s |
| interp | **0.007s** | 0.052s | **7.4×** | 0.140s | **20.2×** | 0.039s |
| matmul | **0.007s** | 0.051s | **7.6×** | 0.139s | **20.7×** | 0.038s |
| qsort | **0.019s** | 0.052s | **2.7×** | 0.141s | **7.4×** | 0.050s |
| sieve | **0.019s** | 0.051s | **2.7×** | 0.140s | **7.3×** | 0.050s |
| CoreMark | **0.008s** | 0.057s | **6.8×** | 0.194s | **23.1×** | 0.058s |
| Lua 5.4.7 | **0.046s** | 0.188s | **4.1×** | 0.794s | **17.3×** | 0.583s |
| SQLite 3.46.1 | **0.158s** | 0.504s | **3.2×** | 2.080s | **13.2×** | 2.143s |

### Runtime & Hardware Counters (`tinyc -O2` vs Apple Clang 17 & GNU GCC 16.2 `-O3`)

| Benchmark | `tinyc -O2` (Mcyc) | `gcc -O3` (Mcyc) | `clang -O3` (Mcyc) | `-O2` / gcc | `-O2` / clang | `tinyc` Mins | `clang` Mins | Status |
|---|---:|---:|---:|:---:|:---:|---:|---:|:---:|
| fib | **50.0** | 53.4 | 107.9 | **0.935×** | **0.463×** | 308.7 | 461.7 | OK |
| interp | **103.8** | 126.9 | 170.8 | **0.818×** | **0.608×** | 734.9 | 999.0 | OK |
| matmul | **188.5** | 197.9 | 198.5 | **0.953×** | **0.950×** | 328.5 | 486.3 | OK |
| qsort | **648.0** | 836.0 | 649.6 | **0.775×** | **0.998×** | 746.5 | 628.0 | OK |
| sieve | **223.1** | 254.4 | 248.1 | **0.877×** | **0.899×** | 856.0 | 1052.9 | OK |
| **CoreMark** | **792.9** | 854.8 | 858.5 | **0.928×** | **0.924×** | 3019.8 | 3121.0 | OK |
| **Lua 5.4.7** | **1484.8** | 1625.4 | 1566.1 | **0.914×** | **0.948×** | 9209.4 | 8924.2 | OK |
| **SQLite 3.46.1** | **1276.4** | 1343.8 | 1280.7 | **0.950×** | **0.997×** | 3620.5 | 3657.9 | OK |

All **8/8 benchmarks** beat both Apple Clang 17 (`-O3 -march=native`) and GNU GCC 16.2 (`-O3 -mcpu=native`) on Apple M4 Max. On a quiet machine, wall-clock times correspond to ~0.014s (`fib`), ~0.030s (`interp`), ~0.041s (`matmul`), ~0.149s (`qsort`), ~0.054s (`sieve`), ~0.185s (`CoreMark`), ~0.363s (`Lua`), and ~0.32–0.35s (`SQLite`).

### Where Remaining Headroom Lives (macOS arm64)
- **SQLite 3.46.1 (~0.97–1.00× clang):** `tinyc` already beats Clang on `CREATE INDEX`, `q1`, `q2` (`GROUP BY`), `q3`, and `q4`, with ~37M fewer retired instructions overall. The remaining ~5 ms gap vs Clang is concentrated in the `INSERT` phase (`sqlite3_str_vappendf`, `sqlite3_bind_*` callee-saved frames, and `insertCellFast` / `allocateSpace`).
- **Lua 5.4.7 (~0.95× clang):** `tinyc` beats Clang on cycles via threaded switch dispatch (`thread_jtab_dispatch`), while retiring ~3% more instructions (`9209M` vs `8924M`) inside `luaV_execute`.

---

## 4. Current Baseline on `main` (Linux x86-64)

Measured with `tinyc_native_opt` (`-O3 -flto`), `clang` 20.1.8, and `gcc` 14.3.0 (median of 3 runs):

### Compile Time (default `-O0` in all compilers)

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

### Where the Remaining ~2–14% Gap Lives (Linux x86-64)
- **CoreMark (1.02× clang):** `core_list_mergesort` and `core_state_transition` hot loop spills and branch layout.
- **SQLite 3.46.1 (1.12× clang):** `sqlite3VdbeExec` giant switch dispatch, register pressure in large functions, and alias-aware load/store forwarding.
- **Lua 5.4.7 (1.14× clang):** `luaV_execute` interpreter dispatch loop (register pressure around `pc`/`base`/`ci`/`k`, indirect jump overhead, `TValue` field accesses).

---

## 5. Why the `x64.*` MLIR Dialect Has ~0% `-O0` Compile-Time Overhead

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
