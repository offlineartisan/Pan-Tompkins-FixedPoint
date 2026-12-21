# FLOW_LEDGER — `pan_tompkins` (`hooman650/Pan-Tompkins-FixedPoint`)

- **Slug**: `pan_tompkins`
- **Upstream**: `https://github.com/hooman650/Pan-Tompkins-FixedPoint` @ `233cec0a3b9bc57f2e64bf34bdf19649a2681375` (MIT)
- **Domain**: Biomedical ECG Fixed-Point QRS Complex Detector
- **GUI in scope**: No (headless DSP library + GEDK pure-Rust workspace pinning `gedk` with `default-features = false`)
- **Locked Contract**:
  - **Regime A** (`0 LSB` exact integer parity across all 14 `i32` output fields per sample vs upstream `PanTompkins.c` Direct Form II `FILTER_FORM=2` on all 5 frozen vectors: `ecg_real` 13,080 samples / 71 beats, `impulse` 2,048, `silence` 2,048, `extreme_swings` 4,096 / 55 beats, `synthetic_qrs_100k` 100,000 / 622 beats).
  - **Additional proved safety guarantees**: zero-drift exact fixed-point telescoping moving-window sum (`MVA_BUFFER_SIZE=30`, `acc ≡ list_sum`), zero UB (replacing upstream's UBSan negative left-shift at `PanTompkins.c:467` with exact two's-complement arithmetic), zero division-by-zero (fixing upstream's `RR_M < Fs` HR bug cleanly), and zero runtime bounds checks on ring indices.
- **Oracle**: Frozen in `dsp_flow/pan_tompkins/oracle/` (`sha256sums.txt` verified twice; `ecg_real` verified 0 mismatches across 13,080×11 rows vs upstream `output.csv`).
- **Subsystems**:
  1. `preproc` — Fixed-point LP (`LP_BUFFER_SIZE=12`), HP (`HP_BUFFER_SIZE=32`), 5-point derivative (`DR_BUFFER_SIZE=4`), saturating squaring (`SQR_LIM_VAL=256`, `SQR_LIM_OUT=30000`), and telescoping moving-window integrator (`MVA_BUFFER_SIZE=30`, `MVA_LIM_VAL=32000`)
  2. `detector` — Peak detectors (`PeakDtcI`, `PeakDtcBP`, `PeakDtcDR`), adaptive thresholds (`UpdateThI`, `UpdateThF`), RR averaging (`UpdateRR`), T-wave & search-back state machine
  3. `opt_pipeline` — Roofline-optimized fused block preprocessing + zero-branch bitmask/telescoping kernel

## Stage Status
- Stage 1 (Oracle & Contract): **DONE** ([stage1-oracle: pan\_tompkins](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Aoracle-pan-tompkins-1))
- Stage 2–6: **DONE** ([rattle-dsp-flow: pan\_tompkins (Stages 2-6)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Aimpl-pan-tompkins-flow-1); Lead-audited via `./dsp_flow/pan_tompkins/check` exit `0`, 0 axioms confirmed)

## Proved Crates, Formal Theorems & Planted-Bug Audit (0 Axioms)
All 4 crates are `proved = True`, `#![total]`, **0 axioms**:
- `//pan_tompkins/preproc:pt_preproc` — Exact DF-II LP/HP/Deriv/SQR/MVA transitions, unconditional `u32` & conditional `u16` telescoping MVA sum (`acc ≡ list_sum buf`, `0` drift forever).
- `//pan_tompkins/detector:pt_detector` — `#![total]` panic/overflow-free `PeakDtc{BP,DR,I}`, exact `ThI1`/`ThF1` bounds, RR ring bounds (`< 8`), divide-by-zero-free `hr_bpm_safe`.
- `//pan_tompkins/opt_pipeline:pt_opt_pipeline` — Power-of-2 bitmask rings, Pattern 5 `mva32_telescoping`, exact reciprocal `/30` (`(x * 34953) >> 20 ≡ x / 30` for `x ≤ 65535`), L1-tiled AVX2 `i16x16`/`i32x8` kernels, `process_block_opt`.
- `//pan_tompkins:pt_bridge` + `libpan_tompkins_rattle.so` (`o3 = True, whole_program = True`, `-fuse-ld=bfd`).

**Planted-bug rejections verified (all restored & re-passed)**:
- `pt_preproc`: `mva_telescoping_step` `+ 1` drift -> Bazel exit `1` (`zero_drift` rejected).
- `pt_detector`: `compute_th_i` `th1 >> 2` -> Bazel exit `1` (`th2 ≡ th1 / 2` rejected).
- `pt_opt_pipeline`: `div30_fast` `34953 -> 34952` -> Bazel exit `1` (`omega` rejected).

**`objdump -d` Audit (`libpan_tompkins_rattle.so`)**:
- **`0` `ud2` traps** and **`0` hardware `div`/`idiv`** instructions across all Pan-Tompkins Rattle functions (`lp_tile_opt`: 328 insns, 87 SIMD; `hp_tile_opt`: 399 insns, 49 SIMD; `deriv_sqr_tile_simd`: 376 insns, 77 SIMD; `mva_tile_opt`: 360 insns; `process_block_opt`: 702 insns, 173 SIMD).

## Bucket A vs. Bucket B Triage
- **Bucket A (backported to zero-Rattle pure Rust)**: L1-resident `TILE=512` stack tiling, power-of-2 bitmask rings + direct bulk lookback, LP state-space difference recurrence, fused `Deriv+SQR`, division-free exact reciprocal `div30_fast`, decoupled event-run detector.
- **Bucket B (Rattle-only)**: 0-axiom AnTT + `x86-model` verification (`#![total]`, `0 ud2`, `mva32_telescoping`, exact `/30` proof) + safe verified `core::simd` (`i16x16`/`i32x8`) without `unsafe`.

## 3-Way Pinned Benchmark (`taskset -c 0`, 15 Seeded-Shuffled Rounds, Seed 42)
Raw data: `dsp_flow/pan_tompkins/bench/{timings.csv,run.json}`. All 3 builds matched all 5 frozen vectors (`6,791,232` B, `0` differing bytes, `0` MVA drift over 100k samples).

| Workload | `gedk-rust-orig` med (`ns/samp`) | `gedk-rattle-opt` med (`ns/samp`) | `gedk-rust-backport` med (`ns/samp`) | `opt` vs `orig` | `backport` vs `orig` | Capture % |
|---|---:|---:|---:|---:|---:|---:|
| `preproc` (100k) | `5.285` | `2.088` | `1.826` | **`2.53×`** | **`2.90×`** | `108.2%` |
| `detector` (100k) | `4.725` | `2.866` | `2.727` | **`1.65×`** | **`1.73×`** | `107.5%` |
| `e2e_qrs_100k` (100k) | `10.028` | `4.859` | `4.438` | **`2.06×`** | **`2.26×`** | `108.1%` |
| `e2e_ecg_real` (13,080) | `10.127` | `5.250` | `4.614` | **`1.93×`** | **`2.19×`** | `113.0%` |

- **Gap attribution**: Pure-Rust backport captures `107.5%–113.0%` of Rattle's speedup (`2.26×` on `e2e_qrs_100k`); the `0.14–0.42 ns/sample` edge of backport comes from LLVM auto-vectorization + avoiding `pt_bridge` FFI ring pack/unpack (~`0.1–0.2 ns/sample`), while `gedk-rattle-opt` retains full Bucket B formal 0-axiom verification (`0 ud2`).

## Stage 6 Verification
- `./dsp_flow/pan_tompkins/check` exited `0` (Bazel `3/3`, 0 axioms, `cargo fmt --check`, default pure-Rust + `--features rattle`, `25/25` `cmp` parity across all 5 `PAN_TOMPKINS_RATTLE` selectors `rust`/`preproc`/`detector`/`all`/`opt`).
