# FLOW_LEDGER — `fusion_ahrs` (`xioTechnologies/Fusion`)

- **Slug**: `fusion_ahrs`
- **Upstream**: `https://github.com/xioTechnologies/Fusion` @ `1c688c3e924e22b3173c4475b334a9f2cf48f551` (MIT)
- **Domain**: Robotics / IMU Attitude & Heading Reference System (Revised Madgwick AHRS, Stationary Gyro Bias, Tilt-Compensated Compass, Quaternion Math)
- **GUI in scope**: No (headless DSP library + GEDK pure-Rust workspace pinning `gedk` with `default-features = false`)
- **Locked Contract**:
  - **Regime B + C**:
    - Exact bit-level `f32` (`0 ULP` between pure-Rust and Rattle kernels; `0 ULP` vs C oracle on algebraic vector/quaternion/bias/fast-inv-sqrt steps and `≤ 1e-5` on `atan2f`/`asinf` Euler/compass outputs) across all 5 frozen suites (`sensor_data` 13,514 frames, `silence` 1,024, `overrange_impulse` 1,024, `mag_rejection` 2,048, `long_horizon` 50,000).
    - **Regime C formal guarantees (0 axioms)**: `#[total]` panic-free state ticks, `IsFinite`/`NotNan` quaternion/vector/bias outputs under bounded IMU inputs (including zero-vector degenerate safety), and proved quaternion algebraic identities (unit-norm & conjugate/rotation laws over `ℚ` via `ZRing` / rational reflection).
- **Oracle**: Frozen in `dsp_flow/fusion_ahrs/oracle/` (`sha256sums.txt` verified twice, 0 NaN/Inf across all 67,610 frames, `|q| ∈ [1.0001187, 1.0006444]` matching `FusionFastInverseSqrt`).
- **Subsystems**:
  1. `quat_math` — Vector/quaternion algebra, `fast_inv_sqrt`, cross/dot/norm, quaternion multiply & Euler/linear/earth accel projections
  2. `bias_ahrs` — `FusionBias` stationary gyro bias filter + `FusionAhrs` update loop (startup, overrange, accel/mag rejection & recovery) + `FusionCompass`
  3. `opt_ahrs` — Roofline-optimized coarse-grained block AHRS+Bias kernel (branchless / zero-alloc / SIMD batching across multi-IMU or fused block stepping)

## Stage Status
- Stage 1 (Oracle & Contract): **DONE** ([stage1-oracle: fusion\_ahrs](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Aoracle-fusion-ahrs-1))
- Stage 2–6: **DONE** ([rattle-dsp-flow: fusion\_ahrs (Stages 2-6)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Aimpl-fusion-ahrs-flow-1); Lead-audited via `./dsp_flow/fusion_ahrs/check` exit `0`, 0 axioms confirmed)

## Proved Crates, Formal Theorems & Planted-Bug Audit
All 4 crates are `proved = True`, `#![total]`, **0 axioms**:
- `//fusion_ahrs/quat_math:quat_math` — Total binary32 `fast_inv_sqrt`, vector/quaternion ops, `vec_normalise_safe`, `clamp_unit` (`IsFinite`/`NotNan`/`UnitBounded`), `half_gravity`, `half_west`, `linear_accel`, `earth_accel`, `project_accel_block`, plus **15 mechanized 0-axiom AnTT theorems** in `proofs/QuatTheorems.antt` (`quat_mul_norm_sq_{q,z}`, `quat_conj_involutive_{q,z}`, `quat_conj_mul_{q,z}`, `quat_mul_assoc_{q,z}`, `quat_mul_conj_norm_q`, `vec_cross_ortho_{left,right}_{q,z}`, `vec_cross_anticomm_{q,z}`, `vec_lagrange_identity_{q,z}`).
- `//fusion_ahrs/ahrs_core:ahrs_core` — `clamp_i32`, `bias_update`, `residual`, `ahrs_update` (inductive `AhrsStateValid`), `process_core_block`, `process_telemetry_alg_block`.
- `//fusion_ahrs/opt_ahrs:opt_ahrs` — NWU-specialized CSE-fused `opt_process_core_block` / `opt_process_telemetry_alg_block` + safe verified 256-bit `f32x8` SoA 8-IMU bank `opt_process_bank8_core`.
- `//fusion_ahrs:fusion_bridge` + `libfusion_ahrs_rattle.so` (`o3 = True, whole_program = True`, `-fuse-ld=bfd`).

**Planted-bug rejections verified (all restored & re-passed)**:
- `quat_math`: `clamp_unit` upper bound `1.0 -> 2.0` -> Bazel exit `1` (`UnitBounded` type mismatch).
- `ahrs_core`: `clamp_i32` upper branch `max -> value` -> Bazel exit `1` (`returns-clause-hi`).
- `opt_ahrs`: removing `clamp_i32` on `acc_trig` -> Bazel exit `1` (`loop-i-preserved` failed).

**`objdump -d` & 50k Long-Horizon Audit**:
- `0` `ud2` traps across every proved kernel; `opt_process_bank8_core` = 1,142 insns (`589` `ymm` AVX2 ops, `0` `ud2`).
- 50,000-frame `long_horizon`: `|q| ∈ [1.000121428, 1.000129800]`, `0` NaN/Inf, `0 ULP` algebraic & `0.000e0` trig diff vs C oracle.

## Bucket A vs. Bucket B Triage
- **Bucket A (backported to zero-Rattle pure Rust)**: Register-hoisted state + L1d settings, hoisted NWU specialization, cold-outlined `residual_ge90_cold`, quaternion-product CSE, runtime-dispatched AVX2 SoA `bank8_core`.
- **Bucket B (Rattle-only)**: 15 mechanized 0-axiom AnTT theorems + `clamp_unit` `UnitBounded` + inductive `AhrsStateValid`, statically discharged bounds/overflow (`0` `ud2` without `unsafe`), safe verified `f32x8` SIMD.

## 3-Way Pinned Benchmark (`taskset -c 0`, 15 Seeded-Shuffled Rounds, Seed 42)
Raw data: `dsp_flow/fusion_ahrs/bench/{timings.csv,run.json}`. Parity hash `35aec9b7d8a64f60` exact across all 3 builds (`0 ULP`, `0` NaN/Inf).

| Case | `gedk-rust-orig` med (p99) ns/op | `gedk-rattle-opt` med (p99) ns/op | `gedk-rust-backport` med (p99) ns/op | `opt` vs `orig` | `backport` vs `orig` | Capture % |
|---|---:|---:|---:|---:|---:|---:|
| `full_pipeline` (135,140 ops) | 137.72 (405.34) | 137.56 (140.37) | 132.36 (140.45) | 1.00× | 1.04× | >100% |
| `core_block` (200,000 ops) | 47.42 (48.31) | **45.78** (46.36) | 46.80 (52.61) | **1.04×** | 1.01× | 37.9% |
| `bank8_core` (432,448 IMU-frames) | 43.46 (220.90) | **7.19** (7.39) | **6.20** (7.65) | **6.05×** | **7.01×** | **102.7%** |

- **Gap attribution**: `core_block` favors `rattle-opt` (`-1.02 ns/op`, tighter p99) via Bucket B bounds/overflow elision (`0` `ud2`); `bank8_core` favors `backport` by `0.99 ns/op` (`_mm256_srai_epi32` vs safe `f32x8` bitcast shift); `full_pipeline` is ~75% host `libm` trig (`atan2f`/`asinf`).

## Stage 6 Verification
- `./dsp_flow/fusion_ahrs/check` exited `0` (Bazel 3/3 tests, `cargo fmt --check`, pure-Rust + `--features rattle` tests, all 5 `FUSION_AHRS_RATTLE` selectors `rust`/`quat`/`ahrs`/`all`/`opt`).
