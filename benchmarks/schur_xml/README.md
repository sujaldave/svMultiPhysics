# MueLu XML overrides for the pressure Schur AMG

The BIPN pressure CG preconditioner (`<CG_Preconditioner>trilinos-schur-amg`)
is one MueLu V-cycle on `S0 = L + BᵀB`. Its parameters can now be changed from
an XML file, without rebuilding, like `mueluOptions.xml` does for the generic
MueLu path.

## Usage

Put `schurMueluOptions.xml` in the case (run) directory, or name any file with
`SV_TRILINOS_SCHUR_XML=path/to/file.xml`. A named file that is missing or
cannot be parsed is an error. A missing default file means "no overrides".
`mueluOptions.xml` is not read by the Schur AMG: it remains for the generic
`trilinos-ml` solves (FSI, solid, momentum), whose matrices are different.

```xml
<ParameterList name="MueLu">
  <Parameter name="multigrid algorithm" type="string" value="sa"/>
  <Parameter name="aggregation: drop tol" type="double" value="0.02"/>
  <Parameter name="smoother: type" type="string" value="CHEBYSHEV"/>
  <ParameterList name="smoother: params">
    <Parameter name="chebyshev: degree" type="int" value="1"/>
  </ParameterList>
</ParameterList>
```

A full Stratimikos file (for example MueLu's `example/basic/mg-gpu.xml`) also
works: its `Preconditioner Types` → `MueLu` sublist is used and the Belos part
is ignored. The CG tolerance and iteration limit still come from `solver.xml`.

### How the file combines with the built-in list

The file **overrides** the built-in list, which is itself set by the
`SV_TRILINOS_SCHUR_*` variables (unsmoothed aggregation 3–12, two Jacobi sweeps
damped by 1.8/λ, KLU coarse ≤ 200 rows, ≤ 10 levels, RP reuse). Unlisted
parameters keep their built-in values.

- Sublists merge: `smoother: params` with only `relaxation: sweeps` keeps the
  built-in Jacobi damping. `level N` sublists work as in the MueLu guide (§5.1).
- If the file changes the smoother (its `smoother: type`, its `relaxation: type`,
  or any `smoother: pre/post ...`), all built-in smoother parameters are dropped.
  A Jacobi damping factor therefore never reaches a Chebyshev or Gauss-Seidel
  smoother. A changed `coarse: type` likewise drops the built-in `coarse: params`.
- `reuse: type` RAP and full are rejected: they keep coarse matrices from an
  older Jacobian. Hierarchies built without transfer reuse
  (`SV_TRILINOS_SCHUR_REUSE=fresh`) always use none.
- MueLu validates every name. A misspelled parameter stops the run with
  MueLu's message.
- The file is read once per run. Its content hash is part of the hierarchy
  signature.
- Rank 0 prints `[SchurAMG] MueLu overrides from ...` once.
- With `SV_TRILINOS_AMG_DETAILS=1`, the merged list and the hierarchy
  (levels, operator complexity, per-level smoothers) are printed at each build.

CG needs a symmetric positive definite preconditioner. Use Jacobi, Chebyshev,
symmetric Gauss-Seidel, or forward-then-backward Gauss-Seidel as pre/post
smoothers, not one-directional Gauss-Seidel.

## Sweep

`configs/*.xml` are the candidates and `variants.txt` lists the runs: a label,
a config (or `-`), and optional `SV_TRILINOS_*` settings.

```sh
# local (1 rank, iliac); SVMP_STEPS, SVMP_VARIANTS, SVMP_REPEAT, SVMP_CASES optional
SVMP_STEPS=10 benchmarks/schur_xml/run_sweep.sh local build/benchmarks/schur-xml-cpu
# one A40 on Sherlock, iliac (20 steps) + 1M-tet pipe (10 steps), from the repo root
sbatch benchmarks/schur_xml/sherlock_a40.sbatch
```

The output has the same layout as `benchmarks/gpu_options`. `report.md` is
written by `benchmarks/gpu_options/summarize.py --reference-fluid baseline`.
Use a Python with VTK, such as `/opt/homebrew/bin/python3` here, to fill the
field-difference column.

## CPU results (2026-11-19)

Setup:
- Apple M4 Pro, Trilinos 16.2 with Kokkos SERIAL;
- iliac artery, 10 steps, 1 MPI rank;
- resistance GMRES, Kokkos assembly.

All runs took 93 Newton iterations with 0 CG failures. Final fields agree
with the baseline to ≤ 3.4e-13 relative L2. Rerunning the baseline and
`sa_cheb2_drop` reproduced their wall times within 1%.

| Variant | Wall s | Speedup | CG iters | CG/call | µs/CG iter | CG s | AMG setup s |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline (built-in) | 71.9 | 1.00 | 25863 | 71.2 | 2007 | 51.9 | 0.38 |
| **sa_cheb1_drop** | **38.7** | **1.86** | 13677 | 37.7 | 1289 | 17.6 | 1.70 |
| sa_jacobi1_drop + `SCHUR_DAMPING=power` | 39.0 | 1.84 | 13845 | 38.1 | 1296 | 17.9 | 1.43 |
| sa_cheb1_drop_2lev | 39.1 | 1.84 | 13411 | 36.9 | 1306 | 17.5 | 1.65 |
| sa_cheb2_drop_2lev | 45.2 | 1.59 | 10651 | 29.3 | 2197 | 23.4 | 1.84 |
| sa_cheb2_drop | 46.1 | 1.56 | 10928 | 30.1 | 2243 | 24.5 | 1.70 |
| env_power1_2lev (Oct 31 A40 best) | 48.4 | 1.49 | 24807 | 68.3 | 1148 | 28.5 | 0.59 |
| sa_cheb2_drop_r20 | 48.3 | 1.49 | 11786 | 32.5 | 2255 | 26.6 | 1.72 |
| sa_cheb2_drop05 | 48.5 | 1.48 | 11870 | 32.8 | 2278 | 27.0 | 1.69 |
| mg_gpu (MueLu example / your mueluOptions.xml) | 49.2 | 1.46 | 12333 | 34.0 | 2187 | 27.0 | 2.33 |
| sa_cheb2 | 51.0 | 1.41 | 13158 | 36.2 | 2201 | 29.0 | 2.12 |
| sa_cheb2_agg_big | 51.7 | 1.39 | 13938 | 38.4 | 2153 | 30.0 | 1.96 |
| sa_jacobi | 55.1 | 1.31 | 15426 | 42.5 | 2175 | 33.6 | 1.65 |
| jacobi1 | 57.9 | 1.24 | 32176 | 88.6 | 1167 | 37.6 | 0.40 |
| power_jacobi2 | 67.7 | 1.06 | 23259 | 64.1 | 2026 | 47.1 | 0.58 |
| unsm_2lev_cheb2 | 67.8 | 1.06 | 22440 | 61.8 | 2080 | 46.7 | 0.91 |
| sa_cheb2_drop10 | 68.2 | 1.05 | 19365 | 53.3 | 2405 | 46.6 | 1.66 |
| unsm_cheb2 | 69.0 | 1.04 | 23568 | 64.9 | 2051 | 48.4 | 0.85 |
| w_cycle | 70.7 | 1.02 | 24528 | 67.6 | 2049 | 50.3 | 0.39 |
| half_transfers | 72.2 | 1.00 | 25863 | 71.2 | 2012 | 52.0 | 0.38 |
| setup_triple | 73.7 | 0.98 | 25895 | 71.3 | 2045 | 53.0 | 0.41 |
| agg_big | 75.0 | 0.96 | 26889 | 74.1 | 2026 | 54.5 | 0.39 |
| unsm_cheb3 | 80.8 | 0.89 | 19977 | 55.0 | 2976 | 59.5 | 0.86 |

What this shows:

- **Smoothed aggregation is the main lever.**
  - Unsmoothed aggregation with Chebyshev or a W cycle stays at 55–68 CG/call.
  - SA alone (`sa_jacobi`) reaches 42.5. SA with Chebyshev and weak-connection
    dropping (tol 0.02, filtered prolongator smoothing) reaches 30.
  - Drop tol 0.05 is slightly worse than 0.02, and 0.10 loses most of the gain.
  - SA's denser coarse operators barely change the cost of one CG iteration:
    the fine level dominates, with operator complexity 1.01 against 1.03.
- **One smoother application per side is enough.** Chebyshev degree 1, or one
  Jacobi sweep with power-iteration damping, gives 25% more CG iterations than
  degree 2 but costs 42% less per iteration.
- **Setup time rises with SA**, but stays at 4% of CG time:
  1.4–1.7 s against 0.4 s over 93 Jacobians.
- **No effect:**
  - `transfers: half precision` (bitwise-identical result; this build has no
    float instantiation);
  - `rap: triple product` / implicit transpose with unsmoothed aggregation;
  - larger aggregates.

**What may not carry over to the GPU:**
- **Iteration counts:** these should mostly transfer, since one rank on the CPU
  builds the same single-rank hierarchy as one GPU.
- **Cost per iteration:** this will not transfer. On the A40, kernel launches
  and reductions are a larger share of each iteration, which favors fewer
  iterations, so Chebyshev degree 2 may win there.
- **SA setup:** it adds a sparse matrix product per level on the device.

The Sherlock sweep measures all of these on both cases.
