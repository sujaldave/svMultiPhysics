# Trilinos Linear Solver Implementation

Developer guide for the Trilinos-based parallel linear solver used in svMultiPhysics.

| Section | Contents |
|---|---|
| [User guide](#user-guide) | Solvers, preconditioners and input examples |
| [Navier-Stokes bi-partition solver](#navier-stokes-bi-partition-solver-and-resistance-preconditioner) | The solver for `LS type="NS"` |
| [Kokkos element assembly](#kokkos-element-assembly) | Assembly of the volume terms on the CPU or on the GPU |
| [Environment options](#environment-options) | Switches and printed statistics |
| [GPU build and run](#gpu-build-and-run) | NVIDIA GPUs |
| [Tests and known limits](#tests-and-known-limits) | What is tested and what is not |
| [Key Data Structures](#key-data-structures) and all sections after it | For developers |

## Overview

This implementation uses the **Trilinos** framework (specifically **Tpetra**, **Belos**, **Ifpack2**, and **MueLu** packages) to solve large-scale sparse linear systems arising from finite element discretizations in parallel MPI environments. For detailed instructions on the Trilinos build used for this project, please refer to the svMultiPhysics/Docker/ubuntu/dockerfile. The instructions found in the dockerfile can be easily adapted for a Linux--based installation. For NVIDIA GPUs, see [GPU build and run](#gpu-build-and-run).

**Files** (in this directory):

| Files | Purpose |
|---|---|
| `TrilinosLinearAlgebra` | Interface that the rest of svMultiPhysics uses |
| `trilinos_impl` | Type definitions, the `Trilinos` struct, and the solve of one matrix with all unknowns ("monolithic" solve) |
| `TrilinosAssembly`, `TrilinosDeviceAdditions.h` | Maps, graphs and communication plans; addition of element matrices |
| `TrilinosKokkosAssembly`, `TrilinosKokkosDriver.hpp`, `TrilinosKokkosPhysics.h`, `TrilinosKokkosFluid.cpp`, `TrilinosKokkosHeatF.cpp`, `kernels/` | Element loops with Kokkos |
| `TrilinosBipartitionNS` | Navier-Stokes bi-partition solver |
| `TrilinosNSBlockOperators` | Velocity and pressure blocks of this solver, and its operators |
| `TrilinosResistanceOperator`, `TrilinosLowRankUpdate` | Terms of the coupled outlets: the preconditioner, and the product of all outlets in one step |
| `TrilinosPreconditionerFactory` | Preconditioners of the bi-partition solver, with the algebraic multigrid (AMG) for the pressure |
| `TrilinosSolverOptions` | Environment options |

## User guide
The Trilinos interface of svMultiPhysics allows users to select linear solvers and preconditioners from the Trilinos linear algebra package for solving large-scale sparse linear systems. This section describes the solvers and preconditioners available through the interface, using the exact names that can be specified in the input .xml file. The linear solvers available are:
- `GMRES`: Generalized Minimal Residual method, a robust and widely used Krylov--subspace solver suitable for general non-symmetric sparse systems. It is typically used for CFD and FSI applications due to its stability and flexibility.
- `CG`: Conjugate Gradient method, designed for symmetric positive-definite systems. Within svMultiPhysics, this method should be used for solving the mesh motion equation in the FSI ALE framework, where the system satisfies these mathematical properties.
- `BiCGS`: Bi--Conjugate Gradient Stabilized, an iterative solver for general non--symmetric problems. It is often used when GMRES becomes too expensive (e.g., due to memory growth with restart size).
- `NS`: the Navier-Stokes bi-partition solver, for equations with velocity and pressure. See [its section](#navier-stokes-bi-partition-solver-and-resistance-preconditioner) for the input parameters.

The preconditioners available are:
- `trilinos-diagonal`: the simplest option, performing a row and column scaling using the inverse square root of the diagonal entries. This preconditioner is inexpensive and can be useful for mildly ill-conditioned systems.
- `trilinos-blockjacobi`: applies block-Jacobi scaling using the diagonal block submatrices. This often provides better conditioning than simple diagonal scaling, especially for block-structured systems.
- `trilinos-ilu`: computes an Incomplete LU (ILU) factorization within an additive Schwarz framework. The ILU has no additional fill beyond the original sparsity pattern, making it relatively efficient while still improving solver robustness.
- `trilinos-ilut`: similar to ILU but with a controlled threshold (set to 1.0e-2) that determines the amount of fill. A lower threshold generates a more accurate (but more expensive) preconditioner. Implemented using the additive Schwarz method.
- `trilinos-riluk0`: a reduced ILU(0) factorization with no fill. Implemented with additive Schwarz. It is fast to compute and is typically an excellent choice for FSI problems using velocity--based structural formulations (`ustruct` equation for solid).
- `trilinos-riluk1`: similar to riluk0 but includes one level of fill, improving accuracy at the cost of additional computation.
- `trilinos-ml`: an algebraic multigrid (AMG) preconditioner from the MueLu package. This is generally the preferred choice for displacement--based structural problems in FSI (`struct` equation), and it has also proven effective for large--scale CFD systems. AMG preconditioners can be expensive to build but scale very well for large problems, making them ideal for high-resolution simulations.
- `trilinos-resistance`: the inverse (Sherman-Morrison formula) of the terms that coupled resistance outlets add to the matrix. Use it as `<GMRES_Preconditioner>` of the `NS` solver, or as `<Preconditioner>` of `GMRES`.
- `trilinos-schur-amg`: an algebraic multigrid for the pressure equation of the `NS` solver. It is accepted only as `<CG_Preconditioner>` of that solver.

### Example: scalar transport
```xml
<LS type="GMRES">
  <Linear_algebra type="trilinos">
    <Preconditioner> trilinos-diagonal </Preconditioner>
  </Linear_algebra>
  <Tolerance> 1e-4 </Tolerance>
  <Max_iterations> 1000 </Max_iterations>
  <Krylov_space_dimension> 300 </Krylov_space_dimension>
</LS>
```
With flow, the matrix of the scalar transport equation is not symmetric. `CG` is made for symmetric matrices, so it can fail. Use it only if you made sure that it converges in your case.

In `GMRES`, `CG` and `BiCGS`, `Max_iterations` is the number of Krylov iterations. In the in-house `GMRES` (`fsils`) it is the number of restart cycles, so the same value permits much more work there.

### Notes on the trilinos-ml
AMG can be extremely powerful, but only when configured appropriately for the specific PDE, mesh size, and physical model. Because of the large number of tunable parameters and because optimal settings differ between CFD, FSI, and structural mechanics, exposing everything through the standard .xml input file would be cumbersome and hard--coding problem specific AMG parameters in the source code requires solver rebuilding everytime a change is implemented.
Instead, svMultiPhysics allows a dedicated AMG parameters file, letting advanced users:
- override defaults (hard--coded in the solver already) for smoother and coarsening choices
- tailor AMG behavior to their problem class
- experiment with performance tuning without modifying the main simulation input files

This approach keeps the main input format clean while still providing expert--level control for those who need it. In order to use the AMG parameters from file, a file named exactly `mueluOptions.xml` must be in the same folder where the simulation input file is. An example `mueluOptions.xml` file is included in the svMultiPhysics/Code/Source/solver directory.

Only the monolithic solvers (`GMRES`, `CG`, `BiCGS`) read this file. The `NS` solver has its own AMG settings: fixed ones for `trilinos-ml`, and the file `schurMueluOptions.xml` or the [environment options](#environment-options) for `trilinos-schur-amg`.

---

## Navier-Stokes bi-partition solver and resistance preconditioner

With `LS type="NS"` and Trilinos linear algebra, the fluid equation is solved by the Trilinos counterpart of the bi-partition solver of FSILS (`linear_solver/ns_solver.cpp`, reference [1]). The linear system of one Newton iteration has a momentum equation and a continuity equation:

$$
A_m U + B P = R_m, \qquad C U + L P = R_c
$$

$A_m$ is the velocity block $A$ plus the terms of the coupled outlets. The solver divides this system into smaller systems that are easier to solve. Each outer iteration has four steps:

| Step | Method | System |
|---|---|---|
| 1. Velocity, first guess | GMRES with `<GMRES_Preconditioner>` | $A_m U = R_m$ |
| 2. Pressure | CG with `<CG_Preconditioner>` | $(L + B^T Q_R B) P = R_c - C U$ |
| 3. Velocity, corrected | GMRES with `<GMRES_Preconditioner>` | $A_m U = R_m - B P$ |
| 4. Sum of all directions so far | Least squares (one small dense system) | Smallest residual of both equations |

In these steps, $R_m$ and $R_c$ are the residuals that are left after the previous outer iteration (in the first iteration, the right-hand side). $Q_R$ is the resistance preconditioner described below.

The input parameters are the same as for the FSILS solver. This example has the tolerances and the iteration limits of reference [1]:

```xml
<LS type="NS">
  <Linear_algebra type="trilinos">
    <GMRES_Preconditioner> trilinos-resistance </GMRES_Preconditioner>
    <CG_Preconditioner> trilinos-schur-amg </CG_Preconditioner>
  </Linear_algebra>
  <Max_iterations> 10 </Max_iterations>
  <Tolerance> 0.4 </Tolerance>
  <NS_GM_max_iterations> 2 </NS_GM_max_iterations>
  <NS_GM_tolerance> 0.01 </NS_GM_tolerance>
  <NS_CG_max_iterations> 500 </NS_CG_max_iterations>
  <NS_CG_tolerance> 0.2 </NS_CG_tolerance>
  <Krylov_space_dimension> 100 </Krylov_space_dimension>
  <Absolute_tolerance> 1e-17 </Absolute_tolerance>
</LS>
```

| Parameter | Meaning |
|---|---|
| `Max_iterations`, `Tolerance` | Largest number of outer iterations, and relative tolerance for both equations together |
| `NS_GM_max_iterations`, `NS_GM_tolerance` | Momentum GMRES (steps 1 and 3): largest number of restart cycles, and relative tolerance |
| `Krylov_space_dimension` | GMRES iterations in one cycle. In the example, each GMRES solve does at most 2 x 100 iterations |
| `NS_CG_max_iterations`, `NS_CG_tolerance` | Pressure CG (step 2): largest number of iterations, and relative tolerance |
| `Absolute_tolerance` | Absolute tolerance of all three solvers. The default is 1e-10. The small value in the example makes sure that only the relative tolerances have an effect |

These tolerances are large on purpose, because the next Newton iteration corrects the error that is left. Make sure that Newton converges in your case (see `histor.dat`).

**Momentum preconditioner (`GMRES_Preconditioner`).** Permitted: `trilinos-diagonal` (default), `trilinos-blockjacobi`, `trilinos-ilu`, `trilinos-ilut`, `trilinos-riluk0`, `trilinos-riluk1`, `trilinos-ml`, `trilinos-resistance`. With coupled outlets, use `trilinos-resistance`. Each outlet $f$ with resistance $R_f$ adds the dense term $R_f S_f S_f^T$ to the momentum equation. This term is not stored in the sparse matrix, so a preconditioner that is computed from the matrix does not contain it. `trilinos-resistance` contains it. After the Jacobi scaling, the diagonal of the matrix is 1, so this preconditioner is the inverse of the identity matrix plus the outlet terms, as in FSILS (reference [2]):

$$
Q_R x = x - \sum_f \frac{\mathrm{sign}(R_f)}{1 + R_f \lVert S_f \rVert^2} p_f (d_f^T x)
$$

$S_f$ is the integral of the shape functions times the normal vector of the outlet, $p_f = \sqrt{|R_f|} S_f$ is the pressure load, and $d_f$ is the derivative of the flow rate. These vectors have the same Jacobi scaling as the matrix. Without coupled outlets, $Q_R$ changes nothing. See `TrilinosResistanceOperator.h`.

**Pressure preconditioner (`CG_Preconditioner`).** Permitted: the same names, but not `trilinos-resistance`, which acts on velocities. In addition: `trilinos-schur-amg`, a MueLu AMG of the matrix $L + B^T B$. Use this one for all but the smallest meshes. Its number of CG iterations increases only slowly with the mesh size. With `trilinos-diagonal` (default) the number increases quickly, and on large meshes CG does not reach its tolerance.

`<Preconditioner>` is not used with `LS type="NS"`.

---

## Kokkos element assembly

The volume terms of the equations `fluid` and `heatF` (scalar transport) can be assembled with Kokkos element kernels. The same source code runs on the CPU and on the GPU. The kernels are used automatically where they apply:

| Condition | `fluid` | `heatF` |
|---|---|---|
| Assembly | Trilinos (the default), not `<Assembly> fsils </Assembly>` | same |
| Dimension | 3D | 3D |
| Elements | TET4, TET10, HEX8, WDG6 | TET4, TET10, HEX8, HEX20, HEX27, WDG6 |
| Formulation | Equal order for velocity and pressure (VMS), not Taylor-Hood | - |
| Viscosity | Constant, Carreau-Yasuda, Casson | - |
| Not supported | Moving meshes, RIS and URIS surfaces | Moving meshes |

In all other cases (for example 2D, FSI, solids), the element loop on the host assembles the matrix, as before. There is no message about this choice. To see it, set `SV_TRILINOS_ASSEMBLY_STATS=1`: each assembly with a kernel then prints one line. To make sure that the kernels are used, set `SV_TRILINOS_ASSEMBLY=kokkos`: the program then stops if a mesh cannot use them.

**Two copies of each formula.** If you change the physics of an element, change both files:

| Equation | Host loop | Kokkos kernel |
|---|---|---|
| `fluid` | `physics/fluid/src/fluid.cpp` | `kernels/FluidElementKernel.h` |
| `heatF` | `physics/thermal/src/heatf.cpp` | `kernels/HeatFElementKernel.h` |

To compare the two copies, run the same case with `SV_TRILINOS_ASSEMBLY=host` and with `SV_TRILINOS_ASSEMBLY=kokkos`. On CPUs, the residuals in `histor.dat` were the same in all our flow cases (TET4 elements).

**New physics.** The steps to add a kernel are at the top of `TrilinosKokkosDriver.hpp`.

---

## Environment options

All options are optional. Every MPI process reads its own environment, so give all processes the same values (Open MPI on more than one node: `mpirun -x NAME`). The first value in the table is the default. The options that print statistics are on if the variable is set, also if its value is 0.

| Variable | Values | Effect |
|---|---|---|
| `SV_TRILINOS_ASSEMBLY` | `auto`, `host`, `kokkos` | Assembly of the volume terms. `auto`: a Kokkos kernel where it applies, and the host loop in all other cases. `host`: always the host loop. `kokkos`: stop where no kernel applies |
| `SV_TRILINOS_BOUNDARY_ASSEMBLY` | `auto`, `host`, `device` | Where boundary elements are added after a Kokkos volume assembly. `auto`: on the device in a GPU build, so that the matrix is not copied to the host and back |
| `SV_TRILINOS_CG_FOLD` | `1`, `0` | Pressure CG. `1`: compute the residual norm together with a scalar product, which saves one global sum in each iteration |
| `SV_TRILINOS_AMG_REFRESH` | `jacobian`, `step` | `trilinos-schur-amg`: compute new values of the AMG for each Newton iteration (`jacobian`), or only once in each time step (`step`) |
| `SV_TRILINOS_ASSEMBLY_STATS` | not set | Print one `ASSEMBLY_STATS` line for each assembly with a Kokkos kernel |
| `SV_TRILINOS_BIPN_STATS` | not set | Print one `BIPN_STATS` line for each solve of the bi-partition solver |
| `SV_TRILINOS_AMG_DETAILS` | not set | Print the parameters and the levels of `trilinos-schur-amg` |

The next options change `trilinos-schur-amg`. The defaults are the settings of our tests. Change them only for solver studies.

| Variable | Values | Effect |
|---|---|---|
| `SV_TRILINOS_SCHUR_XML` | file name | MueLu parameters that replace the built-in ones. If it is not set, the program reads `schurMueluOptions.xml` from the run directory if this file exists |
| `SV_TRILINOS_SCHUR_OPERATOR` | `explicit`, `factored` | Product of the pressure operator with a vector. `explicit`: one sparse matrix $L + B^T B$ plus the outlet terms. `factored`: $L$, $B$ and $B^T$ one after the other. The result is the same |
| `SV_TRILINOS_SCHUR_REUSE` | `transfers`, `fresh` | Keep the transfer operators of the AMG and compute only new values, or build the complete AMG for each solve |
| `SV_TRILINOS_SCHUR_PRODUCT` | `auto`, `cached`, `tpetra` | Product $B^T B$. `cached`: keep its structure and compute only new values (with more than one MPI process, `tpetra` is used instead). `tpetra`: product of Tpetra. `auto`: `cached` on a GPU, `tpetra` on a CPU |
| `SV_TRILINOS_SCHUR_SPGEMM` | `default`, `kk`, `dense`, `memory`, `lp` | KokkosKernels algorithm for the `cached` product |
| `SV_TRILINOS_SCHUR_SMOOTHER` | `jacobi`, `chebyshev`, `symmetric-gauss-seidel`, `mt-symmetric-gauss-seidel`, `two-stage-symmetric-gauss-seidel` | Smoother. `symmetric-gauss-seidel` does not run on a GPU |
| `SV_TRILINOS_SCHUR_SWEEPS` | `2` | Number of smoother sweeps, or the degree of Chebyshev |
| `SV_TRILINOS_SCHUR_DAMPING` | `gershgorin`, `power` | Largest eigenvalue for the Jacobi damping: safe upper bound, or estimate from a power iteration |
| `SV_TRILINOS_SCHUR_COARSE` | `klu`, `chebyshev`, `tacho`, `cusolver` | Solver on the coarsest level |
| `SV_TRILINOS_SCHUR_COARSE_SIZE` | `200` | The coarsest level is the first level with this number of rows or fewer |
| `SV_TRILINOS_SCHUR_LEVELS` | `10` | Largest number of levels (2 or more) |
| `SV_TRILINOS_SCHUR_AGG_MIN`, `SV_TRILINOS_SCHUR_AGG_MAX` | `3`, `12` | Smallest and largest number of nodes in one aggregate |
| `SV_TRILINOS_SCHUR_DROP_TOL` | `0` | Threshold (0 or more, less than 1) for small matrix entries that are ignored when the aggregates are made |

Two switches change the in-house solvers (FSILS). They are for solver studies only:

| Variable | Values | Effect |
|---|---|---|
| `SV_FSILS_RBP` | not set, `on`, `off` | Resistance preconditioner in every in-house solver. If it is not set, each solver keeps its own default |
| `SV_FSILS_BIPN_STATS` | not set | Print one `BIPN_STATS` line for each solve of the in-house `NS` solver (`total_s`, `cg_s`, `gmres_s`, iterations and norms) |

### Printed statistics

Times are in seconds. Each time is the largest one over all MPI processes.

| Field of `ASSEMBLY_STATS` | Meaning |
|---|---|
| `kernel`, `exec` | Equation, and Kokkos backend (`Serial`, `OpenMP` or `Cuda`) |
| `eNoN`, `nEl`, `nG` | Nodes of an element, elements of the first MPI process, Gauss points |
| `setup_s`, `rebuilt` | Time for tables and geometry. It is long only when they are built (`rebuilt=1`), which is in the first assembly |
| `state_s`, `kernel_s`, `total_s` | Time to copy the nodal values, time of the element loop, and total |

| Field of `BIPN_STATS` | Meaning |
|---|---|
| `scaling_s`, `block_setup_s` | Jacobi scaling, and copy of the matrix into the blocks $A$, $B$, $C$ and $L$ |
| `schur_setup_s`, `operator_setup_s`, `pressure_setup_s` | Matrix $L + B^T B$, operator for the pressure CG, and pressure preconditioner |
| `cg_s`, `gmres_s`, `total_s` | Pressure CG, momentum GMRES, and total |
| `ri_iterations`, `gmres_iterations`, `cg_iterations`, `cg_calls` | Outer iterations, GMRES iterations, CG iterations, and number of pressure solves |
| `cg_failures`, `cg_true_residual_failures` | Pressure solves that did not reach the tolerance: reported by Belos, and tested with the true residual |
| `amg_builds`, `amg_refreshes`, `amg_skips` | Since the start of the run: complete setups of the pressure AMG, refreshes, and solves that kept it |
| `schur_product_cached` | 1 if the `cached` product is in use |
| `ri_success`, `initial_norm`, `final_norm` | 1 if both equations together reached `Tolerance`, and the residual norms before and after |

---

## GPU build and run

The same source code runs on NVIDIA GPUs if Trilinos is built with CUDA. We tested CUDA 12.6 with GCC 12.4 and 13.3, Open MPI 5.0.5 with CUDA support, and Trilinos commit `3347df29ad6`.

1. **Compiler.** Trilinos and svMultiPhysics are both compiled with the `nvcc_wrapper` of Kokkos. Set this for both builds:

   ```bash
   export OMPI_CXX=<Trilinos source>/packages/kokkos/bin/nvcc_wrapper
   export NVCC_WRAPPER_DEFAULT_COMPILER=g++
   ```

2. **Trilinos.** Use the options of the CPU build (see Docker/ubuntu/dockerfile), and add these:

   ```bash
   -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx -DTrilinos_ENABLE_Fortran=OFF \
   -DCMAKE_CXX_FLAGS="--expt-extended-lambda --expt-relaxed-constexpr" \
   -DTPL_ENABLE_CUDA=ON -DTPL_ENABLE_CUSPARSE=ON -DTPL_ENABLE_CUBLAS=ON -DTPL_ENABLE_CUSOLVER=ON \
   -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE80=ON \
   -DTrilinos_ENABLE_KokkosKernels=ON -DKokkosKernels_INST_LAYOUTLEFT=ON \
   -DTrilinos_ENABLE_EXPLICIT_INSTANTIATION=ON -DMueLu_ENABLE_EXPLICIT_INSTANTIATION=ON \
   -DTpetra_INST_SERIAL=ON -DTpetra_INST_CUDA=ON -DTpetra_INST_DOUBLE=ON -DTpetra_INST_INT_INT=ON \
   -DTPL_ENABLE_gtest=OFF
   ```

   `Kokkos_ARCH_...` selects the GPU: `AMPERE80` for the A100, `AMPERE86` for the A40, `HOPPER90` for the H100. The compiler needs much memory: approximately 3 GB for each parallel job of `make -j`.

3. **svMultiPhysics.**

   ```bash
   cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
     -DSV_USE_TRILINOS=ON -DCMAKE_PREFIX_PATH=<Trilinos install>/lib/cmake/Trilinos <svMultiPhysics source>
   ```

   CMake stops if it does not find Trilinos or one of the necessary packages. More options for the solver project (for example the BLAS and LAPACK libraries) go into `-DSV_ADDITIONAL_CMAKE_ARGS="-DBLAS_LIBRARIES:FILEPATH=<file>;-DLAPACK_LIBRARIES:FILEPATH=<file>"`.

4. **Run** with one MPI process for each GPU. Kokkos gives each process of a node its own GPU:

   ```bash
   export OMP_NUM_THREADS=1 TPETRA_ASSUME_GPU_AWARE_MPI=1
   mpirun -np 2 svmultiphysics solver.xml      # 2 GPUs
   ```

   If the MPI library has no CUDA support, set `TPETRA_ASSUME_GPU_AWARE_MPI=0`. Open MPI must have Fortran support (`--enable-mpi-fortran`), because svMultiPhysics uses the Fortran data types of MPI.

To make sure that the GPU is used, set `SV_TRILINOS_ASSEMBLY_STATS=1`. The lines must show `exec=Cuda`.

On a CPU, use the Serial backend of Kokkos and one MPI process for each core.

---

## Tests and known limits

| Part | Automatic tests in `tests/` | Our other tests |
|---|---|---|
| Monolithic Trilinos solvers | `fluid`, `stokes`, `FSI`, `struct`, `ustruct` | - |
| Kokkos kernel of `fluid` | On the CPU, with TET4 elements | A40, A100, H100 |
| Kokkos kernel of `heatF`, and `heatF` with Trilinos | None | CPU, A40, A100 |
| `NS` solver with Trilinos, `trilinos-resistance`, `trilinos-schur-amg` | None | CPU, A40, A100, H100: 3D flow in a pipe and in a patient model. CPU, A100: one 2D FSI case |

After a change in a part without automatic tests, compare a case with the in-house solver (`Linear_algebra type="fsils"`).

Known limits:

- **Only a part of the program runs on the GPU:** the volume terms of `fluid` and `heatF`, and the linear solver. The boundary terms, the time integration, all other equations and the output of files run on the CPU. With one MPI process for each GPU, these parts have only one CPU core for each GPU, and they can take most of the time.
- **More than one GPU:** the `cached` product $B^T B$ works only with one MPI process. With more GPUs, Tpetra computes the complete product again for each Newton iteration, which is slow.
- **Moving meshes:** the Kokkos kernels do not support them.

---

## Key Data Structures

### 1. `Trilinos` Struct

Central container holding all Tpetra/Trilinos objects for a linear system solve (one for each equation):

```cpp
struct Trilinos {
  // Kept until the matrix layout changes
  std::shared_ptr<trilinos_assembly::Topology> topology;    // Maps, graphs, communication plans, value positions
  std::shared_ptr<trilinos_assembly::Assembler> assembler;  // Storage that element matrices are added into
  std::shared_ptr<trilinos_kokkos::Cache> kokkos_cache;     // Device data of the Kokkos element kernels

  Teuchos::RCP<const Tpetra_Map> Map;           // DOF ownership map (owned nodes only)
  Teuchos::RCP<const Tpetra_Map> ghostMap;      // DOF map including ghost nodes
  Teuchos::RCP<Tpetra_MultiVector> F;           // RHS vector (owned DOFs)
  Teuchos::RCP<Tpetra_MultiVector> ghostF;      // RHS vector (owned + ghost DOFs)
  Teuchos::RCP<Tpetra_CrsMatrix> K;             // Global stiffness matrix
  Teuchos::RCP<Tpetra_Vector> X;                // Solution vector (owned DOFs)
  Teuchos::RCP<Tpetra_Vector> ghostX;           // Solution vector (owned + ghost)
  Teuchos::RCP<Tpetra_Import> Importer;         // Import object (ghost communication)
  Teuchos::RCP<const Teuchos::Comm<int>> comm;  // MPI communicator
  Teuchos::RCP<Tpetra_CrsGraph> K_graph;        // Sparse graph structure

  // Coupled Neumann BCs, one entry for each linear solver face
  std::vector<Teuchos::RCP<Tpetra_MultiVector>> bdryPressureLoadVec_list;
  std::vector<Teuchos::RCP<Tpetra_MultiVector>> bdryFlowrateDerivativeVec_list;
  std::vector<ResistanceFaceData> resistanceFaces;  // Resistance and norm, for trilinos-resistance

  Teuchos::RCP<Tpetra_Operator> MueluPrec;          // MueLu (algebraic multigrid) preconditioner
  Teuchos::RCP<Ifpack2_Preconditioner> ifpackPrec;  // Ifpack2 preconditioner
  Teuchos::RCP<Tpetra_Operator> resistancePrec;     // Resistance preconditioner
};
```

**Ownership model:**
- `Map`: defines distribution of DOFs across MPI ranks (owned DOFs only, non-overlapping).
- `ghostMap`: extends `Map` to include ghost DOFs (nodes shared with neighboring ranks).
- Vectors (`F`, `X`) use `Map`; ghost vectors (`ghostF`, `ghostX`) use `ghostMap`.

---

### 2. Tpetra Type Aliases

Defined in `trilinos_impl.h` for clarity and portability:

| Alias | Trilinos Type | Description |
|-------|---------------|-------------|
| `Tpetra_Map` | `Tpetra::Map<LO, GO, Node>` | Parallel distribution map |
| `Tpetra_CrsMatrix` | `Tpetra::CrsMatrix<Scalar_d, LO, GO, Node>` | Sparse matrix (CSR format) |
| `Tpetra_CrsGraph` | `Tpetra::CrsGraph<LO, GO, Node>` | Sparse graph (topology) |
| `Tpetra_MultiVector` | `Tpetra::MultiVector<Scalar_d, LO, GO, Node>` | Multi-vector (RHS, etc.) |
| `Tpetra_Vector` | `Tpetra::Vector<Scalar_d, LO, GO, Node>` | Single vector (solution) |
| `Tpetra_Operator` | `Tpetra::Operator<Scalar_d, LO, GO, Node>` | Abstract linear operator |
| `Belos_LinearProblem` | `Belos::LinearProblem<...>` | Belos problem wrapper |
| `Belos_SolverFactory` | `Belos::TpetraSolverFactory<...>` | Creates Belos solvers |

**Ordinals:**
- `LO` (local ordinal): `int` — indices within a rank
- `GO` (global ordinal): `int` — global node/DOF indices across all ranks
- `Node`: Kokkos node type (the default of Tpetra: the GPU in a CUDA build)

---

### 3. `TrilinosMatVec` Operator

Custom `Tpetra::Operator` that applies the linear operator of the monolithic solve:

$$
A x = K x + \sum_i p_i (d_i^T x)
$$

where:
- $K$ is the global stiffness matrix
- $p_i$ and $d_i$ are the pressure load vector and the flow rate derivative vector of coupled Neumann face $i$ (rank-1 update for resistance BCs)

**Purpose:** enables efficient matrix-free application of boundary terms without explicitly forming outer products $p_i d_i^T$.

**Key method:**
```cpp
void TrilinosMatVec::apply(const Tpetra_MultiVector& x, Tpetra_MultiVector& y, ...)
```
- Computes `y = K*x` via `trilinos_->K->apply(...)`
- Adds coupled Neumann contributions: `y += p_i * (d_i^T * x)` for each face

The bi-partition solver has its own operators in `TrilinosNSBlockOperators`.

---

## Workflow

These three phases are done for each linear system, that is, once for each Newton iteration.

### Phase 1: Initialization and Graph Construction

**Function:** `trilinos_lhs_create(...)`

**Inputs:**
- `numGlobalNodes`: total mesh nodes (across all ranks)
- `numLocalNodes`: nodes owned by this rank
- `numGhostAndLocalNodes`: owned + ghost nodes
- `nnz`: number of nonzero entries in CSR node-adjacency structure
- `ltgSorted`: local-to-global map (sorted/reordered for better partitioning)
- `ltgUnsorted`: local-to-global map (original CSR ordering)
- `rowPtr`, `colInd`: CSR row pointers and column indices (node-level connectivity)
- `Dof`: degrees of freedom per node (e.g., 3 for 3D velocity, 4 for velocity+pressure)
- `numCoupledNeumannBC`: number of linear solver faces, which gives the number of boundary vectors

**Steps:**

1. **Topology:** `Topology::ensure(...)` compares the matrix layout with the last one. If nothing changed, it returns immediately. In the first call, or after remeshing, it builds:
   - `Map` (owned DOFs) and `ghostMap` (owned + ghost DOFs). The global DOF index is `nodeGID * dof + d`.
   - The graph of the linear system (`K_graph`) and the overlap graph. The overlap graph also has the rows of the ghost nodes: element matrices are added there.
   - The import and export plans between the two maps.
   - The table of value positions: for each entry of the node-level CSR structure, the positions of its `dof × dof` values in the overlap matrix.

2. **Vectors:** `F`, `ghostF`, `X`, `ghostX` and the boundary vectors are created again only if the topology changed. Then `F`, `ghostF`, `X` and the boundary vectors are set to zero.

3. **Matrix:** `Assembler::begin(...)` sets the values of the matrix to zero. The storage is used again.

**Key detail:** the search for positions in the matrix is done only once, in the topology. The assembly then finds the node pair in the node-level CSR structure and reads the positions from the table.

---

### Phase 2: Assembly

There are three ways to assemble the matrix. A and B can be mixed in one assembly.

#### A. Kokkos element kernels

**Function:** `TrilinosLinearAlgebra::assemble_volume(...)`, called at the start of `construct_fluid(...)` and `construct_heatf(...)`

It returns `true` if a kernel assembled all volume terms of the mesh, and `false` if the host loop has to do it. See [Kokkos element assembly](#kokkos-element-assembly).

#### B. Element-by-Element Assembly (Trilinos-native)

**Function:** `trilinos_doassem_(...)`

**Inputs:**
- `numNodesPerElement`: nodes in current finite element
- `eqN`: element connectivity (local node indices → proc-local indices)
- `lK`: element stiffness matrix (dense, size `dof*dof × numNodesPerElement × numNodesPerElement`)
- `lR`: element force vector (size `dof × numNodesPerElement`)

**Steps** (`Assembler::add_element(...)`):
1. For each element node pair `(a, b)`: find the entry of the node-level CSR structure, and read the positions of its values from the table.
2. Add the block `lK[a,b]` (size `dof × dof`) directly to the values of the overlap matrix.
3. Add `lR` to `ghostF`.

There is no call to Tpetra in this loop. In a GPU build, the boundary elements that follow a kernel are first collected in a list and then added on the device (see `SV_TRILINOS_BOUNDARY_ASSEMBLY`).

**Note:** the rows of ghost nodes are summed with their owner in phase 3.

#### C. Global Assembly (FSILS-assembled)

**Function:** `trilinos_global_solve_(...)`, with `<Assembly> fsils </Assembly>`

**Inputs:**
- `Val`: matrix values in CSR format, assembled by FSILS (only the contributions of this rank)
- `RHS`: right-hand side, already communicated between the ranks

**Steps:**
1. `Assembler::add_nodal_csr(Val, RHS)` adds `Val` to the overlap matrix and replaces `ghostF` by `RHS`.
2. Proceed to solve (next phase).

---

### Phase 3: Solve

**Function:** `trilinos_solve_(...)` for the monolithic solvers. With `LS type="NS"`, `TrilinosImpl::solve_bipartition(...)` starts the [bi-partition solver](#navier-stokes-bi-partition-solver-and-resistance-preconditioner) instead. It does steps 1 to 3 below in the same way.

**Inputs:**
- `dirW`: Dirichlet boundary condition weights (1 for free DOFs, 0 for constrained)
- Solver parameters: `lsType` (GMRES, BiCGStab, CG), `relTol`, `maxIters`, `kspace` (Krylov space size)
- `precondType`: preconditioner selection (see [Preconditioners](#preconditioners))

**Steps:**

1. **Finalize matrix:**
   - `K = assembler->finish()` sums the shared rows into the matrix of the linear system. Only values are communicated, because the graphs do not change.

2. **Export RHS:**
   - `F->doExport(*ghostF, exporter, Tpetra::ADD)` — sum contributions from ghost nodes to owned nodes (if using element assembly).
   - Or `REPLACE` mode if the RHS was assembled by FSILS and is already summed.

3. **Construct Jacobi scaling (diagonal preconditioning + Dirichlet BCs)** in `constructJacobiScaling(...)`:
   - Extract diagonal of `K`.
   - Put 1 on the diagonal of empty pressure rows (solid nodes in FSI have no pressure equation).
   - Set the other zero entries to 1, compute `D^{-1/2}`.
   - Apply Dirichlet weights from `dirW`.
   - Left-scale and right-scale `K` by diagonal: `K ← D^{-1/2} K D^{-1/2}`.
   - Scale `F` and boundary vectors similarly.

4. **Setup Belos linear problem:**
   - Operator: `TrilinosMatVec` (applies `K` + coupled Neumann terms due to resistance or RCR BCs).
   - Solution: `X`, RHS: `F`.
   - Preconditioner: set via `setPreconditioner(...)` (creates Ifpack2, MueLu or resistance preconditioner).

5. **Create and configure Belos solver:**
   - Solver type: Block GMRES, BiCGStab, or Pseudoblock CG.
   - Parameters: convergence tolerance, max iterations, Krylov space dimension, verbosity.
   - Factory pattern: `Belos::TpetraSolverFactory` creates solver manager.

6. **Solve:**
   - `solverManager->solve()` — iterative solve.
   - Returns convergence status, iteration count, residual norms.

7. **Post-process solution:**
   - Unscale `X` by multiplying with diagonal.
   - Import solution to ghost nodes: `ghostX->doImport(*X, *Importer, Tpetra::INSERT)`.
   - Copy `ghostX` to output array `x`.

8. **Cleanup:**
   - Zero out `F`, `ghostF`, `X`, boundary vectors.
   - Nullify preconditioners and matrix. The topology and the storage of the assembler stay for the next solve.

---

## Preconditioners

Implemented in `setPreconditioner(...)`:

| Preconditioner | Type | Description |
|----------------|------|-------------|
| `NO_PRECONDITIONER` | None | No preconditioning (may converge slowly) |
| `TRILINOS_DIAGONAL_PRECONDITIONER` | Diagonal | Jacobi scaling only (handled separately) |
| `TRILINOS_BLOCK_JACOBI_PRECONDITIONER` | Ifpack2 Jacobi | Block Jacobi relaxation (1 sweep) |
| `TRILINOS_ILU_PRECONDITIONER` | Ifpack2 Schwarz+ILU(0) | Overlapping domain decomposition with ILU(0) |
| `TRILINOS_ILUT_PRECONDITIONER` | Ifpack2 Schwarz+ILUT | ILU with threshold dropping |
| `TRILINOS_RILUK0_PRECONDITIONER` | Ifpack2 RILUK(0) | Relaxed ILU (level 0) |
| `TRILINOS_RILUK1_PRECONDITIONER` | Ifpack2 RILUK(1) | Relaxed ILU (level 1) |
| `TRILINOS_ML_PRECONDITIONER` | MueLu | Algebraic multigrid (smoothed aggregation) |
| `TRILINOS_RESISTANCE_PRECONDITIONER` | `TrilinosResistanceOperator` | Sherman-Morrison inverse of the coupled outlet terms |

The bi-partition solver makes its preconditioners in `create_preconditioner(...)` (`TrilinosPreconditionerFactory.cpp`). It uses the same Ifpack2 settings, its own MueLu settings, and `trilinos-schur-amg`.

**MueLu (ML) preconditioner:**
- Configured in `setMueLuPreconditioner(...)`.
- Parameters tuned for large FSI problems: 6 levels, V-cycle, Gauss-Seidel smoother, KLU coarse solver.
- Can load custom parameters from `mueluOptions.xml` if present.

---

## Coupled Neumann Boundary Conditions

**Motivation:** resistance boundary conditions add low-rank updates to the stiffness matrix:

$$
A = K + \sum_i p_i d_i^T
$$

where $p_i$ is the pressure load of face $i$ (integral of the shape functions times the normal vector) and $d_i$ is the derivative of its flow rate with respect to the velocity. Both are scaled by $\sqrt{|R_i|}$, where $R_i$ is the resistance. If the face has a cap, $d_i$ also contains the cap, so the two vectors can differ.

**Implementation:**
- Vectors stored in `trilinos_->bdryPressureLoadVec_list` and `trilinos_->bdryFlowrateDerivativeVec_list` (one pair for each linear solver face; the pair of a face that is not coupled is zero).
- Computed in `TrilinosImpl::init_dir_and_coup_neu(...)` and written by `trilinos_bc_create_(...)`. Only the rows of the face nodes are written, on the device.
- Applied during matrix-vector multiply via `TrilinosMatVec::apply(...)`:
  - Compute dot product: $\alpha_i = d_i^T x$
  - Add contribution: $y \leftarrow y + \alpha_i p_i$
- The bi-partition solver applies all faces together (`TrilinosLowRankUpdate`): one multiplication and one global sum, for any number of faces.

**Advantages:**
- Avoids explicitly forming outer product matrices (memory-intensive).
- Efficient vectorized operations.

---

## Graph and Matrix Construction Details

### DOF Ordering

- **Node-based CSR:** input adjacency (`rowPtr`, `colInd`) is node-to-node connectivity.
- **DOF expansion:** each node has `dof` degrees of freedom; global DOF index = `nodeGID * dof + d`.
- **Map ordering vs CSR ordering:**
  - `ltgSorted`: node ordering used to build Tpetra `Map` (may differ from CSR order for better partitioning). The owned nodes come first.
  - `ltgUnsorted`: original CSR ordering.
  - The topology uses a hash map (global node ID → local node) once, when it builds the graphs. The assembly does not need it.

### Allocation Strategy

- The number of entries is known for each DOF row: number of neighbor nodes from `rowPtr`, times `dof`. Both graphs get this number when they are created, so they do not allocate memory again.
- The matrices are created once on these graphs. Later assemblies only change their values.

---

## Debugging and Diagnostics

### Matrix/Vector Printing

Functions available for debugging (write ASCII files):
- `printMatrixToFile(trilinos_)` → writes `K.txt` (global row/col/value triples).
- `printRHSToFile(trilinos_)` → writes `F.txt`.
- `printSolutionToFile(trilinos_)` → writes `X.txt`.

---

## Solver Types

Defined in `trilinos_impl.h`:

| Macro | Belos Solver | Use Case |
|-------|--------------|----------|
| `TRILINOS_GMRES_SOLVER` | Block GMRES | General nonsymmetric systems (default) |
| `TRILINOS_BICGSTAB_SOLVER` | BiCGStab | Faster for some nonsymmetric problems |
| `TRILINOS_CG_SOLVER` | Pseudoblock CG | Symmetric positive definite systems |

**GMRES parameters:**
- `kspace`: Krylov subspace dimension (typically 50-300).
- `maxRestarts`: computed as `maxIters / kspace + 1`.
- Orthogonalization: DGKS (recommended for robustness).

---

## Memory Management

- **Reference-counted pointers:** all Trilinos objects use `Teuchos::RCP` (similar to `std::shared_ptr`).
- **Cleanup:** at end of solve, set `K`, preconditioners to `Teuchos::null` to free memory.
- **Kept between solves:** the topology, the storage of the assembler, the device data of the Kokkos kernels, and the AMG and block graphs of the bi-partition solver. `TrilinosImpl::finalize()` releases them.
- **Kokkos:** initialized with the first equation that uses Trilinos, and finalized after the last of these equations is finalized. All Kokkos and Tpetra objects must be released before that.

---

## Integration Points

### Called from svMultiPhysics

Functions bridge C++ Trilinos to svMultiPhysics implementation:
- `trilinos_lhs_create(...)` — matrix setup (once per Newton iteration; the graph is built only if the layout changed).
- `trilinos_doassem_(...)` — element assembly on the host (called per element).
- `trilinos_solve_(...)` — solve after Trilinos assembly.
- `trilinos_global_solve_(...)` — solve with pre-assembled data.
- `trilinos_bc_create_(...)` — setup coupled Neumann BCs.

### TrilinosLinearAlgebra Class

Higher-level C++ wrapper (`TrilinosLinearAlgebra::TrilinosImpl`) provides:
- `initialize(...)` / `finalize()` — start Kokkos, and release all objects.
- `alloc(...)` — allocate data structures.
- `assemble_volume(...)` — assembly with a Kokkos kernel, if one applies.
- `assemble(...)` — element-by-element assembly.
- `solve(...)` / `solve_assembled(...)` — solve linear system.
- `solve_bipartition(...)` — solve with the bi-partition solver.
- `init_dir_and_coup_neu(...)` — setup boundary conditions.
- `copy_solution(...)` — copy the solution into `com_mod.R`.

---

## Tips for new development

1. **Adding a new preconditioner:**
   - Add a value to `PreconditionerType` in `consts.h` (700 to 713 are used), and its name to the lists in `consts.cpp` (`trilinos_preconditioners`, `preconditioner_name_to_type`, `preconditioner_type_to_name`).
   - Monolithic solve: define a macro with the same number in `trilinos_impl.h` (e.g., `#define TRILINOS_CUSTOM_PREC 714`), and add a case in `setPreconditioner(...)`.
   - Bi-partition solver: add a case in `create_preconditioner(...)`.
   - If the preconditioner is user--defined, then it should be implemented as a new Tpetra::Operator class (example: `TrilinosResistanceOperator`).

2. **Adding a Kokkos kernel:** see the steps at the top of `TrilinosKokkosDriver.hpp`.

3. **Changing graph structure:**
   - Graph is fixed after `fillComplete()`.
   - `Topology::ensure(...)` builds it again when the layout changes, and `Topology::generation()` then increases. Data that depend on the graph must keep the generation and compare it.

4. **Debugging convergence issues:**
   - Bi-partition solver: set `SV_TRILINOS_BIPN_STATS=1`.
   - Monolithic solve: enable Belos verbosity (comment out `#define NOOUTPUT` in `trilinos_impl.cpp`).
   - Print matrix/RHS: call `printMatrixToFile()`, `printRHSToFile()`.
   - Check conditioning: ensure diagonal has no zeros (handled by `checkDiagonalIsZero()`).
   - To check the sparse pattern of the matrix, consider using hdf5 library. This will allow to save large files that can be read by using a simple Python script

5. **Performance profiling:**
   - Use Teuchos::Time for timing sections (example: `Belos Solve Timer` in code).
   - Trilinos has built-in profiling via `Teuchos::TimeMonitor` (enable with CMake flag).
   - The Kokkos loops have names, so the profilers of [Kokkos Tools](https://github.com/kokkos/kokkos-tools) can show their times: `export KOKKOS_TOOLS_LIBS=<path>/libkp_kernel_timer.so` before the run.

---

## References

1. M. Esmaily-Moghadam, Y. Bazilevs, A. L. Marsden, "A bi-partitioned iterative algorithm for solving linear systems arising from incompressible flow problems", Computer Methods in Applied Mechanics and Engineering 286 (2015) 40-62.
2. M. Esmaily-Moghadam, Y. Bazilevs, A. L. Marsden, "A new preconditioning technique for implicitly coupled multidomain simulations with applications to hemodynamics", Computational Mechanics 52 (2013) 1141-1152, https://doi.org/10.1007/s00466-013-0868-1.

- [Trilinos Documentation](https://trilinos.github.io/)
- [Tpetra User Guide](https://docs.trilinos.org/dev/packages/tpetra/doc/html/index.html)
- [Belos User Guide](https://docs.trilinos.org/dev/packages/belos/doc/html/index.html)
- [MueLu User Guide](https://trilinos.github.io/pdfs/mueluguide.pdf)
- [Ifpack2 Documentation](https://docs.trilinos.org/dev/packages/ifpack2/doc/html/index.html)
- [Kokkos Documentation](https://kokkos.org/kokkos-core-wiki/)

---

**Last updated:** December 2026
