// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#include "TrilinosBipartitionNS.h"
#include "TrilinosSolverOptions.h"

#ifdef WITH_TRILINOS

#include "TrilinosAssembly.h"
#include "TrilinosPreconditionerFactory.h"
#include "TrilinosResistanceOperator.h"

#include <Eigen/QR>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace trilinos_bipartition {
namespace {

/// @brief Result of one inner solve. The first guess is zero, so initial_norm is
/// the norm of the right-hand side. final_norm is the norm of the true residual.
struct BelosSolveStats
{
  bool converged = false;
  int iterations = 0;
  double elapsed = 0.0;
  double initial_norm = 0.0;
  double final_norm = 0.0;
};

/// @brief Norm of a vector with one column.
double norm2(const Tpetra_MultiVector& vector)
{
  Teuchos::Array<double> norms(vector.getNumVectors());
  vector.norm2(norms());
  return norms[0];
}

/// @brief Dot product of two vectors with one column.
double dot(const Tpetra_MultiVector& left, const Tpetra_MultiVector& right)
{
  Teuchos::Array<Scalar_d> dots(left.getNumVectors());
  left.dot(right, dots());
  return dots[0];
}

/// @brief New vector with the map and the number of columns of vector.
Teuchos::RCP<Tpetra_MultiVector> clone_shape(
    const Tpetra_MultiVector& vector)
{
  return Teuchos::rcp(
      new Tpetra_MultiVector(vector.getMap(), vector.getNumVectors()));
}

/// @brief initial minus the sum of coefficients[i] * basis[i] for i < active_basis.
Teuchos::RCP<Tpetra_MultiVector> residual_from_basis(
    const Tpetra_MultiVector& initial,
    const std::vector<Teuchos::RCP<Tpetra_MultiVector>>& basis,
    const std::vector<double>& coefficients,
    int active_basis)
{
  auto residual = clone_shape(initial);
  residual->update(1.0, initial, 0.0);

  for (int i = 0; i < active_basis; ++i) {
    if (basis[i] != Teuchos::null) {
      residual->update(-coefficients[i], *basis[i], 1.0);
    }
  }

  return residual;
}

/// @brief Solve the projected least-squares system of the RI loop.
///
/// Inner solves can return zero or dependent directions even for an
/// invertible flow operator. As in ns_solver::ns_solver(), use rank-revealing
/// QR and scale each direction, so its magnitude does not determine its rank.
///
/// @return false, with 'solution' unchanged, if the system or its solution is
///   not finite.
bool solve_projected_system(
    int active_size,
    int stride,
    const std::vector<double>& matrix,
    const std::vector<double>& rhs,
    std::vector<double>& solution)
{
  Eigen::MatrixXd projection(active_size, active_size);
  Eigen::VectorXd scale(active_size), projected_rhs(active_size);
  for (int j = 0; j < active_size; ++j) {
    const double diagonal = matrix[j * stride + j];
    scale(j) = diagonal == 0.0 ? 1.0 : std::sqrt(diagonal);
    projected_rhs(j) = rhs[j] / scale(j);
  }
  for (int k = 0; k < active_size; ++k) {
    for (int j = 0; j < active_size; ++j) {
      projection(j, k) = matrix[j * stride + k] / scale(j) / scale(k);
    }
  }
  if (!projection.allFinite() || !projected_rhs.allFinite()) {
    return false;
  }

  const Eigen::VectorXd local_solution =
      projection.completeOrthogonalDecomposition()
          .solve(projected_rhs).cwiseQuotient(scale);
  if (!local_solution.allFinite()) {
    return false;
  }
  for (int i = 0; i < active_size; ++i) {
    solution[i] = local_solution(i);
  }
  return true;
}

/// @brief Relative tolerance for Belos. It is raised if the absolute tolerance is
/// reached first, because the FSILS solvers stop at either of the two.
double effective_relative_tolerance(
    double rhs_norm,
    double relative_tolerance,
    double absolute_tolerance)
{
  if (rhs_norm == 0.0) {
    return relative_tolerance;
  }
  return std::max(relative_tolerance, absolute_tolerance / rhs_norm);
}

/// @brief Solve operator_ * solution = rhs with a Belos solver, starting from zero.
///
/// @param solver_type      "Block GMRES" or "Pseudoblock CG".
/// @param max_iterations   GMRES: number of restart cycles. CG: number of iterations.
/// @param krylov_dimension GMRES: iterations of one cycle. CG does not use it.
BelosSolveStats solve_with_belos(
    const std::string& solver_type,
    const Teuchos::RCP<Tpetra_Operator>& operator_,
    const Teuchos::RCP<preconditioners::PreconditionerHandle>& preconditioner,
    const Teuchos::RCP<Tpetra_MultiVector>& solution,
    const Teuchos::RCP<Tpetra_MultiVector>& rhs,
    double relative_tolerance,
    double absolute_tolerance,
    int max_iterations,
    int krylov_dimension)
{
  BelosSolveStats stats;
  stats.initial_norm = norm2(*rhs);
  solution->putScalar(0.0);

  if (stats.initial_norm == 0.0) {
    stats.converged = true;
    return stats;
  }

  auto problem = Teuchos::rcp(
      new Belos_LinearProblem(operator_, solution, rhs));
  preconditioners::attach_preconditioner(preconditioner, problem);
  if (!problem->setProblem()) {
    throw std::runtime_error(
        "[TrilinosBipartitionNS] ERROR: Belos LinearProblem setup failed.");
  }

  Teuchos::ParameterList parameters;
  parameters.set("Verbosity", Belos::Errors + Belos::Warnings);
  parameters.set("Output Frequency", 1);
  parameters.set("Output Style", 1);
  parameters.set("Convergence Tolerance", effective_relative_tolerance(
      stats.initial_norm, relative_tolerance, absolute_tolerance));

  if (solver_type == "Block GMRES") {
    const auto budget =
        make_belos_gmres_budget(max_iterations, krylov_dimension);
    parameters.set("Maximum Iterations", budget.maximum_iterations);
    parameters.set("Num Blocks", budget.num_blocks);
    parameters.set("Maximum Restarts", budget.maximum_restarts);
    parameters.set("Orthogonalization", "DGKS");
  } else {
    parameters.set("Maximum Iterations",
        make_belos_cg_max_iterations(max_iterations));
    trilinos_options::configure_cg(parameters);
  }

  Belos_SolverFactory factory;
  auto manager = factory.create(
      solver_type, Teuchos::rcpFromRef(parameters));
  manager->setProblem(problem);

  Teuchos::Time timer("Trilinos NS Belos solve");
  timer.start();
  const Belos::ReturnType result = manager->solve();
  timer.stop();

  stats.elapsed = timer.totalElapsedTime();
  stats.converged = result == Belos::Converged;
  stats.iterations = manager->getNumIters();

  // Belos tests its own estimate of the residual, which can differ from the true
  // residual. Compute the norm of the true one.
  auto residual = clone_shape(*rhs);
  operator_->apply(*solution, *residual);
  residual->update(1.0, *rhs, -1.0);
  stats.final_norm = norm2(*residual);
  return stats;
}

/// @brief Add one inner solve to the statistics of the equation: success,
/// iterations and time are summed, the norms are those of the last solve. As in
/// FSILS, dB is 10 times the natural logarithm of the norm ratio.
void accumulate_inner_solve(
    fsi_linear_solver::FSILS_subLsType& fields,
    const BelosSolveStats& stats)
{
  fields.success = fields.success && stats.converged;
  fields.itr += stats.iterations;
  fields.callD += stats.elapsed;
  fields.iNorm = stats.initial_norm;
  fields.fNorm = stats.final_norm;
  if (stats.initial_norm > 0.0 && stats.final_norm > 0.0) {
    fields.dB = 10.0 * std::log(stats.final_norm / stats.initial_norm);
  } else {
    fields.dB = 0.0;
  }
}

/// @brief Import the ghost values of X and copy X to the host array of the solver.
void copy_solution_to_host(
    const Teuchos::RCP<Trilinos>& trilinos,
    double* solution)
{
  trilinos->ghostX->doImport(*trilinos->X, *trilinos->Importer, Tpetra::INSERT);
  const auto local_view =
      trilinos->ghostX->getLocalViewHost(Tpetra::Access::ReadOnly);
  const size_t local_length = trilinos->ghostX->getLocalLength();
  for (size_t i = 0; i < local_length; ++i) {
    solution[i] = local_view(i, 0);
  }
}

/// @brief Set the vectors to zero and drop the matrix, ready for the next Jacobian.
void reset_trilinos_state_after_solve(
    const Teuchos::RCP<Trilinos>& trilinos)
{
  trilinos->ghostF->putScalar(0.0);
  trilinos->F->putScalar(0.0);
  for (auto& vector : trilinos->bdryPressureLoadVec_list) {
    vector->putScalar(0.0);
  }
  for (auto& vector : trilinos->bdryFlowrateDerivativeVec_list) {
    vector->putScalar(0.0);
  }
  trilinos->X->putScalar(0.0);
  trilinos->MueluPrec = Teuchos::null;
  trilinos->ifpackPrec = Teuchos::null;
  trilinos->resistanceFaces.clear();
  // The owned matrix stays allocated in the Assembler for the next Jacobian.
  trilinos->K = Teuchos::null;
}

} // namespace

BelosGmresBudget make_belos_gmres_budget(
    int restart_cycles,
    int krylov_dimension)
{
  if (restart_cycles <= 0) {
    throw std::runtime_error(
        "[TrilinosBipartitionNS] ERROR: NS_GM_max_iterations must be positive.");
  }
  if (krylov_dimension <= 0) {
    throw std::runtime_error(
        "[TrilinosBipartitionNS] ERROR: Krylov_space_dimension must be positive.");
  }
  if (restart_cycles >
      std::numeric_limits<int>::max() / krylov_dimension) {
    throw std::runtime_error(
        "[TrilinosBipartitionNS] ERROR: GMRES restart-cycle budget "
        "exceeds the supported integer range.");
  }

  BelosGmresBudget budget;
  budget.maximum_iterations = restart_cycles * krylov_dimension;
  budget.num_blocks = krylov_dimension;
  budget.maximum_restarts = restart_cycles - 1;
  return budget;
}

int make_belos_cg_max_iterations(int max_iterations)
{
  if (max_iterations <= 0) {
    throw std::runtime_error(
        "[TrilinosBipartitionNS] ERROR: NS_CG_max_iterations must be positive.");
  }
  return max_iterations;
}

TrilinosBipartitionNSSolver::TrilinosBipartitionNSSolver(
    const Teuchos::RCP<Trilinos>& trilinos,
    int nsd,
    int dof,
    int time_step,
    const Teuchos::RCP<preconditioners::MueLuReuseCache>&
        momentum_muelu_cache,
    const Teuchos::RCP<preconditioners::MueLuReuseCache>&
        pressure_muelu_cache,
    const Teuchos::RCP<TrilinosNSBlockTopologyCache>&
        block_topology_cache) :
  trilinos_(trilinos),
  nsd_(nsd),
  dof_(dof),
  time_step_(time_step),
  momentum_muelu_cache_(momentum_muelu_cache),
  pressure_muelu_cache_(pressure_muelu_cache),
  block_topology_cache_(block_topology_cache)
{
  if (trilinos_ == Teuchos::null || block_topology_cache_ == Teuchos::null) {
    throw std::runtime_error(
        "[TrilinosBipartitionNS] ERROR: Trilinos state or block cache is null.");
  }
}

void TrilinosBipartitionNSSolver::solve_assembled(
    eqType& equation,
    double* solution,
    const double* dirichlet_weights)
{
  solve_tpetra_system(equation, solution, dirichlet_weights, true);
}

void TrilinosBipartitionNSSolver::solve_fsils_assembled(
    eqType& equation,
    const double* values,
    const double* rhs,
    double* solution,
    const double* dirichlet_weights)
{
  assemble_fsils_system(values, rhs);
  solve_tpetra_system(equation, solution, dirichlet_weights, false);
}

void TrilinosBipartitionNSSolver::assemble_fsils_system(
    const double* values,
    const double* rhs) const
{
  if (!trilinos_->assembler || !trilinos_->assembler->active()) {
    throw std::runtime_error(
        "[TrilinosBipartitionNS] ERROR: Trilinos matrix is not allocated.");
  }
  if (trilinos_->topology->dof() != dof_) {
    throw std::runtime_error(
        "[TrilinosBipartitionNS] ERROR: FSILS and equation DOF counts differ.");
  }
  // Val (this process's contributions in the nodal CSR layout) is added into
  // the overlap matrix; the FSILS right-hand side is already communicated
  // and replaces the overlap right-hand side.
  trilinos_->assembler->add_nodal_csr(values, rhs);
}

void TrilinosBipartitionNSSolver::solve_tpetra_system(
    eqType& equation,
    double* solution,
    const double* dirichlet_weights,
    bool rhs_needs_add_export)
{
  if (dof_ != nsd_ + 1) {
    throw std::runtime_error(
        "[TrilinosBipartitionNS] ERROR: NS block solve expects dof = nsd + 1.");
  }
  // The matrix is taken from the Assembler below (finish()).
  if (!trilinos_->assembler || !trilinos_->assembler->active() ||
      trilinos_->F == Teuchos::null ||
      trilinos_->ghostF == Teuchos::null) {
    throw std::runtime_error(
        "[TrilinosBipartitionNS] ERROR: assembled Tpetra system is incomplete.");
  }

  // Times and counters for SV_TRILINOS_BIPN_STATS
  Teuchos::Time total_timer("BIPN total");
  total_timer.start();
  double schur_seconds = 0.0;
  double amg_seconds = 0.0;
  int cg_calls = 0;
  int cg_failures = 0;
  int cg_true_residual_failures = 0;
  // Statistics of this linear solve, in the same variables as the FSILS NS solver
  auto& linear_solver = equation.FSILS;
  linear_solver.RI.success = false;
  linear_solver.GM.success = true;
  linear_solver.CG.success = true;
  linear_solver.GM.itr = 0;
  linear_solver.CG.itr = 0;
  linear_solver.GM.callD = 0.0;
  linear_solver.CG.callD = 0.0;
  linear_solver.GM.dB = 0.0;
  linear_solver.CG.dB = 0.0;

  // Sum the shared rows of the overlap matrix into the owned matrix (only
  // the values are communicated; the graph is fixed), then the right-hand
  // side: added for element assembly, replaced for FSILS assembly, whose
  // right-hand side is already communicated.
  trilinos_->K = trilinos_->assembler->finish();
  const auto& rhs_exporter = *trilinos_->topology->exporter();
  trilinos_->F->doExport(
      *trilinos_->ghostF,
      rhs_exporter,
      rhs_needs_add_export ? Tpetra::ADD : Tpetra::REPLACE);

  // Jacobi scaling with the diagonal matrix D: K <- D K D and F <- D F. The outlet
  // vectors are scaled too. The solution is multiplied with D at the end.
  const double scaling_start=MPI_Wtime();
  auto diagonal = Teuchos::rcp(
      new Tpetra_Vector(trilinos_->Map));
  constructJacobiScaling(trilinos_, dirichlet_weights, *diagonal);

  const double scaling_seconds=MPI_Wtime()-scaling_start;
  // Blocks A, B, C and L of the scaled matrix
  const double block_start=MPI_Wtime();
  auto blocks = build_trilinos_ns_block_system(
      trilinos_, nsd_, dof_, trilinos_->topology->generation(),
      *block_topology_cache_);
  const double block_seconds=MPI_Wtime()-block_start;
  // Operators of the inner solves: A_m (A plus the outlet terms), Q_R (the inverse of
  // the identity plus the outlet terms) and L + B^T Q_R B, applied factor by factor.
  auto momentum = Teuchos::rcp(new MomentumOperator(
      blocks.A, blocks.pressure_loads, blocks.flowrate_derivatives));
  auto resistance = Teuchos::rcp(new TrilinosResistanceOperator(
      blocks.velocity_map,
      blocks.pressure_loads,
      blocks.flowrate_derivatives,
      trilinos_->resistanceFaces));
  resistance->compute();
  auto resistance_operator =
      Teuchos::rcp_implicit_cast<Tpetra_Operator>(resistance);
  Teuchos::RCP<Tpetra_Operator> pressure = Teuchos::rcp(new PressureSchurOperator(
      blocks.L, blocks.B, resistance_operator));

  // <GMRES_Preconditioner> trilinos-resistance uses Q_R as the momentum preconditioner.
  Teuchos::RCP<Tpetra_Operator> momentum_resistance = Teuchos::null;
  if (equation.linear_algebra_gmres_preconditioner ==
      consts::PreconditionerType::PREC_TRILINOS_RESISTANCE) {
    momentum_resistance = resistance_operator;
  }

  // These are the only two preconditioner constructions for this Jacobian.
  // Every LinearProblem below attaches one of these existing handles.
  preconditioners::PreconditionerReuseContext momentum_reuse;
  momentum_reuse.muelu_cache = momentum_muelu_cache_;
  momentum_reuse.time_step = time_step_;
  momentum_reuse.topology_generation = trilinos_->topology->generation();
  auto momentum_preconditioner = preconditioners::create_preconditioner(
      equation.linear_algebra_gmres_preconditioner,
      preconditioners::SolverRole::momentum_gmres,
      blocks.A,
      momentum_resistance,
      momentum_reuse);

  preconditioners::PreconditionerReuseContext pressure_reuse;
  pressure_reuse.muelu_cache = pressure_muelu_cache_;
  pressure_reuse.time_step = time_step_;
  pressure_reuse.topology_generation = trilinos_->topology->generation();
  // The Schur AMG is built from the sparse matrix S0 = L + B^T B, the other pressure
  // preconditioners from L.
  auto pressure_setup_matrix = blocks.L;
  if (equation.linear_algebra_cg_preconditioner ==
      consts::PreconditionerType::PREC_TRILINOS_SCHUR_AMG) {
    Teuchos::Time timer("Schur matrix setup");
    timer.start();
    pressure_setup_matrix = pressure_muelu_cache_->schur_matrix(
        blocks.L, blocks.B,trilinos_->topology->generation());
    Kokkos::fence("schur_matrix_refresh_complete");
    timer.stop();
    schur_seconds = timer.totalElapsedTime();
  }
  // With the Schur AMG, CG also uses S0: it applies S0 and adds the outlet terms
  // ("explicit"). "factored" keeps the operator that applies the factors. Both give the
  // same product.
  const std::string schur_operator=std::getenv("SV_TRILINOS_SCHUR_OPERATOR") ? std::getenv("SV_TRILINOS_SCHUR_OPERATOR") : "explicit";
  if (schur_operator!="explicit" && schur_operator!="factored")
    throw std::runtime_error("SV_TRILINOS_SCHUR_OPERATOR must be explicit or factored");
  double operator_seconds=0.0;
  if (schur_operator=="explicit" && equation.linear_algebra_cg_preconditioner==consts::PreconditionerType::PREC_TRILINOS_SCHUR_AMG) {
    const double start=MPI_Wtime();
    pressure=Teuchos::rcp(new ExplicitPressureSchurOperator(pressure_setup_matrix,*blocks.B,resistance->low_rank_update()));
    Kokkos::fence("explicit_schur_ready");
    operator_seconds=MPI_Wtime()-start;
  }
  // Build the pressure preconditioner, or refresh the AMG of the last Jacobian.
  Teuchos::Time pressure_setup_timer("Pressure preconditioner setup");
  pressure_setup_timer.start();
  auto pressure_preconditioner = preconditioners::create_preconditioner(
      equation.linear_algebra_cg_preconditioner,
      preconditioners::SolverRole::pressure_cg,
      pressure_setup_matrix,
      Teuchos::null,
      pressure_reuse);
  pressure_setup_timer.stop();
  amg_seconds = pressure_setup_timer.totalElapsedTime();

  // Right-hand side of the two equations, R_m and R_c. It is also the first residual,
  // because the first guess is zero.
  auto initial_momentum = block_topology_cache_->extract_velocity(*trilinos_->F);
  auto initial_continuity = block_topology_cache_->extract_pressure(*trilinos_->F);
  auto momentum_residual = clone_shape(*initial_momentum);
  auto continuity_residual = clone_shape(*initial_continuity);
  momentum_residual->update(1.0, *initial_momentum, 0.0);
  continuity_residual->update(1.0, *initial_continuity, 0.0);

  const double momentum_norm = norm2(*initial_momentum);
  const double continuity_norm = norm2(*initial_continuity);
  const double initial_norm = std::sqrt(
      momentum_norm * momentum_norm + continuity_norm * continuity_norm);
  // As in ns_solver.cpp, RI.fNorm holds the square of the norm until the RI
  // iteration has ended.
  linear_solver.RI.iNorm = initial_norm;
  linear_solver.RI.fNorm = initial_norm * initial_norm;
  linear_solver.RI.itr = 0;
  linear_solver.RI.dB = 0.0;

  const double tolerance = std::max(
      linear_solver.RI.absTol,
      linear_solver.RI.relTol * initial_norm);
  // Return a zero solution if the right-hand side is small enough (or not finite).
  if (!std::isfinite(initial_norm) || initial_norm <= tolerance) {
    Tpetra_MultiVector zero_velocity(blocks.velocity_map, 1);
    Tpetra_MultiVector zero_pressure(blocks.pressure_map, 1);
    zero_velocity.putScalar(0.0);
    zero_pressure.putScalar(0.0);
    block_topology_cache_->scatter(
        zero_velocity, zero_pressure, trilinos_->X);
    copy_solution_to_host(trilinos_, solution);
    linear_solver.RI.fNorm = initial_norm;
    linear_solver.RI.success = std::isfinite(initial_norm);
    reset_trilinos_state_after_solve(trilinos_);
    return;
  }

  if (linear_solver.RI.mItr <= 0) {
    throw std::runtime_error(
        "[TrilinosBipartitionNS] ERROR: Max_iterations must be positive.");
  }

  const int max_ri_iterations = linear_solver.RI.mItr;
  const int max_basis = 2 * max_ri_iterations;
  const double tolerance_squared = tolerance * tolerance;

  // Iteration i adds two directions: number 2i is the pressure direction (0, P) and
  // number 2i+1 the velocity direction (U, 0). The images are the products of the Jacobian
  // with each direction: (B P, L P) and (A_m U, C U). The first part belongs to the
  // momentum equation, the second part to the continuity equation.
  std::vector<Teuchos::RCP<Tpetra_MultiVector>> velocity_basis(
      max_ri_iterations);
  std::vector<Teuchos::RCP<Tpetra_MultiVector>> pressure_basis(
      max_ri_iterations);
  std::vector<Teuchos::RCP<Tpetra_MultiVector>> momentum_images(max_basis);
  std::vector<Teuchos::RCP<Tpetra_MultiVector>> continuity_images(max_basis);
  std::vector<double> dense_matrix(max_basis * max_basis, 0.0);
  std::vector<double> dense_rhs(max_basis, 0.0);
  std::vector<double> coefficients(max_basis, 0.0);
  std::vector<double> old_coefficients(max_basis, 0.0);

  double previous_ri_norm_squared = linear_solver.RI.fNorm;
  double ri_norm_squared = linear_solver.RI.fNorm;
  int active_basis = 0;
  int completed_iterations = 0;

  Teuchos::Time ri_timer("Trilinos NS RI solve");
  ri_timer.start();

  // RI iteration: steps 1 to 4 of TrilinosBipartitionNS.h
  for (int iteration = 0; iteration < max_ri_iterations; ++iteration) {
    const int pressure_index = 2 * iteration;
    const int velocity_index = pressure_index + 1;
    previous_ri_norm_squared = ri_norm_squared;

    // 1. Momentum predictor: A_m U = R_m
    velocity_basis[iteration] = Teuchos::rcp(
        new Tpetra_MultiVector(blocks.velocity_map, 1));
    const auto predictor = solve_with_belos(
        "Block GMRES",
        Teuchos::rcp_implicit_cast<Tpetra_Operator>(momentum),
        momentum_preconditioner,
        velocity_basis[iteration],
        momentum_residual,
        linear_solver.GM.relTol,
        linear_solver.GM.absTol,
        linear_solver.GM.mItr,
        linear_solver.GM.sD);
    accumulate_inner_solve(linear_solver.GM, predictor);

    // 2. Pressure: (L + B^T Q_R B) P = R_c - C U
    //
    // The operator is an approximation of the Schur complement L - C A_m^-1 B: after
    // the Jacobi scaling, C is approximately -B^T and A_m^-1 is approximately Q_R.
    auto pressure_rhs = Teuchos::rcp(
        new Tpetra_MultiVector(blocks.pressure_map, 1));
    blocks.C->apply(*velocity_basis[iteration], *pressure_rhs);
    pressure_rhs->update(1.0, *continuity_residual, -1.0);

    pressure_basis[iteration] = Teuchos::rcp(
        new Tpetra_MultiVector(blocks.pressure_map, 1));
    const auto cg = solve_with_belos(
        "Pseudoblock CG",
        Teuchos::rcp_implicit_cast<Tpetra_Operator>(pressure),
        pressure_preconditioner,
        pressure_basis[iteration],
        pressure_rhs,
        linear_solver.CG.relTol,
        linear_solver.CG.absTol,
        linear_solver.CG.mItr,
        linear_solver.CG.sD);
    accumulate_inner_solve(linear_solver.CG, cg);
    ++cg_calls;
    // cg_failures counts the solves that Belos reports as not converged. The second
    // counter tests the true residual.
    cg_failures += !cg.converged;
    const double cg_target = std::max(
        linear_solver.CG.absTol, linear_solver.CG.relTol * cg.initial_norm);
    cg_true_residual_failures += !std::isfinite(cg.final_norm) ||
        cg.final_norm > cg_target * (1.0 + 1.e-6);

    // 3. Momentum correction: A_m U = R_m - B P
    //
    // The right-hand side is stored in the place of the image A_m U, which replaces it
    // below. The result U replaces the predictor.
    momentum_images[pressure_index] = Teuchos::rcp(
        new Tpetra_MultiVector(blocks.velocity_map, 1));
    blocks.B->apply(
        *pressure_basis[iteration], *momentum_images[pressure_index]);

    momentum_images[velocity_index] = Teuchos::rcp(
        new Tpetra_MultiVector(blocks.velocity_map, 1));
    momentum_images[velocity_index]->update(
        1.0, *momentum_residual, 0.0);
    momentum_images[velocity_index]->update(
        -1.0, *momentum_images[pressure_index], 1.0);

    const auto correction = solve_with_belos(
        "Block GMRES",
        Teuchos::rcp_implicit_cast<Tpetra_Operator>(momentum),
        momentum_preconditioner,
        velocity_basis[iteration],
        momentum_images[velocity_index],
        linear_solver.GM.relTol,
        linear_solver.GM.absTol,
        linear_solver.GM.mItr,
        linear_solver.GM.sD);
    accumulate_inner_solve(linear_solver.GM, correction);

    // Images of the two new directions (B P is already there)
    momentum->apply(
        *velocity_basis[iteration], *momentum_images[velocity_index]);

    continuity_images[pressure_index] = Teuchos::rcp(
        new Tpetra_MultiVector(blocks.pressure_map, 1));
    blocks.L->apply(
        *pressure_basis[iteration], *continuity_images[pressure_index]);

    continuity_images[velocity_index] = Teuchos::rcp(
        new Tpetra_MultiVector(blocks.pressure_map, 1));
    blocks.C->apply(
        *velocity_basis[iteration], *continuity_images[velocity_index]);

    // 4. Least squares: find the coefficients of all directions so far that give the
    // smallest residual. dense_matrix holds the dot products of the images with each other,
    // dense_rhs those with the right-hand side. Only the two new rows are computed.
    for (int row = pressure_index; row <= velocity_index; ++row) {
      for (int column = 0; column <= row; ++column) {
        const double value =
            dot(*momentum_images[column], *momentum_images[row]) +
            dot(*continuity_images[column], *continuity_images[row]);
        dense_matrix[column * max_basis + row] = value;
        dense_matrix[row * max_basis + column] = value;
      }
      dense_rhs[row] =
          dot(*momentum_images[row], *initial_momentum) +
          dot(*continuity_images[row], *initial_continuity);
    }

    old_coefficients = coefficients;
    if (!solve_projected_system(
            2 * (iteration + 1),
            max_basis,
            dense_matrix,
            dense_rhs,
            coefficients)) {
      break;
    }

    // New residual of both equations
    momentum_residual = residual_from_basis(
        *initial_momentum,
        momentum_images,
        coefficients,
        2 * (iteration + 1));
    continuity_residual = residual_from_basis(
        *initial_continuity,
        continuity_images,
        coefficients,
        2 * (iteration + 1));

    // Use the norm of the residual itself: ||r0||^2 - x.b loses its digits to
    // cancellation. Keep the best correction if the projection cannot make
    // progress. Rank loss alone is not failure.
    const double residual_momentum_norm = norm2(*momentum_residual);
    const double residual_continuity_norm = norm2(*continuity_residual);
    const double residual_squared =
        residual_momentum_norm * residual_momentum_norm +
        residual_continuity_norm * residual_continuity_norm;
    if (!std::isfinite(residual_squared) ||
        residual_squared >= ri_norm_squared) {
      coefficients = old_coefficients;
      break;
    }

    // Only accepted projections contribute to the returned correction.
    ri_norm_squared = residual_squared;
    completed_iterations = iteration + 1;
    active_basis = 2 * completed_iterations;
    if (ri_norm_squared <= tolerance_squared) {
      linear_solver.RI.success = true;
      break;
    }
  }

  // Residual of the continuity equation without the directions that were not accepted
  continuity_residual = residual_from_basis(
      *initial_continuity,
      continuity_images,
      coefficients,
      active_basis);

  ri_timer.stop();
  linear_solver.RI.callD = ri_timer.totalElapsedTime();
  linear_solver.RI.itr = completed_iterations;

  // Parts of the two equations in the squared residual norm, in percent
  const double final_continuity_norm = norm2(*continuity_residual);
  if (ri_norm_squared > 0.0) {
    linear_solver.Resc = static_cast<int>(
        100.0 * final_continuity_norm * final_continuity_norm /
        ri_norm_squared);
    linear_solver.Resm = 100 - linear_solver.Resc;
  } else {
    linear_solver.Resc = 0;
    linear_solver.Resm = 0;
  }

  // Reduction of the residual in the last iteration, as in ns_solver.cpp: 10 times the
  // natural logarithm of the norm ratio
  if (previous_ri_norm_squared > 0.0 && ri_norm_squared > 0.0) {
    linear_solver.RI.dB =
        5.0 * std::log(ri_norm_squared / previous_ri_norm_squared);
  } else {
    linear_solver.RI.dB = 0.0;
  }

  if (linear_solver.Resc < 0 || linear_solver.Resm < 0) {
    linear_solver.Resc = 0;
    linear_solver.Resm = 0;
    linear_solver.RI.dB = 0.0;
    ri_norm_squared = 0.0;
    if (trilinos_->comm == Teuchos::null ||
        trilinos_->comm->getRank() == 0) {
      std::cout << "[svMultiPhysics] WARNING: The Trilinos NS solver has "
                << "computed an ill-conditioned RI coefficient system."
                << std::endl;
    }
  }
  linear_solver.RI.fNorm = std::sqrt(ri_norm_squared);

  // Solution: sum of the accepted directions times their coefficients
  auto velocity_solution = Teuchos::rcp(
      new Tpetra_MultiVector(blocks.velocity_map, 1));
  auto pressure_solution = Teuchos::rcp(
      new Tpetra_MultiVector(blocks.pressure_map, 1));
  velocity_solution->putScalar(0.0);
  pressure_solution->putScalar(0.0);

  if (active_basis >= 2) {
    velocity_solution->update(
        coefficients[1], *velocity_basis[0], 0.0);
    pressure_solution->update(
        coefficients[0], *pressure_basis[0], 0.0);
    for (int iteration = 1;
         2 * iteration + 1 < active_basis;
         ++iteration) {
      const int pressure_index = 2 * iteration;
      const int velocity_index = pressure_index + 1;
      velocity_solution->update(
          coefficients[velocity_index], *velocity_basis[iteration], 1.0);
      pressure_solution->update(
          coefficients[pressure_index], *pressure_basis[iteration], 1.0);
    }
  }

  // Put velocity and pressure into one vector, undo the Jacobi scaling and copy the
  // solution to the host.
  block_topology_cache_->scatter(
      *velocity_solution, *pressure_solution, trilinos_->X);
  trilinos_->X->elementWiseMultiply(
      1.0, *trilinos_->X, *diagonal, 0.0);
  copy_solution_to_host(trilinos_, solution);
  total_timer.stop();
  // Print the largest times over the MPI processes, the counters and the norms.
  if (std::getenv("SV_TRILINOS_BIPN_STATS")) {
    const double local_times[] = {total_timer.totalElapsedTime(), schur_seconds,
        amg_seconds, linear_solver.CG.callD, linear_solver.GM.callD,
        operator_seconds,scaling_seconds,block_seconds};
    double times[8];
    Teuchos::reduceAll(*blocks.pressure_map->getComm(), Teuchos::REDUCE_MAX,
        8, local_times, times);
    if (blocks.pressure_map->getComm()->getRank() == 0) {
      std::cout << "BIPN_STATS " << std::setprecision(12)
          << "total_s=" << times[0] << " schur_setup_s=" << times[1]
          << " operator_setup_s=" << times[5]
          << " scaling_s=" << times[6] << " block_setup_s=" << times[7]
          << " amg_builds=" << pressure_muelu_cache_->build_count()
          << " amg_refreshes=" << pressure_muelu_cache_->reuse_count()
          << " amg_skips=" << pressure_muelu_cache_->skip_count()
          << " schur_product_cached=" << pressure_muelu_cache_->schur_product_cached()
          << " pressure_setup_s=" << times[2] << " cg_s=" << times[3]
          << " gmres_s=" << times[4] << " cg_iterations=" << linear_solver.CG.itr
          << " cg_calls=" << cg_calls << " cg_failures=" << cg_failures
          << " cg_true_residual_failures=" << cg_true_residual_failures
          << " gmres_iterations=" << linear_solver.GM.itr
          << " ri_iterations=" << linear_solver.RI.itr
          << " cg_success=" << linear_solver.CG.success
          << " ri_success=" << linear_solver.RI.success
          << " initial_norm=" << linear_solver.RI.iNorm
          << " final_norm=" << linear_solver.RI.fNorm << std::endl;
    }
  }
  reset_trilinos_state_after_solve(trilinos_);
}

} // namespace trilinos_bipartition

#endif
