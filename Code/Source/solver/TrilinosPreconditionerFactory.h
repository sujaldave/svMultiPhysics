// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef TRILINOS_PRECONDITIONER_FACTORY_H
#define TRILINOS_PRECONDITIONER_FACTORY_H

/**
 * @file TrilinosPreconditionerFactory.h
 * @brief Declares reusable Trilinos preconditioner construction and attachment.
 */

#include "consts.h"

#ifdef WITH_TRILINOS

#include "trilinos_impl.h"

namespace trilinos_bipartition {

/**
 * @namespace trilinos_bipartition::preconditioners
 * @brief Constructs and owns preconditioners used by BIPN inner solves.
 *
 * Construction is deliberately separate from Belos problem attachment so one
 * expensive Ifpack2 or MueLu object can be reused by every inner solve for the
 * same Jacobian.
 */
namespace preconditioners {

/**
 * @enum SolverRole
 * @brief Identifies the vector space and Krylov method using a preconditioner.
 */
enum class SolverRole
{
  momentum_gmres, ///< Velocity-space GMRES predictor and correction solves.
  pressure_cg     ///< Pressure-space Schur CG solve.
};

class SchurMatrixStorage;    // S0 = L + B^T B with its graphs, defined in the .cpp file
class PreconditionerHandle;
struct PreconditionerReuseContext;

/**
 * @class MueLuReuseCache
 * @brief Owns one equation-local AMG hierarchy across Newton iterations.
 *
 * A cache is dedicated to one BIPN block role. The first use in a time step
 * builds a hierarchy; later uses in that same time step refresh it with
 * MueLu's RAP reuse policy. A time-step or topology-generation change forces
 * a complete rebuild for the original trilinos-ml policy. Schur AMG instead
 * uses RP transfer reuse across time steps, refreshing all numerical levels;
 * full graph/map, topology, and damping checks guard that cache.
 */
class MueLuReuseCache
{
  public:
    /**
     * @brief Return S0 = L + B^T B, the matrix of the Schur AMG.
     *
     * The first call builds the graphs and the values. A later call with the same
     * graphs computes only new values, in the same matrix. All processes must call
     * this function together.
     * @param L Pressure block.
     * @param B Gradient block (pressure to velocity).
     * @param generation Topology generation of the equation.
     * @return Matrix that this cache owns. The next call changes its values.
     */
    Teuchos::RCP<Tpetra_CrsMatrix> schur_matrix(
        const Teuchos::RCP<Tpetra_CrsMatrix>& L,
        const Teuchos::RCP<Tpetra_CrsMatrix>& B, std::size_t generation);

    /// @brief Whether S0 = L + B^T B uses the cached single-rank product.
    bool schur_product_cached() const;

    /// @brief Release the hierarchy and reset all reuse metadata and counters.
    void clear();

    /// @brief Return the currently retained MueLu hierarchy.
    const Teuchos::RCP<Tpetra_Operator>& hierarchy() const;

    /// @brief Return the time step associated with the retained hierarchy.
    int time_step() const;

    /// @brief Return the topology generation associated with the hierarchy.
    std::size_t topology_generation() const;

    /// @brief Return the number of complete hierarchy builds.
    std::size_t build_count() const;

    /// @brief Return the number of hierarchy refreshes (RP for Schur AMG).
    std::size_t reuse_count() const;

    /// @brief Return the number of Jacobians that kept this step's hierarchy
    ///        (SV_TRILINOS_AMG_REFRESH=step).
    std::size_t skip_count() const;

  private:
    /// @brief Whether the hierarchy of trilinos-ml can be refreshed for this matrix.
    bool matches(
        SolverRole role,
        const Tpetra_CrsMatrix& matrix,
        const PreconditionerReuseContext& reuse) const;

    /// @brief Store the data that matches() compares.
    void store_signature(
        SolverRole role,
        const Teuchos::RCP<Tpetra_CrsMatrix>& matrix,
        const PreconditionerReuseContext& reuse);

    // Schur AMG
    std::shared_ptr<SchurMatrixStorage> schur_storage_;
    bool schur_ = false;           // hierarchy_ is a complete Schur AMG hierarchy
    std::string coarse_policy_;    // options that the hierarchy was built with
    double damping_bound_ = 0.0;   // eigenvalue bound in the Jacobi damping
    Teuchos::RCP<const Tpetra_CrsGraph> schur_graph_;
    // Signature of the matrix that the hierarchy was built from
    bool initialized_ = false;
    SolverRole role_ = SolverRole::momentum_gmres;
    int time_step_ = -1;
    std::size_t topology_generation_ = 0;
    std::size_t global_rows_ = 0;
    std::size_t global_columns_ = 0;
    std::size_t global_entries_ = 0;
    std::size_t local_rows_ = 0;
    std::size_t local_entries_ = 0;
    // Counters for SV_TRILINOS_BIPN_STATS
    std::size_t build_count_ = 0;
    std::size_t reuse_count_ = 0;
    std::size_t skip_count_ = 0;
    // First guess of the power iteration (SV_TRILINOS_SCHUR_DAMPING=power)
    Teuchos::RCP<Tpetra_Vector> power_vector_;
    Teuchos::RCP<const Tpetra_Map> domain_map_;
    Teuchos::RCP<const Tpetra_Map> range_map_;
    Teuchos::RCP<Tpetra_Operator> hierarchy_;

    friend Teuchos::RCP<PreconditionerHandle> create_preconditioner(
        consts::PreconditionerType,
        SolverRole,
        const Teuchos::RCP<Tpetra_CrsMatrix>&,
        const Teuchos::RCP<Tpetra_Operator>&,
        const PreconditionerReuseContext&);
};

/**
 * @struct PreconditionerReuseContext
 * @brief Identifies when a cached MueLu hierarchy may be refreshed.
 */
struct PreconditionerReuseContext
{
  Teuchos::RCP<MueLuReuseCache> muelu_cache; ///< Role-specific hierarchy cache.
  int time_step = -1;                       ///< Current svMultiPhysics time step.
  std::size_t topology_generation = 0;      ///< Equation topology generation.
};

/** Build the sparse pressure preconditioning matrix L + B^T B.
 * B maps pressure to velocity. Tpetra handles distributed transpose products,
 * including off-rank contributions. Resistance remains in PressureSchurOperator;
 * its dense low-rank corrections are deliberately not inserted into this matrix.
 * The solver uses MueLuReuseCache::schur_matrix(), which keeps the graphs.
 */
Teuchos::RCP<Tpetra_CrsMatrix> build_schur_preconditioning_matrix(
    const Teuchos::RCP<Tpetra_CrsMatrix>& L,
    const Teuchos::RCP<Tpetra_CrsMatrix>& B);

/**
 * @brief Read MueLu overrides for the pressure Schur AMG from an XML file.
 *
 * The file is a Teuchos ParameterList of MueLu parameters. A Stratimikos file
 * (such as MueLu's example mg-gpu.xml) is also accepted: its
 * "Preconditioner Types"/"MueLu" sublist is used. So is a list whose only
 * entry is a "MueLu" sublist.
 * @throws std::runtime_error If the file cannot be read or parsed.
 */
Teuchos::RCP<const Teuchos::ParameterList> read_schur_amg_overrides(const std::string& path);

/**
 * @brief Merge user overrides into the built-in Schur AMG MueLu list.
 *
 * Overrides win; sublists (including "level N") are merged. Built-in
 * smoother parameters are dropped when the overrides change the smoother
 * (type, relaxation type, or separate pre/post smoothers), so no
 * Jacobi damping or Chebyshev setting leaks into another smoother. Built-in
 * coarse parameters are dropped likewise when "coarse: type" changes.
 * "reuse: type" RAP and full are rejected: they keep stale coarse matrices.
 * A hierarchy built without transfer reuse always uses "reuse: type" none.
 */
void apply_schur_amg_overrides(Teuchos::ParameterList& parameters,
    const Teuchos::ParameterList& overrides, bool reuse_transfers);

/**
 * @brief Construct and compute a reusable preconditioner.
 * @param type Registered Trilinos preconditioner type.
 * @param role Momentum-GMRES or pressure-CG usage.
 * @param matrix Fill-complete square matrix used for map validation and
 *        Ifpack2 or MueLu setup. For trilinos-schur-amg this must be L + B^T B
 *        from MueLuReuseCache::schur_matrix(). It may be null only for the
 *        diagonal policy.
 * @param resistance_operator Velocity-space resistance transform required by
 *        the resistance policy.
 * @param reuse Optional equation-local MueLu cache and current solve epoch.
 *        It is ignored by non-MueLu policies.
 * @return An owning handle whose left operator can be attached repeatedly.
 * @throws std::runtime_error For unsupported policies, incompatible matrices,
 *         a missing or map-incompatible resistance operator, or resistance
 *         requested for pressure.
 *
 * The diagonal policy returns a handle with a null left operator because BIPN
 * diagonal scaling is applied directly to the assembled system. If diagonal
 * repair is required for an algebraic preconditioner, the factory creates a
 * private matrix copy and never modifies @p matrix.
 */
Teuchos::RCP<PreconditionerHandle> create_preconditioner(
    consts::PreconditionerType type,
    SolverRole role,
    const Teuchos::RCP<Tpetra_CrsMatrix>& matrix,
    const Teuchos::RCP<Tpetra_Operator>& resistance_operator = Teuchos::null,
    const PreconditionerReuseContext& reuse = PreconditionerReuseContext());

/**
 * @class PreconditionerHandle
 * @brief Immutable owner of a computed Trilinos preconditioner.
 *
 * Concrete Ifpack2, MueLu, resistance, and any repaired setup matrix objects
 * remain alive for as long as the handle is retained. Accessors expose them
 * for later controlled reuse without permitting ownership to escape.
 */
class PreconditionerHandle
{
  public:
    /// @brief Return the configured preconditioner type.
    consts::PreconditionerType type() const;

    /// @brief Return the intended inner-solver role.
    SolverRole role() const;

    /// @brief Return the operator attached as the Belos left preconditioner.
    const Teuchos::RCP<Tpetra_Operator>& left_operator() const;

    /// @brief Return the matrix used to construct the preconditioner.
    const Teuchos::RCP<Tpetra_CrsMatrix>& setup_matrix() const;

    /// @brief Return the concrete Ifpack2 object, or null for other policies.
    const Teuchos::RCP<Ifpack2_Preconditioner>& ifpack_operator() const;

    /// @brief Return the MueLu hierarchy, or null for other policies.
    const Teuchos::RCP<Tpetra_Operator>& muelu_operator() const;

    /// @brief Return the resistance transform, or null for other policies.
    const Teuchos::RCP<Tpetra_Operator>& resistance_operator() const;

  private:
    PreconditionerHandle(
        consts::PreconditionerType type,
        SolverRole role);

    consts::PreconditionerType type_;
    SolverRole role_;
    Teuchos::RCP<Tpetra_CrsMatrix> setup_matrix_;
    Teuchos::RCP<Ifpack2_Preconditioner> ifpack_operator_;
    Teuchos::RCP<Tpetra_Operator> muelu_operator_;
    Teuchos::RCP<Tpetra_Operator> resistance_operator_;
    Teuchos::RCP<Tpetra_Operator> left_operator_;

    friend Teuchos::RCP<PreconditionerHandle> create_preconditioner(
        consts::PreconditionerType,
        SolverRole,
        const Teuchos::RCP<Tpetra_CrsMatrix>&,
        const Teuchos::RCP<Tpetra_Operator>&,
        const PreconditionerReuseContext&);
};

/**
 * @brief Attach an already-computed handle to a Belos linear problem.
 * @param preconditioner Handle returned by create_preconditioner(); null clears
 *        the left preconditioner.
 * @param belos_problem Problem receiving the left operator.
 * @throws std::runtime_error If @p belos_problem is null.
 */
void attach_preconditioner(
    const Teuchos::RCP<PreconditionerHandle>& preconditioner,
    const Teuchos::RCP<Belos_LinearProblem>& belos_problem);

} // namespace preconditioners
} // namespace trilinos_bipartition

#endif

#endif
