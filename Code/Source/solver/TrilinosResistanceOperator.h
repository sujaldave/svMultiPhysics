// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef TRILINOS_RESISTANCE_OPERATOR_H
#define TRILINOS_RESISTANCE_OPERATOR_H

// Resistance-based preconditioner ("trilinos-resistance").
//
// A coupled resistance outlet f with resistance R_f adds R_f S_f S_f^T to the
// momentum matrix, where S_f holds the integrals of N_A n over the outlet.
// This dense rank-one term is what makes these systems hard for algebraic
// preconditioners. FSILS handles it in its NS solver with a Sherman-Morrison
// inverse; this operator is the same inverse on a Tpetra map:
//
//   Q_R x = x - sum_f sign(R_f) / (1 + R_f ||S_f||^2) * p_f (d_f^T x)
//
// with p_f = sqrt(|R_f|) S_f (the outlet pressure load) and d_f its flow rate
// derivative, which also includes the cap of the outlet. The cap enters only
// the projection d_f^T x, not the update vector, as in FSILS.
//
// It is used two ways:
//  - as the momentum preconditioner of the NS bi-partition solver
//    (<GMRES_Preconditioner> trilinos-resistance), on the velocity block;
//  - inside the pressure Schur operator L + B^T Q_R B of that solver.

#ifdef WITH_TRILINOS

#include "trilinos_impl.h"
#include "TrilinosLowRankUpdate.h"

#include <memory>
#include <vector>

class TrilinosResistanceOperator final : public Tpetra_Operator
{
  public:
    /// @param map Domain and range map (full system or velocity block).
    /// @param pressure_loads p_f of each coupled outlet, on @p map.
    /// @param flowrate_derivatives d_f of each coupled outlet, on @p map.
    /// @param resistance_faces Resistance of each outlet (copied; compute()
    ///        fills in their norms and coefficients).
    TrilinosResistanceOperator(
        const Teuchos::RCP<const Tpetra_Map>& map,
        const std::vector<Teuchos::RCP<Tpetra_MultiVector>>& pressure_loads,
        const std::vector<Teuchos::RCP<Tpetra_MultiVector>>& flowrate_derivatives,
        const std::vector<Trilinos::ResistanceFaceData>& resistance_faces);

    /// @brief Compute ||S_f||^2 and the Sherman-Morrison coefficients (global
    /// reductions). Call after the vectors have their final Jacobi scaling and
    /// before the first apply().
    void compute();

    /// @brief True if at least one outlet has a nonzero resistance.
    bool has_active_resistance() const;

    const std::vector<Trilinos::ResistanceFaceData>& resistance_faces() const;

    /// @brief Y = beta Y + alpha Q_R X (no transpose).
    void apply(const Tpetra_MultiVector& X, Tpetra_MultiVector& Y,
        Teuchos::ETransp mode = Teuchos::NO_TRANS,
        Scalar_d alpha = Teuchos::ScalarTraits<Scalar_d>::one(),
        Scalar_d beta = Teuchos::ScalarTraits<Scalar_d>::zero()) const override;

    Teuchos::RCP<const Tpetra_Map> getDomainMap() const override;
    Teuchos::RCP<const Tpetra_Map> getRangeMap() const override;

    /// @brief The outlet terms of Q_R - I, for building the explicit Schur matrix.
    const trilinos_bipartition::LowRankUpdate& low_rank_update() const { return *low_rank_; }

  private:
    std::unique_ptr<trilinos_bipartition::LowRankUpdate> low_rank_;

    Teuchos::RCP<const Tpetra_Map> map_;
    std::vector<Teuchos::RCP<Tpetra_MultiVector>> pressure_loads_;
    std::vector<Teuchos::RCP<Tpetra_MultiVector>> flowrate_derivatives_;
    std::vector<Trilinos::ResistanceFaceData> resistance_faces_;
    bool computed_ = false;
};

#endif // WITH_TRILINOS

#endif // TRILINOS_RESISTANCE_OPERATOR_H
