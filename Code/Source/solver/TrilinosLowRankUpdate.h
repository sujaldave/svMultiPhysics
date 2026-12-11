// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef TRILINOS_LOW_RANK_UPDATE_H
#define TRILINOS_LOW_RANK_UPDATE_H

// Low-rank operator of the coupled (resistance) outlets.
//
// Each coupled Neumann outlet f adds the rank-one term
//
//   c_f * p_f * d_f^T
//
// to an operator, where p_f is the outlet's pressure load vector and d_f the
// derivative of its flow rate (face plus cap) with respect to the velocity;
// both are already scaled by sqrt(|R_f|) (see trilinos_bc_create_). The
// outlets are packed into two multivectors U = [c_f p_f] and V = [d_f], so
// applying all of them, Y += alpha U (V^T X), takes one distributed
// multiply and one reduction, however many outlets there are.

#ifdef WITH_TRILINOS

#include "trilinos_impl.h"

#include <mutex>
#include <vector>

namespace trilinos_bipartition {

class LowRankUpdate {
public:
  /// @brief Pack the outlets with a nonzero coefficient.
  /// @param map Map of the vectors (full system or velocity block).
  /// @param pressure_loads p_f of each outlet (may be null for an inactive outlet).
  /// @param flowrate_derivatives d_f of each outlet.
  /// @param coefficients c_f of each outlet; outlets with c_f = 0 are skipped.
  LowRankUpdate(const Teuchos::RCP<const Tpetra_Map>& map,
      const std::vector<Teuchos::RCP<Tpetra_MultiVector>>& pressure_loads,
      const std::vector<Teuchos::RCP<Tpetra_MultiVector>>& flowrate_derivatives,
      const std::vector<double>& coefficients);

  /// @brief Project a velocity-space update onto the pressure space:
  /// U_p = B^T U and V_p = B^T V, used by the explicit Schur operator.
  LowRankUpdate(const Tpetra_CrsMatrix& B, const LowRankUpdate& velocity);

  /// @brief Y += alpha * U (V^T X).
  void add(const Tpetra_MultiVector& X, Tpetra_MultiVector& Y, double alpha) const;

  /// @brief Number of active outlets.
  std::size_t rank() const { return rank_; }

private:
  std::size_t rank_ = 0;
  Teuchos::RCP<Tpetra_MultiVector> U_, V_;
  // Locally replicated map for the small rank x numVectors projection V^T X.
  Teuchos::RCP<const Tpetra_Map> coefficient_map_;
  mutable Teuchos::RCP<Tpetra_MultiVector> projection_;
  mutable std::mutex mutex_;
};

} // namespace trilinos_bipartition

#endif // WITH_TRILINOS

#endif // TRILINOS_LOW_RANK_UPDATE_H
