// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#include "TrilinosLowRankUpdate.h"

#ifdef WITH_TRILINOS

#include <stdexcept>

namespace trilinos_bipartition {

namespace {

// Copy one outlet into column col of U (scaled by its coefficient) and V.
void pack_column(Tpetra_MultiVector& U, Tpetra_MultiVector& V, const Tpetra_MultiVector& pressure_load,
    const Tpetra_MultiVector& flowrate_derivative, int col, double coefficient)
{
  auto u = U.getLocalViewDevice(Tpetra::Access::ReadWrite);
  auto v = V.getLocalViewDevice(Tpetra::Access::ReadWrite);
  auto p = pressure_load.getLocalViewDevice(Tpetra::Access::ReadOnly);
  auto d = flowrate_derivative.getLocalViewDevice(Tpetra::Access::ReadOnly);
  Kokkos::parallel_for("svmp_pack_outlet_factors",
      Kokkos::RangePolicy<typename Node::execution_space>(0, U.getLocalLength()),
      KOKKOS_LAMBDA(const int row) {
        u(row, col) = coefficient * p(row, 0);
        v(row, col) = d(row, 0);
      });
}

bool compatible(const Teuchos::RCP<Tpetra_MultiVector>& vector, const Tpetra_Map& map)
{
  return vector != Teuchos::null && vector->getMap()->isSameAs(map) && vector->getNumVectors() == 1;
}

} // namespace

LowRankUpdate::LowRankUpdate(const Teuchos::RCP<const Tpetra_Map>& map,
    const std::vector<Teuchos::RCP<Tpetra_MultiVector>>& pressure_loads,
    const std::vector<Teuchos::RCP<Tpetra_MultiVector>>& flowrate_derivatives,
    const std::vector<double>& coefficients)
{
  if (pressure_loads.size() != coefficients.size() || flowrate_derivatives.size() != coefficients.size()) {
    throw std::runtime_error("[LowRankUpdate] The outlet vector and coefficient counts differ.");
  }
  for (std::size_t i = 0; i < coefficients.size(); ++i) {
    if (coefficients[i] == 0.0 || pressure_loads[i] == Teuchos::null) {
      continue;
    }
    if (!compatible(pressure_loads[i], *map) || !compatible(flowrate_derivatives[i], *map)) {
      throw std::runtime_error("[LowRankUpdate] An outlet vector does not match the operator map.");
    }
    ++rank_;
  }
  if (rank_ == 0) {
    return;
  }

  U_ = Teuchos::rcp(new Tpetra_MultiVector(map, rank_));
  V_ = Teuchos::rcp(new Tpetra_MultiVector(map, rank_));
  coefficient_map_ = Teuchos::rcp(new Tpetra_Map(rank_, 0, map->getComm(), Tpetra::LocallyReplicated));
  int col = 0;
  for (std::size_t i = 0; i < coefficients.size(); ++i) {
    if (coefficients[i] == 0.0 || pressure_loads[i] == Teuchos::null) {
      continue;
    }
    pack_column(*U_, *V_, *pressure_loads[i], *flowrate_derivatives[i], col++, coefficients[i]);
  }
}

LowRankUpdate::LowRankUpdate(const Tpetra_CrsMatrix& B, const LowRankUpdate& velocity) :
  rank_(velocity.rank_), coefficient_map_(velocity.coefficient_map_)
{
  if (rank_ == 0) {
    return;
  }
  U_ = Teuchos::rcp(new Tpetra_MultiVector(B.getDomainMap(), rank_));
  V_ = Teuchos::rcp(new Tpetra_MultiVector(B.getDomainMap(), rank_));
  B.apply(*velocity.U_, *U_, Teuchos::TRANS);
  B.apply(*velocity.V_, *V_, Teuchos::TRANS);
}

void LowRankUpdate::add(const Tpetra_MultiVector& X, Tpetra_MultiVector& Y, double alpha) const
{
  if (rank_ == 0 || alpha == 0.0) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (projection_ == Teuchos::null || projection_->getNumVectors() != X.getNumVectors()) {
    projection_ = Teuchos::rcp(new Tpetra_MultiVector(coefficient_map_, X.getNumVectors()));
  }
  // V^T X is a distributed product reduced to a replicated rank x numVectors
  // matrix: one collective for all outlets and right-hand sides, including on
  // processes that own no outlet node.
  projection_->multiply(Teuchos::TRANS, Teuchos::NO_TRANS, 1.0, *V_, X, 0.0);
  Y.multiply(Teuchos::NO_TRANS, Teuchos::NO_TRANS, alpha, *U_, *projection_, 1.0);
}

} // namespace trilinos_bipartition

#endif // WITH_TRILINOS
