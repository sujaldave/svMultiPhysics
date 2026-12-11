// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#include "TrilinosResistanceOperator.h"

#ifdef WITH_TRILINOS

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

TrilinosResistanceOperator::TrilinosResistanceOperator(
    const Teuchos::RCP<const Tpetra_Map>& map,
    const std::vector<Teuchos::RCP<Tpetra_MultiVector>>& pressure_loads,
    const std::vector<Teuchos::RCP<Tpetra_MultiVector>>& flowrate_derivatives,
    const std::vector<Trilinos::ResistanceFaceData>& resistance_faces) :
  map_(map),
  pressure_loads_(pressure_loads),
  flowrate_derivatives_(flowrate_derivatives),
  resistance_faces_(resistance_faces)
{
  if (map_ == Teuchos::null) {
    throw std::runtime_error("[TrilinosResistanceOperator] The map is null.");
  }
  if (pressure_loads_.size() != flowrate_derivatives_.size()) {
    throw std::runtime_error("[TrilinosResistanceOperator] The outlet vector counts differ.");
  }
}

void TrilinosResistanceOperator::compute()
{
  const std::size_t num_faces = std::min(pressure_loads_.size(), resistance_faces_.size());
  std::vector<double> coefficients(pressure_loads_.size(), 0.0);

  for (std::size_t i = 0; i < resistance_faces_.size(); ++i) {
    resistance_faces_[i].s_tilde_norm2 = 0.0;
    resistance_faces_[i].alpha = 0.0;
  }

  for (std::size_t i = 0; i < num_faces; ++i) {
    auto& face = resistance_faces_[i];
    const double resistance = face.resistance;
    if (resistance == 0.0 || pressure_loads_[i] == Teuchos::null) {
      continue;
    }
    if (!pressure_loads_[i]->getMap()->isSameAs(*map_) || pressure_loads_[i]->getNumVectors() != 1) {
      throw std::runtime_error("[TrilinosResistanceOperator] An outlet vector does not match the operator map.");
    }

    // ||S_f||^2 = ||p_f||^2 / |R_f|, as nS in the FSILS NS solver.
    Teuchos::Array<Scalar_d> norm2(1);
    pressure_loads_[i]->dot(*pressure_loads_[i], norm2());
    face.s_tilde_norm2 = norm2[0] / std::abs(resistance);

    const double denominator = 1.0 + resistance * face.s_tilde_norm2;
    if (std::abs(denominator) <= std::numeric_limits<double>::epsilon()) {
      throw std::runtime_error("[TrilinosResistanceOperator] Singular resistance transform for face " +
          std::to_string(face.face_id) + ".");
    }
    // alpha_f is the coefficient of R_f S_f S_f^T in the inverse. Since p_f
    // already carries sqrt(|R_f|) twice, the coefficient of p_f d_f^T is
    // -sign(R_f) / denominator.
    face.alpha = -resistance / denominator;
    coefficients[i] = -(resistance > 0.0 ? 1.0 : -1.0) / denominator;
  }

  low_rank_ = std::make_unique<trilinos_bipartition::LowRankUpdate>(map_, pressure_loads_, flowrate_derivatives_,
      coefficients);
  computed_ = true;
}

bool TrilinosResistanceOperator::has_active_resistance() const
{
  const std::size_t num_faces = std::min(pressure_loads_.size(), resistance_faces_.size());
  for (std::size_t i = 0; i < num_faces; ++i) {
    if (resistance_faces_[i].resistance != 0.0 && pressure_loads_[i] != Teuchos::null) {
      return true;
    }
  }
  return false;
}

const std::vector<Trilinos::ResistanceFaceData>& TrilinosResistanceOperator::resistance_faces() const
{
  return resistance_faces_;
}

void TrilinosResistanceOperator::apply(const Tpetra_MultiVector& X, Tpetra_MultiVector& Y, Teuchos::ETransp mode,
    Scalar_d alpha, Scalar_d beta) const
{
  if (mode != Teuchos::NO_TRANS) {
    throw std::runtime_error("[TrilinosResistanceOperator] Transpose apply is not supported.");
  }
  if (X.getNumVectors() != Y.getNumVectors()) {
    throw std::runtime_error("[TrilinosResistanceOperator] Input and output column counts differ.");
  }
  if (!X.getMap()->isSameAs(*map_) || !Y.getMap()->isSameAs(*map_)) {
    throw std::runtime_error("[TrilinosResistanceOperator] Input or output map does not match the operator map.");
  }
  if (!computed_ && has_active_resistance()) {
    throw std::runtime_error("[TrilinosResistanceOperator] compute() must be called before apply().");
  }

  // Y = beta Y + alpha X, then the outlet terms.
  Y.update(alpha, X, beta);
  if (low_rank_) {
    low_rank_->add(X, Y, alpha);
  }
}

Teuchos::RCP<const Tpetra_Map> TrilinosResistanceOperator::getDomainMap() const
{
  return map_;
}

Teuchos::RCP<const Tpetra_Map> TrilinosResistanceOperator::getRangeMap() const
{
  return map_;
}

#endif // WITH_TRILINOS
