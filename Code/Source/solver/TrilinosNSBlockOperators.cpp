// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#include "TrilinosNSBlockOperators.h"

/**
 * @file TrilinosNSBlockOperators.cpp
 * @brief Implements Tpetra block extraction and matrix-free NS operators.
 */

#ifdef WITH_TRILINOS

#include "Tpetra_CrsGraph.hpp"
#include "Tpetra_Export.hpp"

#include <mutex>
#include <stdexcept>

namespace trilinos_bipartition {

namespace {

using NSLocalMatrixDevice = Tpetra_CrsMatrix::local_matrix_device_type;
using NSOffsetView = Kokkos::View<
    std::size_t*, typename NSLocalMatrixDevice::device_type>;

/**
 * @brief Copy selected CRS values between device-local Tpetra matrices.
 *
 * A named namespace-scope functor avoids CUDA's restriction on extended
 * host/device lambdas declared inside private nested implementation classes.
 */
struct CopyCrsValuesFunctor
{
  NSLocalMatrixDevice source_matrix;
  NSLocalMatrixDevice destination_matrix;
  NSOffsetView source_offsets;

  KOKKOS_INLINE_FUNCTION
  void operator()(const std::size_t i) const
  {
    destination_matrix.values(i) = source_matrix.values(source_offsets(i));
  }
};

/// @brief Component of a scalar unknown: 0 to nsd-1 velocity, nsd pressure.
int dof_component(GO gid, GO index_base, int dof)
{
  int component = static_cast<int>((gid - index_base) % dof);
  if (component < 0) {
    component += dof;
  }
  return component;
}

/// @brief Map with the given global ids of this process, on the communicator of full_map.
Teuchos::RCP<const Tpetra_Map> make_submap(
    const Teuchos::RCP<const Tpetra_Map>& full_map,
    const std::vector<GO>& gids)
{
  return Teuchos::rcp(new Tpetra_Map(
      Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid(),
      Teuchos::ArrayView<const GO>(gids.data(), gids.size()),
      full_map->getIndexBase(),
      full_map->getComm()));
}

/// @brief Copy the rows of source that are in sub_map.
Teuchos::RCP<Tpetra_MultiVector> import_to_submap(
    const Tpetra_MultiVector& source,
    const Teuchos::RCP<const Tpetra_Map>& sub_map)
{
  if (sub_map == Teuchos::null) {
    throw std::runtime_error(
        "[TrilinosNSBlockOperators] ERROR: destination submap is null.");
  }

  auto target = Teuchos::rcp(
      new Tpetra_MultiVector(sub_map, source.getNumVectors()));
  Tpetra_Import importer(source.getMap(), sub_map);
  target->doImport(source, importer, Tpetra::INSERT);
  return target;
}

bool same_map(const Teuchos::RCP<const Tpetra_Map>& left,
    const Teuchos::RCP<const Tpetra_Map>& right)
{
  return left != Teuchos::null && right != Teuchos::null &&
    left->isSameAs(*right);
}

/// @brief Local graph of one block of the full matrix, and the position of
/// each of its entries in the values of the full matrix.
struct BlockPattern
{
  Tpetra_CrsGraph::local_graph_device_type graph;
  NSOffsetView source_offsets;
};

/// @brief Extract the block with the given rows and columns.
///
/// @param full    Local graph of the full matrix.
/// @param rows    Rows of the full matrix that are the rows of the block.
/// @param columns For each column of the full matrix, its column in the
///                block, or -1 if it is not in the block.
template <class HostGraph>
BlockPattern extract_block_pattern(const HostGraph& full, const std::vector<LO>& rows, const std::vector<LO>& columns)
{
  using LocalGraph = Tpetra_CrsGraph::local_graph_device_type;
  using RowMap = typename LocalGraph::row_map_type::non_const_type;
  using Entries = typename LocalGraph::entries_type::non_const_type;
  using Policy = Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>;
  const std::size_t num_rows = rows.size();

  RowMap row_map("svmp_ns_block_row_map", num_rows + 1);
  auto row_map_host = Kokkos::create_mirror_view(row_map);
  std::size_t count = 0;
  Kokkos::parallel_scan("svmp_ns_block_count", Policy(0, num_rows),
      [&](const std::size_t i, std::size_t& position, const bool final) {
        if (final) row_map_host(i) = position;
        for (auto entry = full.row_map(rows[i]); entry < full.row_map(rows[i] + 1); ++entry) {
          if (columns[full.entries(entry)] >= 0) ++position;
        }
      }, count);
  row_map_host(num_rows) = count;

  Entries entries(Kokkos::view_alloc(Kokkos::WithoutInitializing, "svmp_ns_block_entries"), count);
  NSOffsetView source_offsets(Kokkos::view_alloc(Kokkos::WithoutInitializing, "svmp_ns_block_offsets"), count);
  auto entries_host = Kokkos::create_mirror_view(entries);
  auto source_offsets_host = Kokkos::create_mirror_view(source_offsets);
  Kokkos::parallel_for("svmp_ns_block_fill", Policy(0, num_rows), [&](const std::size_t i) {
    std::size_t position = row_map_host(i);
    for (auto entry = full.row_map(rows[i]); entry < full.row_map(rows[i] + 1); ++entry) {
      const LO column = columns[full.entries(entry)];
      if (column >= 0) {
        entries_host(position) = column;
        source_offsets_host(position) = entry;
        ++position;
      }
    }
  });

  Kokkos::deep_copy(row_map, row_map_host);
  Kokkos::deep_copy(entries, entries_host);
  Kokkos::deep_copy(source_offsets, source_offsets_host);
  return {LocalGraph(entries, row_map), source_offsets};
}

} // namespace

class TrilinosNSBlockTopologyCache::Implementation
{
  public:
    using offset_view_type = NSOffsetView;

    /// Position in the values of the full matrix of each value of a block.
    struct ValuePlan
    {
      offset_view_type source_offsets;
    };

    bool initialized = false;
    std::size_t generation = 0;
    std::size_t full_topology_generation = 0;
    int nsd = 0;
    int dof = 0;
    Teuchos::RCP<const Tpetra_Map> full_map;
    Teuchos::RCP<const Tpetra_Map> velocity_map;
    Teuchos::RCP<const Tpetra_Map> pressure_map;
    Teuchos::RCP<Tpetra_CrsGraph> A_graph;
    Teuchos::RCP<Tpetra_CrsGraph> B_graph;
    Teuchos::RCP<Tpetra_CrsGraph> C_graph;
    Teuchos::RCP<Tpetra_CrsGraph> L_graph;
    Teuchos::RCP<Tpetra_Import> velocity_importer;
    Teuchos::RCP<Tpetra_Import> pressure_importer;
    Teuchos::RCP<Tpetra_Export> velocity_exporter;
    Teuchos::RCP<Tpetra_Export> pressure_exporter;
    ValuePlan A_plan;
    ValuePlan B_plan;
    ValuePlan C_plan;
    ValuePlan L_plan;

    bool matches(const Tpetra_CrsMatrix& matrix,
        std::size_t topology_generation, int new_nsd, int new_dof) const
    {
      return initialized &&
        full_topology_generation == topology_generation &&
        nsd == new_nsd && dof == new_dof &&
        same_map(full_map, matrix.getRowMap());
    }

    /// Copy the values of one block out of the full matrix, on the device.
    static void refresh_values(
        const Tpetra_CrsMatrix& source,
        Tpetra_CrsMatrix& destination,
        const ValuePlan& plan,
        const char* label)
    {
      const auto source_matrix = source.getLocalMatrixDevice();
      auto destination_matrix = destination.getLocalMatrixDevice();
      const auto source_offsets = plan.source_offsets;
      const std::size_t count = source_offsets.extent(0);
      Kokkos::parallel_for(
          label,
          Kokkos::RangePolicy<typename Node::execution_space>(0, count),
          CopyCrsValuesFunctor{
              source_matrix,
              destination_matrix,
              source_offsets});
    }

    void reset()
    {
      initialized = false;
      full_topology_generation = 0;
      nsd = 0;
      dof = 0;
      full_map = Teuchos::null;
      velocity_map = Teuchos::null;
      pressure_map = Teuchos::null;
      A_graph = Teuchos::null;
      B_graph = Teuchos::null;
      C_graph = Teuchos::null;
      L_graph = Teuchos::null;
      velocity_importer = Teuchos::null;
      pressure_importer = Teuchos::null;
      velocity_exporter = Teuchos::null;
      pressure_exporter = Teuchos::null;
      A_plan = ValuePlan{};
      B_plan = ValuePlan{};
      C_plan = ValuePlan{};
      L_plan = ValuePlan{};
    }
};

TrilinosNSBlockTopologyCache::TrilinosNSBlockTopologyCache() :
  implementation_(new Implementation())
{
}

TrilinosNSBlockTopologyCache::~TrilinosNSBlockTopologyCache() = default;

bool TrilinosNSBlockTopologyCache::ensure(
    const Tpetra_CrsMatrix& full_matrix,
    std::size_t full_topology_generation,
    int nsd,
    int dof)
{
  if (!full_matrix.isFillComplete()) {
    throw std::runtime_error(
        "[TrilinosNSBlockTopologyCache] ERROR: full matrix must be fill complete.");
  }
  if (nsd <= 0 || dof <= nsd) {
    throw std::runtime_error(
        "[TrilinosNSBlockTopologyCache] ERROR: require dof > nsd > 0.");
  }
  if (implementation_->matches(
          full_matrix, full_topology_generation, nsd, dof)) {
    return false;
  }

  implementation_->reset();
  auto& cache = *implementation_;
  cache.full_topology_generation = full_topology_generation;
  cache.nsd = nsd;
  cache.dof = dof;
  cache.full_map = full_matrix.getRowMap();
  const auto local_gids = cache.full_map->getLocalElementList();
  const GO index_base = cache.full_map->getIndexBase();

  // Rows of the blocks: the velocity and pressure rows of the full matrix, in
  // the same order.
  std::vector<GO> velocity_gids, pressure_gids;
  std::vector<LO> velocity_rows, pressure_rows;
  for (std::size_t row = 0; row < static_cast<std::size_t>(local_gids.size()); ++row) {
    const int component = dof_component(local_gids[row], index_base, dof);
    if (component < nsd) {
      velocity_gids.push_back(local_gids[row]);
      velocity_rows.push_back(static_cast<LO>(row));
    } else if (component == nsd) {
      pressure_gids.push_back(local_gids[row]);
      pressure_rows.push_back(static_cast<LO>(row));
    }
  }
  cache.velocity_map = make_submap(cache.full_map, velocity_gids);
  cache.pressure_map = make_submap(cache.full_map, pressure_gids);

  // Columns of the blocks, also in the order of the full matrix. The entries
  // of each block row then stay sorted.
  const auto full_column_map = full_matrix.getColMap();
  const auto column_gids = full_column_map->getLocalElementList();
  std::vector<GO> velocity_column_gids, pressure_column_gids;
  std::vector<LO> velocity_column(column_gids.size(), -1);
  std::vector<LO> pressure_column(column_gids.size(), -1);
  for (std::size_t column = 0; column < static_cast<std::size_t>(column_gids.size()); ++column) {
    const int component = dof_component(column_gids[column], index_base, dof);
    if (component < nsd) {
      velocity_column[column] = static_cast<LO>(velocity_column_gids.size());
      velocity_column_gids.push_back(column_gids[column]);
    } else if (component == nsd) {
      pressure_column[column] = static_cast<LO>(pressure_column_gids.size());
      pressure_column_gids.push_back(column_gids[column]);
    }
  }
  const auto velocity_column_map = make_submap(cache.full_map, velocity_column_gids);
  const auto pressure_column_map = make_submap(cache.full_map, pressure_column_gids);

  const auto full_graph = full_matrix.getCrsGraph()->getLocalGraphHost();
  auto extract = [&](Teuchos::RCP<Tpetra_CrsGraph>& graph, Implementation::ValuePlan& plan,
      const std::vector<LO>& rows, const std::vector<LO>& columns,
      const Teuchos::RCP<const Tpetra_Map>& row_map, const Teuchos::RCP<const Tpetra_Map>& column_map,
      const Teuchos::RCP<const Tpetra_Map>& domain_map) {
    BlockPattern block = extract_block_pattern(full_graph, rows, columns);
    graph = Teuchos::rcp(new Tpetra_CrsGraph(block.graph, row_map, column_map, domain_map, row_map));
    plan.source_offsets = block.source_offsets;
  };
  extract(cache.A_graph, cache.A_plan, velocity_rows, velocity_column,
      cache.velocity_map, velocity_column_map, cache.velocity_map);
  extract(cache.B_graph, cache.B_plan, velocity_rows, pressure_column,
      cache.velocity_map, pressure_column_map, cache.pressure_map);
  extract(cache.C_graph, cache.C_plan, pressure_rows, velocity_column,
      cache.pressure_map, velocity_column_map, cache.velocity_map);
  extract(cache.L_graph, cache.L_plan, pressure_rows, pressure_column,
      cache.pressure_map, pressure_column_map, cache.pressure_map);

  cache.velocity_importer = Teuchos::rcp(
      new Tpetra_Import(cache.full_map, cache.velocity_map));
  cache.pressure_importer = Teuchos::rcp(
      new Tpetra_Import(cache.full_map, cache.pressure_map));
  cache.velocity_exporter = Teuchos::rcp(
      new Tpetra_Export(cache.velocity_map, cache.full_map));
  cache.pressure_exporter = Teuchos::rcp(
      new Tpetra_Export(cache.pressure_map, cache.full_map));

  cache.initialized = true;
  ++cache.generation;
  return true;
}

bool TrilinosNSBlockTopologyCache::initialized() const
{
  return implementation_->initialized;
}

std::size_t TrilinosNSBlockTopologyCache::generation() const
{
  return implementation_->generation;
}

const Teuchos::RCP<const Tpetra_Map>&
TrilinosNSBlockTopologyCache::velocity_map() const
{
  return implementation_->velocity_map;
}

const Teuchos::RCP<const Tpetra_Map>&
TrilinosNSBlockTopologyCache::pressure_map() const
{
  return implementation_->pressure_map;
}

TrilinosNSBlockSystem TrilinosNSBlockTopologyCache::create_system(
    const Teuchos::RCP<Trilinos>& trilinos) const
{
  if (!implementation_->initialized || trilinos == Teuchos::null ||
      trilinos->K == Teuchos::null ||
      !same_map(implementation_->full_map, trilinos->K->getRowMap())) {
    throw std::runtime_error(
        "[TrilinosNSBlockTopologyCache] ERROR: cache and Trilinos state are incompatible.");
  }

  const auto& cache = *implementation_;
  TrilinosNSBlockSystem system;
  system.velocity_map = cache.velocity_map;
  system.pressure_map = cache.pressure_map;
  // New matrices on the kept graphs, with the values of this Jacobian
  system.A = Teuchos::rcp(new Tpetra_CrsMatrix(cache.A_graph));
  system.B = Teuchos::rcp(new Tpetra_CrsMatrix(cache.B_graph));
  system.C = Teuchos::rcp(new Tpetra_CrsMatrix(cache.C_graph));
  system.L = Teuchos::rcp(new Tpetra_CrsMatrix(cache.L_graph));
  system.A->fillComplete(cache.velocity_map, cache.velocity_map);
  system.B->fillComplete(cache.pressure_map, cache.velocity_map);
  system.C->fillComplete(cache.velocity_map, cache.pressure_map);
  system.L->fillComplete(cache.pressure_map, cache.pressure_map);
  Implementation::refresh_values(
      *trilinos->K, *system.A, cache.A_plan, "svmp_ns_refresh_A");
  Implementation::refresh_values(
      *trilinos->K, *system.B, cache.B_plan, "svmp_ns_refresh_B");
  Implementation::refresh_values(
      *trilinos->K, *system.C, cache.C_plan, "svmp_ns_refresh_C");
  Implementation::refresh_values(
      *trilinos->K, *system.L, cache.L_plan, "svmp_ns_refresh_L");
  Kokkos::fence("svmp_ns_block_value_refresh");

  // Vectors of the coupled outlets on the velocity rows, null for outlets without a resistance
  system.pressure_loads.reserve(trilinos->bdryPressureLoadVec_list.size());
  for (std::size_t i=0; i<trilinos->bdryPressureLoadVec_list.size(); ++i) {
    const auto& vector=trilinos->bdryPressureLoadVec_list[i];
    const bool active=i>=trilinos->resistanceFaces.size() || trilinos->resistanceFaces[i].resistance!=0.0;
    system.pressure_loads.push_back(
        !active || vector == Teuchos::null ? Teuchos::null : extract_velocity(*vector));
  }
  system.flowrate_derivatives.reserve(trilinos->bdryFlowrateDerivativeVec_list.size());
  for (std::size_t i=0; i<trilinos->bdryFlowrateDerivativeVec_list.size(); ++i) {
    const auto& vector=trilinos->bdryFlowrateDerivativeVec_list[i];
    const bool active=i>=trilinos->resistanceFaces.size() || trilinos->resistanceFaces[i].resistance!=0.0;
    system.flowrate_derivatives.push_back(
        !active || vector == Teuchos::null ? Teuchos::null : extract_velocity(*vector));
  }
  return system;
}

Teuchos::RCP<Tpetra_MultiVector>
TrilinosNSBlockTopologyCache::extract_velocity(
    const Tpetra_MultiVector& source) const
{
  if (!implementation_->initialized ||
      !same_map(source.getMap(), implementation_->full_map)) {
    throw std::runtime_error(
        "[TrilinosNSBlockTopologyCache] ERROR: velocity import map mismatch.");
  }
  auto target = Teuchos::rcp(new Tpetra_MultiVector(
      implementation_->velocity_map, source.getNumVectors()));
  target->doImport(
      source, *implementation_->velocity_importer, Tpetra::INSERT);
  return target;
}

Teuchos::RCP<Tpetra_MultiVector>
TrilinosNSBlockTopologyCache::extract_pressure(
    const Tpetra_MultiVector& source) const
{
  if (!implementation_->initialized ||
      !same_map(source.getMap(), implementation_->full_map)) {
    throw std::runtime_error(
        "[TrilinosNSBlockTopologyCache] ERROR: pressure import map mismatch.");
  }
  auto target = Teuchos::rcp(new Tpetra_MultiVector(
      implementation_->pressure_map, source.getNumVectors()));
  target->doImport(
      source, *implementation_->pressure_importer, Tpetra::INSERT);
  return target;
}

void TrilinosNSBlockTopologyCache::scatter(
    const Tpetra_MultiVector& velocity,
    const Tpetra_MultiVector& pressure,
    const Teuchos::RCP<Tpetra_Vector>& full_vector) const
{
  if (!implementation_->initialized || full_vector == Teuchos::null ||
      !same_map(full_vector->getMap(), implementation_->full_map) ||
      !same_map(velocity.getMap(), implementation_->velocity_map) ||
      !same_map(pressure.getMap(), implementation_->pressure_map) ||
      velocity.getNumVectors() != 1 || pressure.getNumVectors() != 1) {
    throw std::runtime_error(
        "[TrilinosNSBlockTopologyCache] ERROR: scatter map or column mismatch.");
  }
  full_vector->putScalar(0.0);
  full_vector->doExport(
      velocity, *implementation_->velocity_exporter, Tpetra::INSERT);
  full_vector->doExport(
      pressure, *implementation_->pressure_exporter, Tpetra::INSERT);
}

void TrilinosNSBlockTopologyCache::clear()
{
  implementation_->reset();
}

MomentumOperator::MomentumOperator(
    const Teuchos::RCP<Tpetra_CrsMatrix>& A,
    const std::vector<Teuchos::RCP<Tpetra_MultiVector>>& pressure_loads,
    const std::vector<Teuchos::RCP<Tpetra_MultiVector>>& flowrate_derivatives) :
  A_(A),
  pressure_loads_(pressure_loads),
  flowrate_derivatives_(flowrate_derivatives)
{
  if (A_ == Teuchos::null || !A_->isFillComplete()) {
    throw std::runtime_error(
        "[MomentumOperator] ERROR: A must be non-null and fill complete.");
  }

  const auto map = A_->getDomainMap();
  if (!same_map(map, A_->getRangeMap())) {
    throw std::runtime_error(
        "[MomentumOperator] ERROR: A must have identical domain and range maps.");
  }

  for (const auto& vector : pressure_loads_) {
    if (vector != Teuchos::null &&
        (!same_map(vector->getMap(), map) || vector->getNumVectors() != 1)) {
      throw std::runtime_error(
          "[MomentumOperator] ERROR: outlet pressure loads must have one column on the velocity map.");
    }
  }
  for (const auto& vector : flowrate_derivatives_) {
    if (vector != Teuchos::null &&
        (!same_map(vector->getMap(), map) || vector->getNumVectors() != 1)) {
      throw std::runtime_error(
          "[MomentumOperator] ERROR: outlet flow rate derivatives must have one column on the velocity map.");
    }
  }
  // Coefficient 1 for every outlet: A_m = A + sum_f p_f d_f^T.
  low_rank_.reset(new LowRankUpdate(A_->getRangeMap(),pressure_loads_,flowrate_derivatives_,
      std::vector<double>(pressure_loads_.size(),1.0)));
}

void MomentumOperator::apply(const Tpetra_MultiVector& X,
    Tpetra_MultiVector& Y, Teuchos::ETransp mode, Scalar_d alpha,
    Scalar_d beta) const
{
  if (mode != Teuchos::NO_TRANS && !pressure_loads_.empty()) {
    throw std::runtime_error(
        "[MomentumOperator] ERROR: transpose apply is unsupported with coupled boundary vectors.");
  }
  if (X.getNumVectors() != Y.getNumVectors()) {
    throw std::runtime_error(
        "[MomentumOperator] ERROR: input and output column counts differ.");
  }

  A_->apply(X, Y, mode, alpha, beta);
  if (pressure_loads_.empty()) {
    return;
  }

  low_rank_->add(X,Y,alpha);
}

Teuchos::RCP<const Tpetra_Map> MomentumOperator::getDomainMap() const
{
  return A_->getDomainMap();
}

Teuchos::RCP<const Tpetra_Map> MomentumOperator::getRangeMap() const
{
  return A_->getRangeMap();
}

/// Work vectors of apply(), kept as long as the number of columns is the same.
class PressureSchurOperator::Workspace
{
  public:
    void ensure(const Teuchos::RCP<const Tpetra_Map>& pressure_map,
        const Teuchos::RCP<const Tpetra_Map>& velocity_map,
        std::size_t num_vectors)
    {
      if (result != Teuchos::null &&
          result->getNumVectors() == num_vectors) {
        return;
      }
      result = Teuchos::rcp(
          new Tpetra_MultiVector(pressure_map, num_vectors));
      velocity = Teuchos::rcp(
          new Tpetra_MultiVector(velocity_map, num_vectors));
      transformed_velocity = Teuchos::rcp(
          new Tpetra_MultiVector(velocity_map, num_vectors));
      pressure = Teuchos::rcp(
          new Tpetra_MultiVector(pressure_map, num_vectors));
    }

    std::mutex mutex;
    Teuchos::RCP<Tpetra_MultiVector> result;
    Teuchos::RCP<Tpetra_MultiVector> velocity;
    Teuchos::RCP<Tpetra_MultiVector> transformed_velocity;
    Teuchos::RCP<Tpetra_MultiVector> pressure;
};

PressureSchurOperator::PressureSchurOperator(
    const Teuchos::RCP<Tpetra_CrsMatrix>& L,
    const Teuchos::RCP<Tpetra_CrsMatrix>& B,
    const Teuchos::RCP<Tpetra_Operator>& resistance_operator) :
  L_(L),
  B_(B),
  resistance_operator_(resistance_operator),
  workspace_(new Workspace())
{
  if (L_ == Teuchos::null || B_ == Teuchos::null ||
      !L_->isFillComplete() || !B_->isFillComplete()) {
    throw std::runtime_error(
        "[PressureSchurOperator] ERROR: L and B must be non-null and fill complete.");
  }
  if (!same_map(L_->getDomainMap(), L_->getRangeMap()) ||
      !same_map(B_->getDomainMap(), L_->getDomainMap())) {
    throw std::runtime_error(
        "[PressureSchurOperator] ERROR: pressure maps of L and B are incompatible.");
  }
  if (resistance_operator_ != Teuchos::null &&
      (!same_map(resistance_operator_->getDomainMap(), B_->getRangeMap()) ||
       !same_map(resistance_operator_->getRangeMap(), B_->getRangeMap()))) {
    throw std::runtime_error(
        "[PressureSchurOperator] ERROR: resistance operator must act on the velocity map.");
  }
}

PressureSchurOperator::~PressureSchurOperator() = default;

void PressureSchurOperator::apply(const Tpetra_MultiVector& X,
    Tpetra_MultiVector& Y, Teuchos::ETransp mode, Scalar_d alpha,
    Scalar_d beta) const
{
  if (mode != Teuchos::NO_TRANS) {
    throw std::runtime_error(
        "[PressureSchurOperator] ERROR: transpose apply is not supported.");
  }
  if (X.getNumVectors() != Y.getNumVectors()) {
    throw std::runtime_error(
        "[PressureSchurOperator] ERROR: input and output column counts differ.");
  }

  std::lock_guard<std::mutex> lock(workspace_->mutex);
  workspace_->ensure(
      getRangeMap(), B_->getRangeMap(), X.getNumVectors());
  auto& result = *workspace_->result;
  auto& velocity = *workspace_->velocity;
  auto& transformed_velocity = *workspace_->transformed_velocity;
  auto& pressure = *workspace_->pressure;

  // result = L X + B^T Q_R B X
  L_->apply(X, result);
  B_->apply(X, velocity);
  if (resistance_operator_ != Teuchos::null) {
    resistance_operator_->apply(velocity, transformed_velocity);
  } else {
    transformed_velocity.update(1.0, velocity, 0.0);
  }
  B_->apply(transformed_velocity, pressure, Teuchos::TRANS);
  result.update(1.0, pressure, 1.0);
  Y.update(alpha, result, beta);
}

Teuchos::RCP<const Tpetra_Map> PressureSchurOperator::getDomainMap() const
{
  return L_->getDomainMap();
}

Teuchos::RCP<const Tpetra_Map> PressureSchurOperator::getRangeMap() const
{
  return L_->getRangeMap();
}

TrilinosNSBlockSystem build_trilinos_ns_block_system(
    const Teuchos::RCP<Trilinos>& trilinos,
    int nsd,
    int dof)
{
  if (trilinos == Teuchos::null || trilinos->K == Teuchos::null ||
      !trilinos->K->isFillComplete()) {
    throw std::runtime_error(
        "[TrilinosNSBlockOperators] ERROR: full matrix must be non-null and fill complete.");
  }
  TrilinosNSBlockTopologyCache cache;
  cache.ensure(*trilinos->K, 1, nsd, dof);
  return cache.create_system(trilinos);
}

TrilinosNSBlockSystem build_trilinos_ns_block_system(
    const Teuchos::RCP<Trilinos>& trilinos,
    int nsd,
    int dof,
    std::size_t full_topology_generation,
    TrilinosNSBlockTopologyCache& cache)
{
  if (trilinos == Teuchos::null || trilinos->K == Teuchos::null ||
      !trilinos->K->isFillComplete()) {
    throw std::runtime_error(
        "[TrilinosNSBlockOperators] ERROR: full matrix must be non-null and fill complete.");
  }
  cache.ensure(
      *trilinos->K, full_topology_generation, nsd, dof);
  return cache.create_system(trilinos);
}

Teuchos::RCP<Tpetra_MultiVector> extract_subvector(
    const Tpetra_MultiVector& source,
    const Teuchos::RCP<const Tpetra_Map>& sub_map)
{
  return import_to_submap(source, sub_map);
}

void scatter_subvectors_to_full_vector(
    const Tpetra_MultiVector& velocity,
    const Tpetra_MultiVector& pressure,
    const Teuchos::RCP<Tpetra_Vector>& full_vector)
{
  if (full_vector == Teuchos::null) {
    throw std::runtime_error(
        "[TrilinosNSBlockOperators] ERROR: full destination vector is null.");
  }
  if (velocity.getNumVectors() != 1 || pressure.getNumVectors() != 1) {
    throw std::runtime_error(
        "[TrilinosNSBlockOperators] ERROR: scatter requires one-column subvectors.");
  }

  full_vector->putScalar(0.0);
  Tpetra::Export<LO, GO, Node> velocity_exporter(
      velocity.getMap(), full_vector->getMap());
  Tpetra::Export<LO, GO, Node> pressure_exporter(
      pressure.getMap(), full_vector->getMap());
  full_vector->doExport(velocity, velocity_exporter, Tpetra::INSERT);
  full_vector->doExport(pressure, pressure_exporter, Tpetra::INSERT);
}

} // namespace trilinos_bipartition

#endif
