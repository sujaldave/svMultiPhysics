// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifdef WITH_TRILINOS

#include "TrilinosAssembly.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace trilinos_assembly {

namespace {

template <typename T>
bool same_prefix(const std::vector<T>& cached, const Vector<int>& candidate, int count)
{
  if (static_cast<int>(cached.size()) != count || candidate.size() < count) {
    return false;
  }
  return std::equal(cached.begin(), cached.end(), candidate.data());
}

std::vector<int> copy_prefix(const Vector<int>& source, int count, const char* name)
{
  if (source.size() < count) {
    throw std::runtime_error(std::string("[trilinos_assembly::Topology] ") + name + " is too short.");
  }
  return std::vector<int>(source.data(), source.data() + count);
}

[[noreturn]] void missing_entry(int row_node, int col_node)
{
  throw std::runtime_error("[trilinos_assembly] The node pair (" + std::to_string(row_node) + ", " +
      std::to_string(col_node) + ") is not in the matrix sparsity pattern.");
}

// Labels every value of the owned matrix with a global id (its local index
// plus the first id of this process). Kept at namespace scope so that CUDA
// builds can lower it (extended lambdas are not allowed in constructors).
struct LabelValues {
  Tpetra_CrsMatrix::local_matrix_device_type matrix;
  GO first_id;

  KOKKOS_INLINE_FUNCTION
  void operator()(const int k) const { matrix.values(k) = static_cast<double>(first_id + k); }
};

} // namespace

/////////////////////////////////////////////////////////////////
//                       T o p o l o g y                       //
/////////////////////////////////////////////////////////////////

bool Topology::layout_unchanged(int comm_size, int num_owned_nodes, int num_nodes, int nnz,
    const Vector<int>& ltg_sorted, const Vector<int>& ltg_unsorted,
    const Vector<int>& row_ptr, const Vector<int>& col_ptr, int dof) const
{
  return comm_size_ == comm_size && num_owned_nodes_ == num_owned_nodes && num_nodes_ == num_nodes &&
      nnz_ == nnz && dof_ == dof &&
      same_prefix(ltg_sorted_, ltg_sorted, num_nodes) &&
      same_prefix(ltg_unsorted_, ltg_unsorted, num_nodes) &&
      same_prefix(row_ptr_, row_ptr, num_nodes + 1) &&
      same_prefix(col_ptr_, col_ptr, nnz);
}

bool Topology::ensure(const Teuchos::RCP<const Teuchos::Comm<int>>& comm, int num_owned_nodes, int num_nodes,
    int nnz, const Vector<int>& ltg_sorted, const Vector<int>& ltg_unsorted,
    const Vector<int>& row_ptr, const Vector<int>& col_ptr, int dof)
{
  if (initialized() && layout_unchanged(comm->getSize(), num_owned_nodes, num_nodes, nnz, ltg_sorted,
      ltg_unsorted, row_ptr, col_ptr, dof)) {
    return false;
  }

  if (dof <= 0 || num_owned_nodes < 0 || num_nodes < num_owned_nodes || nnz < 0) {
    throw std::runtime_error("[trilinos_assembly::Topology] Invalid matrix dimensions.");
  }

  const std::size_t next_generation = generation_ + 1;
  clear();

  comm_size_ = comm->getSize();
  num_owned_nodes_ = num_owned_nodes;
  num_nodes_ = num_nodes;
  nnz_ = nnz;
  dof_ = dof;
  ltg_sorted_ = copy_prefix(ltg_sorted, num_nodes, "ltg_sorted");
  ltg_unsorted_ = copy_prefix(ltg_unsorted, num_nodes, "ltg_unsorted");
  row_ptr_ = copy_prefix(row_ptr, num_nodes + 1, "row_ptr");
  col_ptr_ = copy_prefix(col_ptr, nnz, "col_ptr");

  if (row_ptr_.front() != 0 || row_ptr_.back() != nnz) {
    throw std::runtime_error("[trilinos_assembly::Topology] row_ptr does not match nnz.");
  }

  // Maps: owned nodes are the first num_owned_nodes in linear solver order.
  std::vector<GO> owned_gids;
  std::vector<GO> overlap_gids;
  owned_gids.reserve(static_cast<std::size_t>(num_owned_nodes) * dof);
  overlap_gids.reserve(static_cast<std::size_t>(num_nodes) * dof);
  for (int n = 0; n < num_nodes; ++n) {
    for (int d = 0; d < dof; ++d) {
      const GO gid = static_cast<GO>(ltg_sorted_[n]) * dof + d;
      if (n < num_owned_nodes) {
        owned_gids.push_back(gid);
      }
      overlap_gids.push_back(gid);
    }
  }

  const auto invalid = Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid();
  map_ = Teuchos::rcp(new Tpetra_Map(invalid, Teuchos::arrayView(owned_gids.data(), owned_gids.size()), 0, comm));
  ghost_map_ = Teuchos::rcp(new Tpetra_Map(invalid, Teuchos::arrayView(overlap_gids.data(), overlap_gids.size()), 0, comm));

  // Local node of each global node id, to size the rows of both graphs.
  std::unordered_map<GO, int> local_node;
  local_node.reserve(num_nodes);
  for (int n = 0; n < num_nodes; ++n) {
    local_node[ltg_unsorted_[n]] = n;
  }

  auto row_entries = [&](const Teuchos::RCP<const Tpetra_Map>& row_map) {
    std::vector<std::size_t> entries(row_map->getLocalNumElements());
    for (std::size_t lid = 0; lid < entries.size(); ++lid) {
      const GO node_gid = row_map->getGlobalElement(static_cast<LO>(lid)) / dof;
      const int n = local_node.at(node_gid);
      entries[lid] = static_cast<std::size_t>(row_ptr_[n + 1] - row_ptr_[n]) * dof;
    }
    return entries;
  };

  owned_graph_ = Teuchos::rcp(new Tpetra_CrsGraph(map_, row_entries(map_)));
  // On one process no row is shared, and both graphs are the same.
  overlap_is_owned_ = (comm_size_ == 1);
  overlap_graph_ = overlap_is_owned_ ? owned_graph_
      : Teuchos::rcp(new Tpetra_CrsGraph(ghost_map_, row_entries(ghost_map_)));

  // Rows of ghost nodes go into the owned graph as nonlocal entries and are
  // merged with the owning process at fillComplete().
  std::vector<GO> row_cols;
  for (int n = 0; n < num_nodes; ++n) {
    const int begin = row_ptr_[n];
    const int count = row_ptr_[n + 1] - begin;
    row_cols.resize(static_cast<std::size_t>(count) * dof);
    for (int e = 0; e < count; ++e) {
      const GO col_node = ltg_unsorted_[col_ptr_[begin + e]];
      for (int cd = 0; cd < dof; ++cd) {
        row_cols[e * dof + cd] = col_node * dof + cd;
      }
    }
    for (int d = 0; d < dof; ++d) {
      const GO row_gid = static_cast<GO>(ltg_unsorted_[n]) * dof + d;
      owned_graph_->insertGlobalIndices(row_gid, row_cols);
      if (!overlap_is_owned_) {
        overlap_graph_->insertGlobalIndices(row_gid, row_cols);
      }
    }
  }

  owned_graph_->fillComplete();
  if (!overlap_is_owned_) {
    overlap_graph_->fillComplete(map_, map_);
  }

  importer_ = Teuchos::rcp(new Tpetra_Import(map_, ghost_map_));
  exporter_ = Teuchos::rcp(new Tpetra_Export(ghost_map_, map_));

  // Overlap vector position of every (node, component).
  rhs_lids_.resize(static_cast<std::size_t>(num_nodes) * dof);
  for (int n = 0; n < num_nodes; ++n) {
    for (int d = 0; d < dof; ++d) {
      const LO lid = ghost_map_->getLocalElement(static_cast<GO>(ltg_unsorted_[n]) * dof + d);
      if (lid == Teuchos::OrdinalTraits<LO>::invalid()) {
        throw std::runtime_error("[trilinos_assembly::Topology] A local node is missing from the overlap map.");
      }
      rhs_lids_[n * dof + d] = lid;
    }
  }

  // Position in the overlap CRS values of every scalar entry of every nodal
  // CSR entry. Column indices are searched in each local row once here.
  const auto graph = overlap_graph_->getLocalGraphHost();
  const auto col_map = overlap_graph_->getColMap();
  if (graph.entries.extent(0) > static_cast<std::size_t>(std::numeric_limits<LO>::max())) {
    throw std::runtime_error("[trilinos_assembly::Topology] Too many local matrix entries for the ordinal type.");
  }
  entry_offsets_.resize(static_cast<std::size_t>(nnz) * dof * dof);

  // Local column of each (node, component). The loop below runs on several
  // threads, so it only reads and a missing entry is reported after it.
  std::vector<LO> column_lids(static_cast<std::size_t>(num_nodes) * dof);
  for (int n = 0; n < num_nodes; ++n) {
    for (int d = 0; d < dof; ++d) {
      column_lids[n * dof + d] = col_map->getLocalElement(static_cast<GO>(ltg_unsorted_[n]) * dof + d);
    }
  }

  int num_missing = 0;
  Kokkos::parallel_reduce("svmp_entry_offsets", Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, num_nodes),
      [&](const int n, int& missing) {
    for (int i = 0; i < dof; ++i) {
      const LO row = rhs_lids_[n * dof + i];
      const auto row_begin = graph.row_map(row);
      const auto row_end = graph.row_map(row + 1);
      const LO* cols_begin = graph.entries.data() + row_begin;
      const LO* cols_end = graph.entries.data() + row_end;
      const bool sorted = std::is_sorted(cols_begin, cols_end);

      for (int k = row_ptr_[n]; k < row_ptr_[n + 1]; ++k) {
        for (int j = 0; j < dof; ++j) {
          const LO col = column_lids[static_cast<std::size_t>(col_ptr_[k]) * dof + j];
          const LO* found = sorted ? std::lower_bound(cols_begin, cols_end, col) : std::find(cols_begin, cols_end, col);
          if (found == cols_end || *found != col) {
            ++missing;
            continue;
          }
          entry_offsets_[(static_cast<std::size_t>(k) * dof + i) * dof + j] = static_cast<LO>(found - graph.entries.data());
        }
      }
    }
  }, num_missing);
  if (num_missing > 0) {
    throw std::runtime_error("[trilinos_assembly::Topology] " + std::to_string(num_missing) +
        " matrix entries are not in the sparsity pattern.");
  }

  generation_ = next_generation;
  return true;
}

void Topology::clear()
{
  generation_ = 0;
  comm_size_ = 0;
  num_owned_nodes_ = 0;
  num_nodes_ = 0;
  nnz_ = 0;
  dof_ = 0;
  overlap_is_owned_ = false;
  ltg_sorted_.clear();
  ltg_unsorted_.clear();
  row_ptr_.clear();
  col_ptr_.clear();
  entry_offsets_.clear();
  rhs_lids_.clear();
  importer_ = Teuchos::null;
  exporter_ = Teuchos::null;
  owned_graph_ = Teuchos::null;
  overlap_graph_ = Teuchos::null;
  map_ = Teuchos::null;
  ghost_map_ = Teuchos::null;
}

/////////////////////////////////////////////////////////////////
//            N u m e r i c V a l u e E x p o r t              //
/////////////////////////////////////////////////////////////////

/// @brief Sums the overlap matrix into the owned matrix by communicating only
/// the matrix values.
///
/// Exporting a CrsMatrix packs every row with its global column ids and
/// looks them up again on the receiving side. Both matrices keep the same
/// graphs, so each overlap value is labelled once with the global id of the
/// owned value it adds to, and later solves export the values as a vector.
class NumericValueExport {
  public:
    NumericValueExport(const Topology& topology, Tpetra_CrsMatrix& owned)
    {
      const auto count = owned.getGlobalNumEntries();
      if (count > static_cast<Tpetra::global_size_t>(std::numeric_limits<GO>::max())) {
        return;  // ids do not fit in GO: the caller falls back to a matrix export
      }
      auto comm = topology.map()->getComm();
      auto value_map = Teuchos::rcp(new Tpetra_Map(count, owned.getLocalNumEntries(), 0, comm));

      // Label the values of an owned matrix with their global ids, then
      // import the labels into the rows of the overlap map.
      auto labels = Teuchos::rcp(new Tpetra_CrsMatrix(topology.owned_graph()));
      labels->fillComplete(topology.map(), topology.map());
      {
        const auto local = labels->getLocalMatrixDevice();
        Kokkos::parallel_for("svmp_label_values", Kokkos::RangePolicy<typename Node::execution_space>(0, local.values.extent(0)),
            LabelValues{local, value_map->getMinGlobalIndex()});
        Kokkos::fence("svmp_label_values");
      }
      auto overlap_labels = Teuchos::rcp(new Tpetra_CrsMatrix(topology.ghost_map(), owned.getGlobalMaxNumRowEntries()));
      overlap_labels->doImport(*labels, *topology.importer(), Tpetra::INSERT);
      overlap_labels->fillComplete(topology.map(), topology.map());

      std::vector<GO> ids;
      {
        const auto imported = overlap_labels->getLocalMatrixHost();
        const auto imported_cols = overlap_labels->getColMap();
        const auto graph = topology.overlap_graph()->getLocalGraphHost();
        const auto graph_cols = topology.overlap_graph()->getColMap();
        ids.resize(graph.entries.extent(0));
        std::unordered_map<GO, GO> row_ids;
        const LO num_rows = static_cast<LO>(topology.ghost_map()->getLocalNumElements());
        for (LO row = 0; row < num_rows; ++row) {
          row_ids.clear();
          for (auto k = imported.graph.row_map(row); k < imported.graph.row_map(row + 1); ++k) {
            row_ids.emplace(imported_cols->getGlobalElement(imported.graph.entries(k)), static_cast<GO>(imported.values(k)));
          }
          for (auto k = graph.row_map(row); k < graph.row_map(row + 1); ++k) {
            ids[k] = row_ids.at(graph_cols->getGlobalElement(graph.entries(k)));
          }
        }
      }

      auto overlap_value_map = Teuchos::rcp(new Tpetra_Map(Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid(),
          Teuchos::arrayView(ids.data(), ids.size()), 0, comm));
      overlap_values_ = Teuchos::rcp(new Tpetra_MultiVector(overlap_value_map, 1));
      owned_values_ = Teuchos::rcp(new Tpetra_MultiVector(value_map, 1));
      exporter_ = Teuchos::rcp(new Tpetra_Export(overlap_value_map, value_map));
    }

    /// @brief owned = sum over processes of overlap. Returns false if unavailable.
    bool apply(const Tpetra_CrsMatrix& overlap, Tpetra_CrsMatrix& owned)
    {
      if (exporter_ == Teuchos::null) {
        return false;
      }
      using execution_space = typename Node::execution_space;
      {
        const auto source = overlap.getLocalMatrixDevice().values;
        const auto target = overlap_values_->getLocalViewDevice(Tpetra::Access::OverwriteAll);
        Kokkos::parallel_for("svmp_pack_values", Kokkos::RangePolicy<execution_space>(0, source.extent(0)),
            KOKKOS_LAMBDA(const int k) { target(k, 0) = source(k); });
      }
      owned_values_->putScalar(0.0);
      owned_values_->doExport(*overlap_values_, *exporter_, Tpetra::ADD);
      {
        const auto source = owned_values_->getLocalViewDevice(Tpetra::Access::ReadOnly);
        const auto target = owned.getLocalMatrixDevice().values;
        Kokkos::parallel_for("svmp_unpack_values", Kokkos::RangePolicy<execution_space>(0, target.extent(0)),
            KOKKOS_LAMBDA(const int k) { target(k) = source(k, 0); });
      }
      Kokkos::fence("svmp_owned_values_ready");
      return true;
    }

  private:
    Teuchos::RCP<Tpetra_MultiVector> overlap_values_;
    Teuchos::RCP<Tpetra_MultiVector> owned_values_;
    Teuchos::RCP<Tpetra_Export> exporter_;
};

/////////////////////////////////////////////////////////////////
//                      A s s e m b l e r                      //
/////////////////////////////////////////////////////////////////

namespace {

/// Number of listed matrix values that are added at once (48 MB).
constexpr std::size_t max_listed_values = std::size_t(1) << 22;

/// Whether add_element() lists the elements that follow a device kernel (see
/// SV_TRILINOS_BOUNDARY_ASSEMBLY in the class description).
bool list_elements_after_kernel()
{
  static const bool list = [] {
    const char* variable = std::getenv("SV_TRILINOS_BOUNDARY_ASSEMBLY");
    const std::string mode = variable != nullptr ? variable : "auto";
    if (mode == "device") return true;
    if (mode == "host") return false;
    if (mode != "auto") {
      throw std::runtime_error("SV_TRILINOS_BOUNDARY_ASSEMBLY must be auto, host or device.");
    }
    return !Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename Node::memory_space>::accessible;
  }();
  return list;
}

} // namespace

Assembler::Assembler() = default;
Assembler::~Assembler() = default;

void Assembler::begin(const Topology& topology, Tpetra_MultiVector& overlap_rhs)
{
  if (!topology.initialized()) {
    throw std::runtime_error("[trilinos_assembly::Assembler] The topology has not been built.");
  }

  // The matrices are allocated once for each topology and used again.
  if (overlap_matrix_ == Teuchos::null || topology_ != &topology || generation_ != topology.generation()) {
    numeric_export_.reset();
    overlap_matrix_ = Teuchos::rcp(new Tpetra_CrsMatrix(topology.overlap_graph()));
    overlap_matrix_->fillComplete(topology.map(), topology.map());
    owned_matrix_ = Teuchos::null;
    if (!topology.overlap_is_owned()) {
      owned_matrix_ = Teuchos::rcp(new Tpetra_CrsMatrix(topology.owned_graph()));
      owned_matrix_->fillComplete(topology.map(), topology.map());
    }
    topology_ = &topology;
    generation_ = topology.generation();
  }

  release_host_views();
  list_elements_ = false;
  listed_values_.clear();
  listed_rhs_.clear();
  Kokkos::deep_copy(overlap_matrix_->getLocalMatrixDevice().values, 0.0);
  overlap_rhs.putScalar(0.0);
  overlap_rhs_ = &overlap_rhs;
  active_ = true;
}

void Assembler::acquire_host_views()
{
  values_ = overlap_matrix_->getLocalMatrixHost().values;
  rhs_ = overlap_rhs_->getLocalViewHost(Tpetra::Access::ReadWrite);
  host_views_ = true;
}

void Assembler::release_host_views()
{
  values_ = decltype(values_)();
  rhs_ = decltype(rhs_)();
  host_views_ = false;
}

void Assembler::add_listed_elements()
{
  if (listed_values_.size() == 0 && listed_rhs_.size() == 0) {
    return;
  }
  DeviceAdditions(listed_values_).add_to("svmp_boundary_matrix",
      overlap_matrix_->getLocalMatrixDevice().values, 0, listed_values_.size());
  DeviceAdditions(listed_rhs_).add_to("svmp_boundary_rhs",
      Kokkos::subview(overlap_rhs_->getLocalViewDevice(Tpetra::Access::ReadWrite), Kokkos::ALL(), 0), 0, listed_rhs_.size());
  listed_values_.clear();
  listed_rhs_.clear();
}

Assembler::DeviceTarget Assembler::device_target()
{
  if (!active_) {
    throw std::runtime_error("[trilinos_assembly::Assembler] device_target() called outside begin()/finish().");
  }
  release_host_views();
  add_listed_elements();
  list_elements_ = list_elements_after_kernel();
  return {overlap_matrix_->getLocalMatrixDevice().values, overlap_rhs_->getLocalViewDevice(Tpetra::Access::ReadWrite)};
}

void Assembler::add_element(int num_elem_nodes, const int* eqN, const double* lK, const double* lR)
{
  if (!active_) {
    throw std::runtime_error("[trilinos_assembly::Assembler] add_element() called outside begin()/finish().");
  }
  if (list_elements_) {
    if (listed_values_.size() >= max_listed_values) {
      add_listed_elements();
    }
  } else if (!host_views_) {
    acquire_host_views();
  }
  const Topology& topo = *topology_;
  const int dof = topo.dof();
  const int dd = dof * dof;

  // The positions come from the tables of the Topology, so there is no search in the
  // matrix, only the search for the node pair in the nodal CSR layout.
  for (int a = 0; a < num_elem_nodes; ++a) {
    const int row_node = eqN[a];
    if (row_node == -1) {
      continue;
    }
    for (int i = 0; i < dof; ++i) {
      if (list_elements_) {
        listed_rhs_.add(topo.rhs_lid(row_node, i), lR[a * dof + i]);
      } else {
        rhs_(topo.rhs_lid(row_node, i), 0) += lR[a * dof + i];
      }
    }
    for (int b = 0; b < num_elem_nodes; ++b) {
      const int col_node = eqN[b];
      if (col_node == -1) {
        continue;
      }
      const int k = topo.find_entry(row_node, col_node);
      if (k < 0) {
        missing_entry(row_node, col_node);
      }
      const LO* offsets = topo.entry_offsets(k);
      // lK(c, a, b), column-major, with c = i*dof + j (row component i, column component j).
      const double* block = lK + static_cast<std::size_t>(dd) * (a + num_elem_nodes * b);
      for (int c = 0; c < dd; ++c) {
        if (list_elements_) {
          listed_values_.add(offsets[c], block[c]);
        } else {
          values_(offsets[c]) += block[c];
        }
      }
    }
  }
}

void Assembler::add_nodal_csr(const double* Val, const double* R)
{
  if (!active_) {
    throw std::runtime_error("[trilinos_assembly::Assembler] add_nodal_csr() called outside begin()/finish().");
  }
  add_listed_elements();
  if (!host_views_) {
    acquire_host_views();
  }
  const Topology& topo = *topology_;
  const int dof = topo.dof();
  const int dd = dof * dof;

  for (int k = 0; k < topo.nnz(); ++k) {
    const LO* offsets = topo.entry_offsets(k);
    const double* block = Val + static_cast<std::size_t>(k) * dd;
    for (int c = 0; c < dd; ++c) {
      values_(offsets[c]) += block[c];
    }
  }

  for (int n = 0; n < topo.num_nodes(); ++n) {
    for (int d = 0; d < dof; ++d) {
      rhs_(topo.rhs_lid(n, d), 0) = R[n * dof + d];
    }
  }
}

Teuchos::RCP<Tpetra_CrsMatrix> Assembler::finish()
{
  if (!active_) {
    throw std::runtime_error("[trilinos_assembly::Assembler] finish() called without begin().");
  }
  release_host_views();
  add_listed_elements();
  overlap_rhs_ = nullptr;
  active_ = false;

  const Topology& topo = *topology_;
  if (topo.overlap_is_owned()) {
    return overlap_matrix_;
  }

  if (!numeric_export_) {
    numeric_export_ = std::make_unique<NumericValueExport>(topo, *owned_matrix_);
  }
  // If the numbering of the values does not fit (see NumericValueExport), Tpetra
  // exports the whole matrix.
  if (!numeric_export_->apply(*overlap_matrix_, *owned_matrix_)) {
    owned_matrix_->resumeFill();
    owned_matrix_->setAllToScalar(0.0);
    owned_matrix_->doExport(*overlap_matrix_, *topo.exporter(), Tpetra::ADD);
    owned_matrix_->fillComplete(topo.map(), topo.map());
  }
  return owned_matrix_;
}

void Assembler::clear()
{
  release_host_views();
  listed_values_.clear();
  listed_rhs_.clear();
  overlap_rhs_ = nullptr;
  active_ = false;
  numeric_export_.reset();
  overlap_matrix_ = Teuchos::null;
  owned_matrix_ = Teuchos::null;
  topology_ = nullptr;
  generation_ = 0;
}

} // namespace trilinos_assembly

#endif // WITH_TRILINOS
