// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef TRILINOS_ASSEMBLY_H
#define TRILINOS_ASSEMBLY_H

// Persistent Tpetra structures and element assembly for the Trilinos backend.
//
// The matrix layout of an equation does not change between Newton iterations
// or time steps unless the mesh is remeshed. Topology builds the Tpetra maps,
// graphs and communication plans once, together with a table that gives, for
// every entry of the nodal CSR layout (com_mod.rowPtr, com_mod.colPtr), the
// positions of its dof x dof values in the local CRS storage. Assembler then
// adds element matrices straight into that storage.

#ifdef WITH_TRILINOS

#include "Array.h"
#include "Vector.h"
#include "TrilinosDeviceAdditions.h"
#include "trilinos_impl.h"

#include <memory>
#include <vector>

namespace trilinos_assembly {

class NumericValueExport;

/// @brief Tpetra maps, graphs and communication plans of one equation.
///
/// Rows are numbered by the "overlap" map: every node this process touches
/// (owned and ghost), dof scalar rows per node. Element matrices are added
/// into a matrix on the overlap graph. The owned map and graph describe the
/// distributed linear system that is solved.
class Topology {
  public:
    /// @brief Build the topology, or keep the current one if the layout is unchanged.
    ///
    /// @param ltg_sorted   Global node id of each node in linear solver order (owned nodes first).
    /// @param ltg_unsorted Global node id of each local node.
    /// @param row_ptr      Nodal CSR row pointers in local node order (size num_nodes+1, 0-based).
    /// @param col_ptr      Nodal CSR columns as local node ids, sorted within each row.
    /// @return true if the topology was (re)built.
    bool ensure(const Teuchos::RCP<const Teuchos::Comm<int>>& comm, int num_owned_nodes, int num_nodes,
        int nnz, const Vector<int>& ltg_sorted, const Vector<int>& ltg_unsorted,
        const Vector<int>& row_ptr, const Vector<int>& col_ptr, int dof);

    bool initialized() const { return generation_ != 0; }

    /// @brief Incremented each time the topology is rebuilt.
    std::size_t generation() const { return generation_; }

    int dof() const { return dof_; }
    int num_nodes() const { return num_nodes_; }
    int num_owned_nodes() const { return num_owned_nodes_; }
    int nnz() const { return nnz_; }

    /// @brief Index of the nodal CSR entry (row_node, col_node), or -1 if absent.
    int find_entry(int row_node, int col_node) const
    {
      int left = row_ptr_[row_node];
      int right = row_ptr_[row_node + 1] - 1;
      while (left <= right) {
        const int mid = (left + right) / 2;
        const int col = col_ptr_[mid];
        if (col == col_node) {
          return mid;
        }
        if (col < col_node) {
          left = mid + 1;
        } else {
          right = mid - 1;
        }
      }
      return -1;
    }

    /// @brief dof*dof positions in the overlap matrix values of nodal entry k,
    /// in row-major component order.
    const LO* entry_offsets(int k) const { return entry_offsets_.data() + static_cast<std::size_t>(k) * dof_ * dof_; }

    /// @brief Position in the overlap vector of component comp of local node.
    LO rhs_lid(int node, int comp) const { return rhs_lids_[node * dof_ + comp]; }

    /// @brief All entry offsets (nnz * dof * dof) and overlap vector positions
    /// (num_nodes * dof), for copying to a device.
    const std::vector<LO>& entry_offset_table() const { return entry_offsets_; }
    const std::vector<LO>& rhs_lid_table() const { return rhs_lids_; }

    /// @brief True if no row is shared with another process, so the overlap
    /// matrix is the linear system matrix.
    bool overlap_is_owned() const { return overlap_is_owned_; }

    const Teuchos::RCP<const Tpetra_Map>& map() const { return map_; }
    const Teuchos::RCP<const Tpetra_Map>& ghost_map() const { return ghost_map_; }
    const Teuchos::RCP<Tpetra_CrsGraph>& owned_graph() const { return owned_graph_; }
    const Teuchos::RCP<Tpetra_CrsGraph>& overlap_graph() const { return overlap_graph_; }
    const Teuchos::RCP<Tpetra_Import>& importer() const { return importer_; }
    const Teuchos::RCP<Tpetra_Export>& exporter() const { return exporter_; }

    void clear();

  private:
    bool layout_unchanged(int comm_size, int num_owned_nodes, int num_nodes, int nnz,
        const Vector<int>& ltg_sorted, const Vector<int>& ltg_unsorted,
        const Vector<int>& row_ptr, const Vector<int>& col_ptr, int dof) const;

    std::size_t generation_ = 0;
    int comm_size_ = 0;
    int num_owned_nodes_ = 0;
    int num_nodes_ = 0;
    int nnz_ = 0;
    int dof_ = 0;
    bool overlap_is_owned_ = false;

    std::vector<int> ltg_sorted_;
    std::vector<int> ltg_unsorted_;
    std::vector<int> row_ptr_;
    std::vector<int> col_ptr_;

    std::vector<LO> entry_offsets_;
    std::vector<LO> rhs_lids_;

    Teuchos::RCP<const Tpetra_Map> map_;
    Teuchos::RCP<const Tpetra_Map> ghost_map_;
    Teuchos::RCP<Tpetra_CrsGraph> owned_graph_;
    Teuchos::RCP<Tpetra_CrsGraph> overlap_graph_;
    Teuchos::RCP<Tpetra_Import> importer_;
    Teuchos::RCP<Tpetra_Export> exporter_;
};

/// @brief Adds element matrices into reusable overlap CRS storage and sums
/// shared rows into the owned linear system matrix.
///
/// One assembly is begin(), any number of add_element() calls, then finish().
/// begin() zeroes the values. The host views are fetched once, on the first
/// add_element(), so add_element() does no allocation, hashing or Tpetra call.
///
/// On a GPU, fetching the host views copies the whole matrix from the device,
/// and the next kernel copies it back. After a device kernel has assembled the
/// volume (device_target()), the elements given to add_element() are only the
/// few boundary ones, so their values are listed and added on the device.
/// The environment variable SV_TRILINOS_BOUNDARY_ASSEMBLY selects the path:
///   auto   (default) on the device if the host cannot access its memory
///   host   always through the host views
///   device always on the device
class Assembler {
  public:
    Assembler();
    ~Assembler();

    void begin(const Topology& topology, Tpetra_MultiVector& overlap_rhs);

    /// @brief Add one element. lK is (dof*dof, eNoN, eNoN) and lR is (dof, eNoN),
    /// both column-major as in Array3/Array. Nodes with eqN = -1 are skipped.
    void add_element(int num_elem_nodes, const int* eqN, const double* lK, const double* lR);

    /// @brief Add a matrix already assembled in the nodal CSR layout
    /// (Val of size dof*dof x nnz) and replace the right-hand side by R (dof x num_nodes).
    void add_nodal_csr(const double* Val, const double* R);

    /// @brief Device views of the overlap matrix values and right-hand side,
    /// for element kernels. Host and device contributions can be mixed in any
    /// order: the host views used by add_element() are released first, and the
    /// following add_element() calls add on the device or fetch the views
    /// again. The caller must drop the returned views before the next host
    /// call.
    struct DeviceTarget {
      Tpetra_CrsMatrix::local_matrix_device_type::values_type values;
      Tpetra_MultiVector::dual_view_type::t_dev rhs;
    };
    DeviceTarget device_target();

    const Topology& topology() const { return *topology_; }

    /// @brief Release the local views and return the owned linear system matrix,
    /// with the contributions of shared rows summed over processes.
    Teuchos::RCP<Tpetra_CrsMatrix> finish();

    bool active() const { return active_; }

    void clear();

  private:
    const Topology* topology_ = nullptr;
    std::size_t generation_ = 0;
    bool active_ = false;

    Teuchos::RCP<Tpetra_CrsMatrix> overlap_matrix_;
    Teuchos::RCP<Tpetra_CrsMatrix> owned_matrix_;
    std::unique_ptr<NumericValueExport> numeric_export_;
    Tpetra_MultiVector* overlap_rhs_ = nullptr;

    void acquire_host_views();
    void release_host_views();

    /// @brief Add the listed element values on the device, and empty the lists.
    void add_listed_elements();
    bool list_elements_ = false;  // add_element() lists its values instead of using host views
    HostAdditions listed_values_;
    HostAdditions listed_rhs_;

    bool host_views_ = false;     // values_ and rhs_ are valid
    Tpetra_CrsMatrix::local_matrix_host_type::values_type values_;
    Tpetra_MultiVector::host_view_type rhs_;
};

} // namespace trilinos_assembly

#endif // WITH_TRILINOS

#endif // TRILINOS_ASSEMBLY_H
