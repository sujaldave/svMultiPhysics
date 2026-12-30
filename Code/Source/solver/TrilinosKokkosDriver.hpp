// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef TRILINOS_KOKKOS_DRIVER_HPP
#define TRILINOS_KOKKOS_DRIVER_HPP

// Generic Kokkos element loop shared by all physics kernels.
//
// A physics provides a Kernel type:
//
//   struct Kernel {
//     static constexpr int eNoN;          // nodes per element
//     static constexpr int dof;           // unknowns per node of the equation
//     static constexpr int state_width;   // nodal state values the kernel reads
//
//     // Add the contribution of one Gauss point to lK and lR.
//     //   domain  index into eq.dmn of the element
//     //   gp      Gauss point data (see GaussPoint)
//     //   yl      nodal state, yl[k*eNoN + a] for k < state_width
//     //   lK      element matrix, lK[((a*eNoN + b)*dof + i)*dof + j]
//     //   lR      element residual, lR[a*dof + i]
//     KOKKOS_INLINE_FUNCTION void gauss(int domain, const GaussPoint& gp, const double* KOKKOS_RESTRICT yl,
//         double* KOKKOS_RESTRICT lK, double* KOKKOS_RESTRICT lR) const;
//   };
//
// lK and lR are element-local arrays; KOKKOS_RESTRICT lets the compiler keep
// them in registers instead of reloading them after every store.
//
// The driver gathers the nodal state, loops over Gauss points with cached
// geometry and adds the element arrays into the overlap CRS storage through
// the entry offsets of the Topology.
//
// To add a physics:
//   1. Write its Kernel in kernels/ (examples: HeatFElementKernel.h for one
//      unknown per node, FluidElementKernel.h for four).
//   2. Write assemble_<physics>() like in TrilinosKokkosHeatF.cpp. It refuses the
//      cases that the kernel does not support, fills the nodal state and the
//      parameters of each domain, and starts run_element_loop(). Declare it in
//      TrilinosKokkosPhysics.h and add the files to CMakeLists.txt.
//   3. Add the physics to assemble_volume() in TrilinosKokkosAssembly.cpp.
//   4. Call LinearAlgebra::assemble_volume() at the start of its construct_*
//      function.

#ifdef WITH_TRILINOS

#include "TrilinosAssembly.h"
#include "TrilinosKokkosAssembly.h"
#include "SolutionStates.h"

#include <chrono>
#include <functional>
#include <map>
#include <string>

namespace trilinos_kokkos {

using Device = Tpetra_CrsMatrix::local_matrix_device_type::device_type;
using Exec = Device::execution_space;
template <class T> using View1 = Kokkos::View<T*, Kokkos::LayoutRight, Device>;
template <class T> using View2 = Kokkos::View<T**, Kokkos::LayoutRight, Device>;
template <class T> using View3 = Kokkos::View<T***, Kokkos::LayoutRight, Device>;
using Values = trilinos_assembly::Assembler::DeviceTarget;

/// @brief Values per geometry point: Jacobian, Nx (3 x eNoN), ksix (3 x 3)
/// and, if requested, Nxx (6 x eNoN).
constexpr int geometry_width(int eNoN, bool with_nxx) { return 1 + 3 * eNoN + 9 + (with_nxx ? 6 * eNoN : 0); }

/// @brief Data of one Gauss point of one element.
struct GaussPoint {
  double w;            // Gauss weight times Jacobian
  const double* N;     // shape functions, N[a]
  const double* Nx;    // gradients, Nx[i + 3*a]
  const double* ksix;  // element metric tensor, sum over k of dxi_k/dx_i * dxi_k/dx_j, ksix[i + 3*j]
  const double* Nxx;   // second derivatives, Nxx[k + 6*a] (xx, yy, zz, xy, yz, zx), or nullptr
};

/// @brief Reference basis used for the element geometry: the mesh's own, or
/// one of its function spaces (lM.fs[i]).
struct Basis {
  int nG = 0;
  bool linear_shape = false;
  const Vector<double>* w = nullptr;
  const Array<double>* N = nullptr;
  const Array3<double>* Nx = nullptr;
  const Array3<double>* Nxx = nullptr;   // needed if with_nxx

  static Basis of_mesh(const mshType& m) { return {m.nG, m.lShpF, &m.w, &m.N, &m.Nx, nullptr}; }
  static Basis of_space(const fsType& f) { return {f.nG, f.lShpF, &f.w, &f.N, &f.Nx, &f.Nxx}; }
};

/// @brief Largest number of matrix values per element stored directly.
constexpr int direct_offset_limit = 64;

/// @brief Topology tables copied to the device.
struct DeviceTopology {
  std::size_t generation = 0;
  int dof = 0;
  View1<LO> entry_offsets;  // nnz * dof * dof
};

/// @brief Cached element data of one mesh.
struct MeshData {
  // Cache key.
  std::size_t generation = 0;
  consts::EquationType phys = consts::EquationType::phys_NA;
  int num_elements = -1;
  int eNoN = 0;
  int nG = 0;
  bool with_nxx = false;
  const int* ien_data = nullptr;
  const double* x_data = nullptr;

  bool rebuilt = false;        // set by mesh_data() when the data was (re)built
  bool linear_shape = false;   // geometry is constant over the element
  View2<int> ien;              // (nEl, eNoN) local node ids
  // Scatter positions. If eNoN*eNoN*dof*dof <= direct_offset_limit, offsets
  // holds every value position of the element; otherwise entries holds the
  // nodal CSR entry of each node pair, whose positions are in the topology.
  bool direct = false;
  View2<int> entries;          // (nEl, eNoN*eNoN)
  View2<LO> offsets;           // (nEl, eNoN*eNoN*dof*dof)
  View2<LO> rhs_lids;          // (nEl, eNoN*dof) overlap vector positions
  View1<int> domain;           // (nEl) index into eq.dmn, -1 if the element is skipped
  View3<double> geometry;      // (nEl, 1 or nG, geometry_width(eNoN, with_nxx))
  View2<double> shapes;        // (nG, eNoN)
  View1<double> weights;       // (nG)
};

class Cache {
  public:
    DeviceTopology topology;
    std::map<const mshType*, MeshData> meshes;
    View2<double> state;
    View2<double>::host_mirror_type host_state;
};

/// @brief Copy the Topology tables to the device if they changed.
void update_device_topology(Cache& cache, const trilinos_assembly::Topology& topology);

/// @brief Build or reuse the element data of lM. domain_of(e) returns the
/// eq.dmn index of element e if the element belongs to this kernel, else -1.
/// The geometry is computed as in the host loops (nn::gnn, and nn::gn_nxx if
/// with_nxx) from the given basis.
MeshData& mesh_data(Cache& cache, const ComMod& com_mod, const mshType& lM, consts::EquationType phys,
    const trilinos_assembly::Topology& topology, const Basis& basis, bool with_nxx,
    const std::function<int(int)>& domain_of);

/// @brief Size the nodal state to (num_nodes, width) and return the host
/// mirror to fill. upload_state() then copies it to the device.
View2<double>::host_mirror_type& state_for_upload(Cache& cache, int num_nodes, int width);
void upload_state(Cache& cache);

/// @brief Print one line of timings when SV_TRILINOS_ASSEMBLY_STATS is set.
void report(const Trilinos& trilinos, const char* name, const MeshData& mesh, bool rebuilt,
    double total, double setup, double state, double kernel);

/// @brief Value of SV_TRILINOS_ASSEMBLY: "auto", "host" or "kokkos".
const std::string& assembly_mode();

/// @brief Element loop: one thread per element.
template <class Kernel>
struct ElementLoop {
  static constexpr int N = Kernel::eNoN;
  static constexpr int D = Kernel::dof;
  static constexpr int DD = D * D;
  static constexpr int W = Kernel::state_width;

  // Element data of the mesh (see MeshData)
  View2<int> ien;
  View2<int> entries;
  View2<LO> offsets;
  View2<LO> elem_rhs_lids;
  View1<int> domain;
  View3<double> geometry;
  View2<double> shapes;
  View1<double> weights;
  // Matrix positions (see DeviceTopology), nodal state (node, k < W), and the
  // values of the overlap matrix and vector
  View1<LO> entry_offsets;
  View2<double> state;
  Values target;
  // The kernel, and the flags of MeshData. atomics is true if more than one
  // thread runs: elements of two threads can share a node.
  Kernel kernel;
  int nG;
  bool linear_shape;
  bool with_nxx;
  bool direct;
  bool atomics;

  KOKKOS_INLINE_FUNCTION
  void add(double& to, const double value) const
  {
    if (atomics) {
      Kokkos::atomic_add(&to, value);
    } else {
      to += value;
    }
  }

  KOKKOS_INLINE_FUNCTION
  void operator()(const int e) const
  {
    // Elements of another physics are skipped.
    const int dmn = domain(e);
    if (dmn < 0) {
      return;
    }

    // Nodal state of the element
    double yl[W * N];
    for (int a = 0; a < N; ++a) {
      const int node = ien(e, a);
      for (int k = 0; k < W; ++k) {
        yl[k * N + a] = state(node, k);
      }
    }

    // Element matrix and residual: sum over the Gauss points
    double lK[DD * N * N];
    double lR[D * N];
    for (int i = 0; i < DD * N * N; ++i) {
      lK[i] = 0.0;
    }
    for (int i = 0; i < D * N; ++i) {
      lR[i] = 0.0;
    }

    for (int g = 0; g < nG; ++g) {
      const double* geo = &geometry(e, linear_shape ? 0 : g, 0);
      GaussPoint gp;
      gp.w = weights(g) * geo[0];
      gp.N = &shapes(g, 0);
      gp.Nx = geo + 1;
      gp.ksix = geo + 1 + 3 * N;
      gp.Nxx = with_nxx ? geo + 1 + 3 * N + 9 : nullptr;
      kernel.gauss(dmn, gp, yl, lK, lR);
    }

    // Add the residual to the overlap vector and the matrix to the overlap matrix.
    for (int a = 0; a < N; ++a) {
      for (int i = 0; i < D; ++i) {
        add(target.rhs(elem_rhs_lids(e, a * D + i), 0), lR[a * D + i]);
      }
    }
    if (direct) {
      for (int k = 0; k < DD * N * N; ++k) {
        add(target.values(offsets(e, k)), lK[k]);
      }
    } else {
      for (int ab = 0; ab < N * N; ++ab) {
        const LO* pos = &entry_offsets(static_cast<std::size_t>(entries(e, ab)) * DD);
        const double* block = lK + ab * DD;
        for (int c = 0; c < DD; ++c) {
          add(target.values(pos[c]), block[c]);
        }
      }
    }
  }
};

/// @brief Run Kernel over the elements of mesh into the current assembly.
template <class Kernel>
void run_element_loop(const Cache& cache, const MeshData& mesh, trilinos_assembly::Assembler& assembler,
    const Kernel& kernel)
{
  static_assert(Kernel::eNoN > 0 && Kernel::dof > 0 && Kernel::state_width > 0, "invalid kernel");
  if (mesh.eNoN != Kernel::eNoN || cache.topology.dof != Kernel::dof || cache.state.extent(1) != Kernel::state_width) {
    throw std::runtime_error("[trilinos_kokkos] Kernel and mesh data do not match.");
  }

  ElementLoop<Kernel> loop{mesh.ien, mesh.entries, mesh.offsets, mesh.rhs_lids, mesh.domain, mesh.geometry,
      mesh.shapes, mesh.weights, cache.topology.entry_offsets, cache.state, assembler.device_target(), kernel,
      mesh.nG, mesh.linear_shape, mesh.with_nxx, mesh.direct, Exec().concurrency() > 1};
  Kokkos::parallel_for("svmp_element_assembly", Kokkos::RangePolicy<Exec>(0, mesh.num_elements), loop);
  Kokkos::fence("svmp_element_assembly");
}

using Clock = std::chrono::steady_clock;
inline double seconds_since(Clock::time_point start)
{
  return std::chrono::duration<double>(Clock::now() - start).count();
}

} // namespace trilinos_kokkos

#endif // WITH_TRILINOS

#endif // TRILINOS_KOKKOS_DRIVER_HPP
