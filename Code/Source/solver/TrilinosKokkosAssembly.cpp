// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifdef WITH_TRILINOS

#include "TrilinosKokkosAssembly.h"
#include "TrilinosKokkosDriver.hpp"
#include "TrilinosKokkosPhysics.h"

#include "nn.h"
#include "utils.h"

#include "Teuchos_CommHelpers.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace trilinos_kokkos {

const std::string& assembly_mode()
{
  static const std::string mode = [] {
    const char* value = std::getenv("SV_TRILINOS_ASSEMBLY");
    std::string m = value ? value : "auto";
    if (m != "auto" && m != "host" && m != "kokkos") {
      throw std::runtime_error("[trilinos_kokkos] SV_TRILINOS_ASSEMBLY must be auto, host or kokkos (got '" + m + "').");
    }
    return m;
  }();
  return mode;
}

void update_device_topology(Cache& cache, const trilinos_assembly::Topology& topology)
{
  auto& dt = cache.topology;
  if (dt.generation == topology.generation() && dt.dof == topology.dof()) {
    return;
  }
  auto copy = [](const std::vector<LO>& source, const char* label) {
    View1<LO> view(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), source.size());
    Kokkos::View<const LO*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> host(source.data(), source.size());
    Kokkos::deep_copy(view, host);
    return view;
  };
  dt.entry_offsets = copy(topology.entry_offset_table(), "svmp_entry_offsets");
  dt.dof = topology.dof();
  dt.generation = topology.generation();
  // Element data refers to the nodal CSR entries of the old topology.
  cache.meshes.clear();
}

MeshData& mesh_data(Cache& cache, const ComMod& com_mod, const mshType& lM, consts::EquationType phys,
    const trilinos_assembly::Topology& topology, const Basis& basis, bool with_nxx,
    const std::function<int(int)>& domain_of)
{
  update_device_topology(cache, topology);

  // Use the data again if nothing changed. The coordinates are compared only by
  // address: the kernels refuse moving meshes, so the geometry stays the same.
  auto& m = cache.meshes[&lM];
  m.rebuilt = false;
  if (m.generation == topology.generation() && m.phys == phys && m.num_elements == lM.nEl &&
      m.eNoN == lM.eNoN && m.nG == basis.nG && m.with_nxx == with_nxx && m.ien_data == lM.IEN.data() && m.x_data == com_mod.x.data()) {
    return m;
  }

  const int nsd = com_mod.nsd;
  const int nEl = lM.nEl;
  const int eNoN = lM.eNoN;
  const int nG = basis.nG;
  if (nsd != 3) {
    throw std::runtime_error("[trilinos_kokkos] Only 3D meshes are supported.");
  }
  if (with_nxx && (basis.Nxx == nullptr || basis.Nxx->size() == 0)) {
    throw std::runtime_error("[trilinos_kokkos] Second derivatives requested from a basis without Nxx.");
  }

  MeshData fresh;
  fresh.generation = topology.generation();
  fresh.phys = phys;
  fresh.num_elements = nEl;
  fresh.eNoN = eNoN;
  fresh.nG = nG;
  fresh.with_nxx = with_nxx;
  fresh.ien_data = lM.IEN.data();
  fresh.x_data = com_mod.x.data();
  fresh.rebuilt = true;
  fresh.linear_shape = basis.linear_shape;
  const int geo_points = basis.linear_shape ? 1 : nG;
  const int gw = geometry_width(eNoN, with_nxx);
  const int l = com_mod.nsymd;

  fresh.ien = View2<int>("svmp_ien", nEl, eNoN);
  const int dof = topology.dof();
  const int dd = dof * dof;
  fresh.direct = eNoN * eNoN * dd <= direct_offset_limit;
  if (fresh.direct) {
    fresh.offsets = View2<LO>("svmp_offsets", nEl, eNoN * eNoN * dd);
  } else {
    fresh.entries = View2<int>("svmp_entries", nEl, eNoN * eNoN);
  }
  fresh.rhs_lids = View2<LO>("svmp_elem_rhs_lids", nEl, eNoN * dof);
  fresh.domain = View1<int>("svmp_domain", nEl);
  fresh.geometry = View3<double>("svmp_geometry", nEl, geo_points, gw);
  fresh.shapes = View2<double>("svmp_shapes", nG, eNoN);
  fresh.weights = View1<double>("svmp_weights", nG);

  auto h_ien = Kokkos::create_mirror_view(fresh.ien);
  auto h_entries = Kokkos::create_mirror_view(fresh.entries);
  auto h_offsets = Kokkos::create_mirror_view(fresh.offsets);
  auto h_rhs = Kokkos::create_mirror_view(fresh.rhs_lids);
  auto h_domain = Kokkos::create_mirror_view(fresh.domain);
  auto h_geometry = Kokkos::create_mirror_view(fresh.geometry);
  auto h_shapes = Kokkos::create_mirror_view(fresh.shapes);
  auto h_weights = Kokkos::create_mirror_view(fresh.weights);

  for (int g = 0; g < nG; ++g) {
    h_weights(g) = (*basis.w)(g);
    for (int a = 0; a < eNoN; ++a) {
      h_shapes(g, a) = (*basis.N)(a, g);
    }
  }

  // Same geometry calls as the host loops of construct_*.
  Array<double> xl(nsd, eNoN), Nx(nsd, eNoN), ksix(nsd, nsd), Nxx(l, eNoN);
  std::vector<Array<double>> Nxi(geo_points), Nxi2(geo_points);
  for (int g = 0; g < geo_points; ++g) {
    Nxi[g] = basis.Nx->slice(g);
    if (with_nxx) {
      Nxi2[g] = basis.Nxx->slice(g);
    }
  }

  for (int e = 0; e < nEl; ++e) {
    h_domain(e) = domain_of(e);
  }

  // Positions of the element values in the matrix. The loop runs on several
  // threads, so a missing entry is reported after it.
  int num_missing = 0;
  Kokkos::parallel_reduce("svmp_element_offsets", Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, nEl),
      [&](const int e, int& missing) {
    for (int a = 0; a < eNoN; ++a) {
      h_ien(e, a) = lM.IEN(a, e);
    }
    if (h_domain(e) < 0) {
      return;
    }
    for (int a = 0; a < eNoN; ++a) {
      for (int i = 0; i < dof; ++i) {
        h_rhs(e, a * dof + i) = topology.rhs_lid(h_ien(e, a), i);
      }
      for (int b = 0; b < eNoN; ++b) {
        const int k = topology.find_entry(h_ien(e, a), h_ien(e, b));
        if (k < 0) {
          ++missing;
          continue;
        }
        if (fresh.direct) {
          const LO* pos = topology.entry_offsets(k);
          for (int c = 0; c < dd; ++c) {
            h_offsets(e, (a * eNoN + b) * dd + c) = pos[c];
          }
        } else {
          h_entries(e, a * eNoN + b) = k;
        }
      }
    }
  }, num_missing);
  if (num_missing > 0) {
    throw std::runtime_error("[trilinos_kokkos] An element node pair is not in the matrix sparsity pattern.");
  }

  // The geometry functions use Array, whose counters are not thread-safe.
  for (int e = 0; e < nEl; ++e) {
    if (h_domain(e) < 0) {
      continue;
    }
    for (int a = 0; a < eNoN; ++a) {
      for (int i = 0; i < nsd; ++i) {
        xl(i, a) = com_mod.x(i, h_ien(e, a));
      }
    }

    for (int g = 0; g < geo_points; ++g) {
      double Jac = 0.0;
      nn::gnn(eNoN, nsd, nsd, Nxi[g], xl, Nx, Jac, ksix);
      if (utils::is_zero(Jac)) {
        throw std::runtime_error("[trilinos_kokkos] Jacobian for element " + std::to_string(e) + " is < 0.");
      }
      h_geometry(e, g, 0) = Jac;
      for (int k = 0; k < 3 * eNoN; ++k) {
        h_geometry(e, g, 1 + k) = Nx.data()[k];
      }
      for (int k = 0; k < 9; ++k) {
        h_geometry(e, g, 1 + 3 * eNoN + k) = ksix.data()[k];
      }
      if (with_nxx) {
        nn::gn_nxx(l, eNoN, nsd, nsd, Nxi[g], Nxi2[g], xl, Nx, Nxx);
        for (int k = 0; k < 6 * eNoN; ++k) {
          h_geometry(e, g, 1 + 3 * eNoN + 9 + k) = Nxx.data()[k];
        }
      }
    }
  }

  Kokkos::deep_copy(fresh.ien, h_ien);
  Kokkos::deep_copy(fresh.entries, h_entries);
  Kokkos::deep_copy(fresh.offsets, h_offsets);
  Kokkos::deep_copy(fresh.rhs_lids, h_rhs);
  Kokkos::deep_copy(fresh.domain, h_domain);
  Kokkos::deep_copy(fresh.geometry, h_geometry);
  Kokkos::deep_copy(fresh.shapes, h_shapes);
  Kokkos::deep_copy(fresh.weights, h_weights);

  m = std::move(fresh);
  return m;
}

View2<double>::host_mirror_type& state_for_upload(Cache& cache, int num_nodes, int width)
{
  if (cache.state.extent(0) != static_cast<std::size_t>(num_nodes) ||
      cache.state.extent(1) != static_cast<std::size_t>(width)) {
    cache.state = View2<double>("svmp_nodal_state", num_nodes, width);
    cache.host_state = Kokkos::create_mirror_view(cache.state);
  }
  return cache.host_state;
}

void upload_state(Cache& cache)
{
  Kokkos::deep_copy(cache.state, cache.host_state);
}

void report(const Trilinos& trilinos, const char* name, const MeshData& mesh, bool rebuilt,
    double total, double setup, double state, double kernel)
{
  static const bool enabled = std::getenv("SV_TRILINOS_ASSEMBLY_STATS") != nullptr;
  if (!enabled) {
    return;
  }
  const double local[] = {total, setup, state, kernel};
  double global[4];
  Teuchos::reduceAll(*trilinos.comm, Teuchos::REDUCE_MAX, 4, local, global);
  if (trilinos.comm->getRank() == 0) {
    std::cout << "ASSEMBLY_STATS kernel=" << name << " exec=" << Exec::name() << " eNoN=" << mesh.eNoN << " nEl=" << mesh.num_elements << " nG=" << mesh.nG
              << " geo_points=" << mesh.geometry.extent(1) << " direct=" << mesh.direct
              << " total_s=" << global[0] << " setup_s=" << global[1] << " state_s=" << global[2]
              << " kernel_s=" << global[3] << " rebuilt=" << rebuilt << std::endl;
  }
}

bool assemble_volume(ComMod& com_mod, const mshType& lM, const SolutionStates& solutions,
    consts::EquationType phys, Trilinos& trilinos)
{
  const auto& mode = assembly_mode();
  if (mode == "host" || !trilinos.topology || !trilinos.assembler || !trilinos.assembler->active()) {
    return false;
  }
  if (!trilinos.kokkos_cache) {
    trilinos.kokkos_cache = std::make_shared<Cache>();
  }
  auto& cache = *trilinos.kokkos_cache;

  std::string unsupported;
  bool done = false;

  switch (phys) {
    case consts::EquationType::phys_fluid:
      done = assemble_fluid(com_mod, lM, solutions, trilinos, cache, unsupported);
    break;

    case consts::EquationType::phys_heatF:
      done = assemble_heatf(com_mod, lM, solutions, trilinos, cache, unsupported);
    break;

    default:
      unsupported = "no Kokkos kernel for this physics";
    break;
  }

  if (!done && mode == "kokkos") {
    throw std::runtime_error("[trilinos_kokkos] SV_TRILINOS_ASSEMBLY=kokkos, but mesh '" + lM.name +
        "' cannot use Kokkos assembly: " + unsupported + ".");
  }
  return done;
}

} // namespace trilinos_kokkos

#endif // WITH_TRILINOS
