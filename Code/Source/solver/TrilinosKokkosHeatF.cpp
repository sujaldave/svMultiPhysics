// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// Kokkos volume assembly of the heatF (scalar advection-diffusion) equation.
// Boundary terms (b_heatf) stay on the host.

#ifdef WITH_TRILINOS

#include "TrilinosKokkosDriver.hpp"
#include "TrilinosKokkosPhysics.h"
#include "kernels/HeatFElementKernel.h"

#include "all_fun.h"

namespace trilinos_kokkos {

namespace {

using ParamsView = View1<HeatFParams>;

template <int N>
void run(const Cache& cache, const MeshData& mesh, trilinos_assembly::Assembler& assembler, const ParamsView& params)
{
  run_element_loop(cache, mesh, assembler, HeatFKernel<N, ParamsView>{params});
}

} // namespace

bool assemble_heatf(ComMod& com_mod, const mshType& lM, const SolutionStates& solutions, Trilinos& trilinos,
    Cache& cache, std::string& unsupported)
{
  using namespace consts;
  const auto& eq = com_mod.eq[com_mod.cEq];

  if (com_mod.nsd != 3) {
    unsupported = "only 3D is supported";
    return false;
  }
  if (com_mod.mvMsh) {
    unsupported = "moving meshes are not supported";
    return false;
  }
  if (com_mod.dof != 1 || eq.s >= com_mod.tDof) {
    unsupported = "unexpected equation layout";
    return false;
  }
  const int eNoN = lM.eNoN;
  const bool known_element = (lM.eType == ElementType::TET4 && eNoN == 4) || (lM.eType == ElementType::TET10 && eNoN == 10) ||
      (lM.eType == ElementType::HEX8 && eNoN == 8) || (lM.eType == ElementType::HEX20 && eNoN == 20) ||
      (lM.eType == ElementType::HEX27 && eNoN == 27) || (lM.eType == ElementType::WDG && eNoN == 6);
  if (!known_element) {
    unsupported = "element type not supported";
    return false;
  }

  const auto start = Clock::now();
  const int cEq = com_mod.cEq;
  auto& mesh = mesh_data(cache, com_mod, lM, EquationType::phys_heatF, *trilinos.topology, Basis::of_mesh(lM), false,
      [&](int e) {
    const int dmn = all_fun::domain(com_mod, lM, cEq, e);
    return eq.dmn[dmn].phys == EquationType::phys_heatF ? dmn : -1;
  });
  const double setup = seconds_since(start);

  // Nodal state.
  const auto state_start = Clock::now();
  const auto& Ag = solutions.intermediate.get_acceleration();
  const auto& Yg = solutions.intermediate.get_velocity();
  const int s = eq.s;
  const int tnNo = com_mod.tnNo;
  auto& host = state_for_upload(cache, tnNo, 5);
  Kokkos::parallel_for("svmp_heatf_nodal_state", Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, tnNo),
      [&](const int node) {
    host(node, 0) = Ag(s, node);
    host(node, 1) = Yg(0, node);
    host(node, 2) = Yg(1, node);
    host(node, 3) = Yg(2, node);
    host(node, 4) = Yg(s, node);
  });
  upload_state(cache);

  // Parameters of each domain.
  ParamsView params("svmp_heatf_params", eq.nDmn);
  auto h_params = Kokkos::create_mirror_view(params);
  const double dt = com_mod.dt;
  for (int d = 0; d < eq.nDmn; ++d) {
    auto& p = h_params(d);
    p.dt = dt;
    p.T1 = eq.af * eq.gam * dt;
    p.amd = eq.am / p.T1;
    p.nu = 0.0;
    p.s = 0.0;
    if (eq.dmn[d].phys == EquationType::phys_heatF) {
      p.nu = eq.dmn[d].prop.at(PhysicalPropertyType::conductivity);
      p.s = eq.dmn[d].prop.at(PhysicalPropertyType::source_term);
    }
  }
  Kokkos::deep_copy(params, h_params);
  const double state_time = seconds_since(state_start);

  const auto kernel_start = Clock::now();
  auto& assembler = *trilinos.assembler;
  switch (eNoN) {
    case 4:  run<4>(cache, mesh, assembler, params); break;
    case 6:  run<6>(cache, mesh, assembler, params); break;
    case 8:  run<8>(cache, mesh, assembler, params); break;
    case 10: run<10>(cache, mesh, assembler, params); break;
    case 20: run<20>(cache, mesh, assembler, params); break;
    case 27: run<27>(cache, mesh, assembler, params); break;
  }
  // As after the host loop, cDmn is the domain of the last element.
  if (lM.nEl > 0) {
    com_mod.cDmn = all_fun::domain(com_mod, lM, cEq, lM.nEl - 1);
  }
  const double kernel = seconds_since(kernel_start);

  report(trilinos, "heatF", mesh, mesh.rebuilt, seconds_since(start), setup, state_time, kernel);
  return true;
}

} // namespace trilinos_kokkos

#endif // WITH_TRILINOS
