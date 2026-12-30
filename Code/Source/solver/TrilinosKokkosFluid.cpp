// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// Kokkos volume assembly of the fluid (VMS Navier-Stokes) equation.
// Boundary terms (b_fluid, bw_fluid) stay on the host.

#ifdef WITH_TRILINOS

#include "TrilinosKokkosDriver.hpp"
#include "TrilinosKokkosPhysics.h"
#include "kernels/FluidElementKernel.h"

#include "all_fun.h"

namespace trilinos_kokkos {

namespace {

using ParamsView = View1<FluidParams>;

template <int N>
void run(const Cache& cache, const MeshData& mesh, trilinos_assembly::Assembler& assembler, const ParamsView& params)
{
  run_element_loop(cache, mesh, assembler, FluidKernel<N, ParamsView>{params});
}

double property(const dmnType& dmn, consts::PhysicalPropertyType type)
{
  // The host code reads properties with operator[], which gives 0 if unset.
  auto it = dmn.prop.find(type);
  return it == dmn.prop.end() ? 0.0 : it->second;
}

} // namespace

bool assemble_fluid(ComMod& com_mod, const mshType& lM, const SolutionStates& solutions, Trilinos& trilinos,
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
  if (lM.nFs != 1) {
    unsupported = "only equal-order (VMS) velocity and pressure are supported, not Taylor-Hood";
    return false;
  }
  if (com_mod.risFlag || com_mod.urisFlag) {
    unsupported = "resistive immersed surfaces are not supported";
    return false;
  }
  if (com_mod.dof != 4 || com_mod.tDof < 4) {
    unsupported = "unexpected equation layout";
    return false;
  }
  const auto& fs = lM.fs[0];
  const int eNoN = lM.eNoN;
  const bool known_element = fs.eNoN == eNoN && ((lM.eType == ElementType::TET4 && eNoN == 4) ||
      (lM.eType == ElementType::HEX8 && eNoN == 8) || (lM.eType == ElementType::TET10 && eNoN == 10) ||
      (lM.eType == ElementType::WDG && eNoN == 6));
  if (!known_element) {
    unsupported = "element type not supported";
    return false;
  }
  for (int d = 0; d < eq.nDmn; ++d) {
    if (eq.dmn[d].phys != EquationType::phys_fluid) {
      continue;
    }
    const auto type = eq.dmn[d].fluid_visc.viscType;
    if (type != FluidViscosityModelType::viscType_Const && type != FluidViscosityModelType::viscType_CY &&
        type != FluidViscosityModelType::viscType_Cass) {
      unsupported = "viscosity model not supported";
      return false;
    }
  }

  const auto start = Clock::now();
  const int cEq = com_mod.cEq;
  auto& mesh = mesh_data(cache, com_mod, lM, EquationType::phys_fluid, *trilinos.topology, Basis::of_space(fs), true,
      [&](int e) {
    const int dmn = all_fun::domain(com_mod, lM, cEq, e);
    return eq.dmn[dmn].phys == EquationType::phys_fluid ? dmn : -1;
  });
  const double setup = seconds_since(start);

  // Nodal state: Ag(0..2), Bf(0..2), Yg(0..3).
  const auto state_start = Clock::now();
  const auto& Ag = solutions.intermediate.get_acceleration();
  const auto& Yg = solutions.intermediate.get_velocity();
  const auto& Bf = com_mod.Bf;
  const int tnNo = com_mod.tnNo;
  auto& host = state_for_upload(cache, tnNo, 10);
  Kokkos::parallel_for("svmp_fluid_nodal_state", Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, tnNo),
      [&](const int node) {
    for (int i = 0; i < 3; ++i) {
      host(node, i) = Ag(i, node);
      host(node, 3 + i) = Bf(i, node);
    }
    for (int i = 0; i < 4; ++i) {
      host(node, 6 + i) = Yg(i, node);
    }
  });
  upload_state(cache);

  // Parameters of each domain.
  ParamsView params("svmp_fluid_params", eq.nDmn);
  auto h_params = Kokkos::create_mirror_view(params);
  const double dt = com_mod.dt;
  for (int d = 0; d < eq.nDmn; ++d) {
    const auto& dmn = eq.dmn[d];
    auto& p = h_params(d);
    p = FluidParams{};
    p.dt = dt;
    p.T1 = eq.af * eq.gam * dt;
    p.amd = eq.am / p.T1;
    if (dmn.phys != EquationType::phys_fluid) {
      continue;
    }
    p.rho = property(dmn, PhysicalPropertyType::fluid_density);
    p.f[0] = property(dmn, PhysicalPropertyType::f_x);
    p.f[1] = property(dmn, PhysicalPropertyType::f_y);
    p.f[2] = property(dmn, PhysicalPropertyType::f_z);
    p.brinkman = dmn.prop.at(PhysicalPropertyType::brinkman_inverse_permeability);
    const auto& visc = dmn.fluid_visc;
    p.visc_type = visc.viscType == FluidViscosityModelType::viscType_Const ? 0 :
                  visc.viscType == FluidViscosityModelType::viscType_CY ? 1 : 2;
    p.mu_i = visc.mu_i;
    p.mu_o = visc.mu_o;
    p.lam = visc.lam;
    p.a = visc.a;
    p.n = visc.n;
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
  }
  // As after the host loop, cDmn is the domain of the last element.
  if (lM.nEl > 0) {
    com_mod.cDmn = all_fun::domain(com_mod, lM, cEq, lM.nEl - 1);
  }
  const double kernel = seconds_since(kernel_start);

  report(trilinos, "fluid", mesh, mesh.rebuilt, seconds_since(start), setup, state_time, kernel);
  return true;
}

} // namespace trilinos_kokkos

#endif // WITH_TRILINOS
