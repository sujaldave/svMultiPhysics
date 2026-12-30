// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef HEATF_ELEMENT_KERNEL_H
#define HEATF_ELEMENT_KERNEL_H

// Gauss point kernel of heatf::heatf_3d (advection-diffusion with SUPG and
// discontinuity capturing) for the Kokkos element loop. The operations are
// in the same order as in heatf_3d, so results match the host loop to
// rounding.
//
// This file is a second copy of the formulas in physics/thermal/src/heatf.cpp.
// Always change both. The host functions are used for all other cases, for
// example 2D, moving meshes and the other linear algebra packages.
//
// Names at one Gauss point, as in heatf_3d. a is a node, G is the element
// metric tensor (ksix).
//
//   Td       temperature rate minus the source term
//   u        velocity
//   Tx       grad(T)
//   udTx     u . grad(T)
//   udNx[a]  u . grad(N_a)
//   kU       u . G . u
//   kS       G : G
//   nTx      grad(T) . G . grad(T)
//   nu       conductivity, then with the part of the discontinuity capturing
//   tauM     SUPG parameter
//   Tp       first the size of the residual Td + udTx, then the fine-scale
//            temperature -tauM * (Td + udTx)
//
// Two simplifications of heatf_3d: the residual in Tp has no diffusion term,
// and the tangent matrix keeps nu and tauM fixed (it has no derivatives of
// them).

#include "TrilinosKokkosDriver.hpp"

namespace trilinos_kokkos {

/// @brief Material and time integration parameters of one domain.
struct HeatFParams {
  double dt;    // time step
  double T1;    // af * gam * dt
  double amd;   // am / T1
  double nu;    // conductivity
  double s;     // source term
};

/// @brief Heat element with N nodes (see TrilinosKokkosDriver.hpp for the
/// interface of a kernel).
///
/// Nodal state rows: 0 = temperature rate (Ag(s)), 1..3 = velocity (Yg(0..2)),
/// 4 = temperature (Yg(s)).
template <int N, class ParamsView>
struct HeatFKernel {
  static constexpr int eNoN = N;
  static constexpr int dof = 1;
  static constexpr int state_width = 5;

  ParamsView params;  // one entry per equation domain

  KOKKOS_FORCEINLINE_FUNCTION
  void gauss(const int domain, const GaussPoint& gp, const double* KOKKOS_RESTRICT yl, double* KOKKOS_RESTRICT lK,
      double* KOKKOS_RESTRICT lR) const
  {
    const HeatFParams& p = params(domain);
    const double w = gp.w;
    const double* Nv = gp.N;
    const double* Nx = gp.Nx;
    const double* k = gp.ksix;
    const double* Td_l = yl;
    const double* u0_l = yl + N;
    const double* u1_l = yl + 2 * N;
    const double* u2_l = yl + 3 * N;
    const double* T_l = yl + 4 * N;

    // Weight of the tangent matrix
    const double wl = w * p.T1;
    double nu = p.nu;
    // Temperature rate minus source, velocity and temperature gradient at the Gauss point
    double Td = -p.s;
    double u[3] = {0.0, 0.0, 0.0};
    double Tx[3] = {0.0, 0.0, 0.0};

    for (int a = 0; a < N; ++a) {
      u[0] = u[0] + Nv[a] * u0_l[a];
      u[1] = u[1] + Nv[a] * u1_l[a];
      u[2] = u[2] + Nv[a] * u2_l[a];

      Td = Td + Nv[a] * Td_l[a];

      Tx[0] = Tx[0] + Nx[3 * a] * T_l[a];
      Tx[1] = Tx[1] + Nx[3 * a + 1] * T_l[a];
      Tx[2] = Tx[2] + Nx[3 * a + 2] * T_l[a];
    }

    // ksix(i,j) = k[i + 3*j]
    const double kU = u[0]*u[0]*k[0] + u[1]*u[0]*k[1] + u[2]*u[0]*k[2] + u[0]*u[1]*k[3] +
                      u[1]*u[1]*k[4] + u[2]*u[1]*k[5] + u[0]*u[2]*k[6] + u[1]*u[2]*k[7] +
                      u[2]*u[2]*k[8];

    const double kS = k[0]*k[0] + k[1]*k[1] + k[2]*k[2] + k[3]*k[3] +
                      k[4]*k[4] + k[5]*k[5] + k[6]*k[6] + k[7]*k[7] +
                      k[8]*k[8];

    double nTx = k[0]*Tx[0]*Tx[0] + k[4]*Tx[1]*Tx[1] + k[8]*Tx[2]*Tx[2] +
                 (k[3] + k[1])*Tx[0]*Tx[1] + (k[6] + k[2])*Tx[0]*Tx[2] +
                 (k[7] + k[5])*Tx[1]*Tx[2];

    // utils::is_zero(nTx)
    constexpr double eps = 2.220446049250313e-16;
    {
      const double an = Kokkos::fabs(nTx);
      if (an / Kokkos::fmax(an, eps) < 10.0 * eps) {
        nTx = eps;
      }
    }

    // Discontinuity capturing: more conductivity where the residual is large
    const double udTx = u[0]*Tx[0] + u[1]*Tx[1] + u[2]*Tx[2];
    double Tp = Kokkos::fabs(Td + udTx);
    nu = nu + 0.5 * Tp / Kokkos::sqrt(nTx);
    // SUPG parameter with the constants ct = {4, 1, 3, 1} of heatf_3d
    const double tauM = 1.0 / Kokkos::sqrt((4.0 / (p.dt * p.dt)) + 1.0 * kU + 3.0 * nu * nu * kS);
    // Fine-scale temperature
    Tp = -tauM * (Td + udTx);

    double udNx[N];
    for (int a = 0; a < N; ++a) {
      udNx[a] = u[0] * Nx[3 * a] + u[1] * Nx[3 * a + 1] + u[2] * Nx[3 * a + 2];
    }

    // Local residual and tangent (stiffness) matrix
    for (int a = 0; a < N; ++a) {
      lR[a] = lR[a] + w * (Nv[a] * (Td + udTx) + (Nx[3*a]*Tx[0] + Nx[3*a+1]*Tx[1] + Nx[3*a+2]*Tx[2]) * nu - udNx[a] * Tp);

      for (int b = 0; b < N; ++b) {
        lK[a * N + b] = lK[a * N + b] + wl * (nu * (Nx[3*a]*Nx[3*b] + Nx[3*a+1]*Nx[3*b+1] + Nx[3*a+2]*Nx[3*b+2]) +
                        (Nv[a] + tauM * udNx[a]) * (Nv[b] * p.amd + udNx[b]));
      }
    }
  }
};

} // namespace trilinos_kokkos

#endif // HEATF_ELEMENT_KERNEL_H
